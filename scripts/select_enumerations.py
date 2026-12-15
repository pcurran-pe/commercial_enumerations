#!/usr/bin/env python3
"""Select WuXi reaction sequences using configurable fragment-score profiles."""

import argparse
import csv
import hashlib
import itertools
import json
import operator
import os
import sys
import warnings
from collections import defaultdict
from functools import reduce
from pathlib import Path

# Keep the native protobuf load order compatible with the production
# TensorFlow/RDKit environment used by ChemSailor.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    message=r"Passing \(type, 1\) or '1type' as a synonym of type is deprecated.*",
)
try:
    import tensorflow as _tensorflow  # noqa: F401
except ImportError:
    _tensorflow = None

import numpy as np
from rdkit import Chem

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reference import fragmentation as ref_fragmentation
from fragment import arthor
from fragment.proxy import DEFAULT_BIOML_ROOT, PROXY_COMPONENTS, ProxyScorer
from fragment.similarity import COMPONENTS, FragmentSimilarity
from fragment.scoring import (
    combine_scores,
    config_hash,
    referenced_components,
    validate_config,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REFERENCES = ROOT / "inspiration/redock_results.smi"
DEFAULT_WUXI = ROOT / "data/enumerations/wuxi"
DEFAULT_REACTANTS = DEFAULT_WUXI / "reactants.tsv"
DEFAULT_OUTPUT = ROOT / "dev/enumeration_selection/outputs/latest"
DEFAULT_CHEMSAILOR = "/opt/pharmenable/Models/ChemSpace.hdf5"
DEFAULT_FEATURE_DB = DEFAULT_WUXI / "features" / "reactants.atm_map.cfs"
DEFAULT_ARTHOR_DB = DEFAULT_WUXI / "features" / "reactants.atfp"
DEFAULT_ARTHOR_SMILES = DEFAULT_WUXI / "features" / "reactants.arthor.smi"
DEFAULT_SCORING_CONFIG = ROOT / "workflows" / "scoring" / "current_union.json"


def load_selection_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict) or not config.get("name"):
        raise ValueError("Selection configuration requires a name")
    if "fragment_filter" in config:
        fragment_filter = config["fragment_filter"]
        enumeration_filter = config.get("enumeration_filter")
    else:
        # Flat profiles remain useful for fragment-only selection.
        fragment_filter = config
        enumeration_filter = None
    validate_config(fragment_filter, COMPONENTS)
    if enumeration_filter is not None:
        validate_config(enumeration_filter, PROXY_COMPONENTS)
        minimum = int(enumeration_filter.get("min_passing_combinations", 1))
        if minimum < 1:
            raise ValueError("min_passing_combinations must be at least 1")
    return config, fragment_filter, enumeration_filter


def product(values):
    return reduce(operator.mul, values, 1)


def read_reference(path, number):
    records = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            fields = line.split()
            if fields:
                records.append((fields[1] if len(fields) > 1 else str(len(records) + 1), fields[0]))
    if number < 1 or number > len(records):
        raise ValueError("Reference number must be between 1 and %d" % len(records))
    identifier, smiles = records[number - 1]
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError("Invalid reference SMILES for %s" % identifier)
    return identifier, smiles, molecule


def fragment_molecules(molecule, result):
    fragmented = Chem.FragmentOnBonds(molecule, result["cut_bonds"], addDummies=True)
    mappings = []
    fragments = Chem.GetMolFrags(fragmented, asMols=True, sanitizeFrags=True,
                                 fragsMolAtomMapping=mappings)
    if result["mode"] == "core":
        core_number = max(range(len(fragments)), key=lambda i: len(set(mappings[i]) & result["core_atoms"]))
        peripheral = [fragment for i, fragment in enumerate(fragments) if i != core_number]
        output = {"core": fragments[core_number]}
        output.update({chr(ord("a") + i): fragment for i, fragment in enumerate(peripheral)})
        return output
    return {chr(ord("a") + i): fragment for i, fragment in enumerate(fragments)}


def make_hypotheses(molecule, reactants_path):
    profiles = ref_fragmentation.load_property_profiles(reactants_path)
    hypotheses = []
    mode_counts = defaultdict(int)
    for result in ref_fragmentation.classify_all(molecule, profiles):
        if result["mode"] not in {"core", "coupling"}:
            continue
        mode_counts[result["mode"]] += 1
        fragments = fragment_molecules(molecule, result)
        hypotheses.append({
            "name": "%s%d" % (result["mode"], mode_counts[result["mode"]]),
            "mode": result["mode"],
            "fragments": {name: Chem.MolToSmiles(fragment, canonical=True)
                          for name, fragment in fragments.items()},
        })
    return hypotheses


def parse_configs(wuxi_root, enumeration=None):
    sequences = []
    pattern = "%s_gapars.new" % enumeration if enumeration else "WXE*_gapars.new"
    for config_path in sorted(wuxi_root.glob(pattern)):
        enumeration = config_path.name.split("_gapars", 1)[0]
        role_files = {}
        current = None
        with config_path.open(encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line:
                    continue
                if line.startswith("# Reaction Sequence"):
                    current = {"enumeration": enumeration, "number": int(line.split()[-1]),
                               "role_files": role_files, "steps": [], "uses": defaultdict(list)}
                    sequences.append(current)
                    continue
                if line.startswith("#"):
                    continue
                fields = line.split("\t")
                label = fields[0].rstrip(":")
                if label.startswith("r") and label[1:].isdigit():
                    role_files[label] = fields[1]
                elif label.startswith("R") and label[1:].isdigit() and current is not None:
                    reaction_id, smarts, schema = fields[1:]
                    role_text, product = schema.split(":", 1)
                    roles = role_text.split("+")
                    current["steps"].append((reaction_id, smarts, roles, product))
                    for position, role in enumerate(roles):
                        if role.startswith("r"):
                            current["uses"][role].append((reaction_id, position))
    for sequence in sequences:
        roles = []
        for _, _, step_roles, _ in sequence["steps"]:
            for role in step_roles:
                if role.startswith("r") and role not in roles:
                    roles.append(role)
        sequence["roles"] = roles
        sequence["core_roles"] = [role for role in roles
                                  if "_CORE_" in Path(sequence["role_files"][role]).name]
    return sequences


def source_indices(wuxi_root, relative_path, cache):
    if relative_path not in cache:
        path = wuxi_root / relative_path
        with path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        if not rows:
            raise ValueError("Reactant file is empty: %s" % path)
        id_field = next(
            (name for name in ("reactant_id", "wxid", "synton_id")
             if name in rows[0]),
            None,
        )
        if id_field is None:
            raise ValueError("Reactant file has no supported ID column: %s" % path)
        cache[relative_path] = {"by_id": {row[id_field]: i for i, row in enumerate(rows)},
                                "rows": len(rows), "path": path}
    return cache[relative_path]


def load_reactant_index(path, wuxi_root):
    rows_by_use = defaultdict(list)
    file_cache = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            source = source_indices(wuxi_root, row["reactant_file"], file_cache)
            key = (row["reactant_file"], row["reaction_id"], int(row["reactant_position"]))
            rows_by_use[key].append({
                "index": source["by_id"][row["reactant_id"]],
                "reactant_id": row["reactant_id"],
                "smiles": row["smiles"], "synthon": row["synthon"],
                "feature_index": int(row["feature_index"]),
                "enumerations": set(json.loads(row["enumeration"])),
            })
    return rows_by_use, file_cache


def candidate_rows(sequence, role, rows_by_use):
    relative_path = sequence["role_files"][role]
    candidates = {}
    for reaction_id, position in sequence["uses"][role]:
        for row in rows_by_use.get((relative_path, reaction_id, position), ()):
            if sequence["enumeration"] in row["enumerations"]:
                candidates[row["index"]] = row
    return [candidates[index] for index in sorted(candidates)]


def select_hits(rows, components, decision):
    """Attach component scores to candidates retained by a scoring decision."""
    hits = []
    for index, row in enumerate(rows):
        if not decision["keep"][index]:
            continue
        hit = dict(row)
        hit["component_scores"] = {
            name: float(values[index]) for name, values in components.items()
        }
        hit["component_passes"] = {
            name: bool(values[index])
            for name, values in decision["component_passes"].items()
        }
        hit["combined_score"] = float(decision["combined_score"][index])
        hits.append(hit)
    return hits


def search_role(sequence, role, fragment_name, fragment_smiles, rows_by_use, engine,
                scoring_config, scoring_hash, cache, score_writer=None):
    key = (sequence["enumeration"], sequence["role_files"][role],
           tuple(sequence["uses"][role]), fragment_smiles,
           scoring_hash)
    if key not in cache:
        rows = candidate_rows(sequence, role, rows_by_use)
        components = engine.score_components(
            fragment_smiles,
            [row["feature_index"] for row in rows],
            referenced_components(scoring_config),
        )
        decision = combine_scores(components, scoring_config)
        cache[key] = select_hits(rows, components, decision)
        for hit in cache[key]:
            hit["fragment"] = fragment_name
        if score_writer is not None:
            for index, row in enumerate(rows):
                score_writer.writerow({
                    "enumeration": sequence["enumeration"],
                    "reactant_file": sequence["role_files"][role],
                    "reactant": role,
                    "fragment": fragment_name,
                    "fragment_smiles": fragment_smiles,
                    "reactant_index": row["index"],
                    "feature_index": row["feature_index"],
                    "reactant_id": row["reactant_id"],
                    "selected": str(bool(decision["keep"][index])),
                    "combined_score": "%.3f" % decision["combined_score"][index],
                    "component_scores": json.dumps(
                        {name: round(float(values[index]), 3)
                         for name, values in components.items()},
                        sort_keys=True, separators=(",", ":"),
                    ),
                })
    return cache[key]


def intersect_hits(first, second):
    """Require one source row to pass against both assigned fragments."""
    second_by_index = {row["index"]: row for row in second}
    output = []
    for row in first:
        other = second_by_index.get(row["index"])
        if other is not None:
            combined = dict(row)
            combined["component_scores"] = {
                name: max(value, other["component_scores"][name])
                for name, value in row["component_scores"].items()
            }
            combined["component_passes"] = {
                name: value or other["component_passes"].get(name, False)
                for name, value in row["component_passes"].items()
            }
            combined["combined_score"] = min(
                row["combined_score"], other["combined_score"]
            )
            output.append(combined)
    return output


def fragment_role_assignments(sequence, hypothesis):
    """Yield structurally valid role-to-fragment layouts for one sequence."""
    roles = sequence["roles"]
    fragment_names = tuple(
        name for name in hypothesis["fragments"] if name != "core"
    )
    if hypothesis["mode"] == "coupling":
        if sequence["core_roles"] or len(sequence["steps"]) != 1:
            return
        if len(roles) == 1 and len(fragment_names) == 2:
            yield {roles[0]: fragment_names}
            return
        active_roles = roles
        fixed = {}
    else:
        if len(sequence["core_roles"]) != 1:
            return
        core_role = sequence["core_roles"][0]
        active_roles = [role for role in roles if role != core_role]
        fixed = {core_role: ("core",)}
    if len(active_roles) != len(fragment_names):
        return
    for permutation in itertools.permutations(fragment_names):
        assignment = dict(fixed)
        assignment.update({
            role: (fragment,)
            for role, fragment in zip(active_roles, permutation)
        })
        yield assignment


def valid_assignments(sequence, hypothesis, rows_by_use, engine,
                      scoring_config, scoring_hash, minimum, cache,
                      score_writer=None):
    roles = sequence["roles"]

    def hits(role, fragment):
        return search_role(sequence, role, fragment, hypothesis["fragments"][fragment],
                           rows_by_use, engine, scoring_config, scoring_hash,
                           cache, score_writer)

    assignments = []
    for layout in fragment_role_assignments(sequence, hypothesis):
        assignment = {}
        for role, fragment_names in layout.items():
            role_hits = hits(role, fragment_names[0])
            for fragment_name in fragment_names[1:]:
                role_hits = intersect_hits(role_hits, hits(role, fragment_name))
            assignment[role] = role_hits
        if all(
            len(assignment[role]) >= (
                1 if role in sequence["core_roles"] else minimum
            )
            for role in roles
        ):
            assignments.append(assignment)
    return assignments


def combination_count(assignments, roles):
    """Count the exact union of factorized Cartesian combination sets."""
    index_sets = [{role: {row["index"] for row in assignment[role]} for role in roles}
                  for assignment in assignments]
    total = 0
    for subset_size in range(1, len(index_sets) + 1):
        sign = 1 if subset_size % 2 else -1
        for subset in itertools.combinations(index_sets, subset_size):
            size = 1
            for role in roles:
                size *= len(set.intersection(*(item[role] for item in subset)))
                if not size:
                    break
            total += sign * size
    return total


def deterministic_seed(*values):
    text = "\t".join(map(str, values)).encode("utf-8")
    return int(hashlib.sha256(text).hexdigest()[:8], 16)


def proxy_combinations(assignments, roles, limit, seed):
    """Return exact small unions or a deterministic sample of a large union."""
    total = combination_count(assignments, roles)
    if total == 0:
        return [], True, total
    if limit < 1:
        raise ValueError("max_proxy_combinations must be at least 1")

    if total <= limit:
        combinations = {}
        for assignment in assignments:
            for rows in itertools.product(*(assignment[role] for role in roles)):
                key = tuple(row["index"] for row in rows)
                combinations.setdefault(key, rows)
        return [combinations[key] for key in sorted(combinations)], True, total

    generator = np.random.RandomState(seed)
    sizes = np.asarray([
        product(len(assignment[role]) for role in roles)
        for assignment in assignments
    ], dtype=float)
    probabilities = sizes / sizes.sum()
    combinations = {}
    max_attempts = max(limit * 50, 1000)
    attempts = 0
    while len(combinations) < limit and attempts < max_attempts:
        assignment = assignments[generator.choice(len(assignments), p=probabilities)]
        rows = tuple(
            assignment[role][generator.randint(len(assignment[role]))]
            for role in roles
        )
        key = tuple(row["index"] for row in rows)
        combinations.setdefault(key, rows)
        attempts += 1
    if len(combinations) < limit:
        print("warning: requested %d proxy combinations but sampled %d unique" %
              (limit, len(combinations)))
    return [combinations[key] for key in sorted(combinations)], False, total


def proxy_statistics(components):
    return {
        name: {
            "min": round(float(np.min(values)), 3),
            "mean": round(float(np.mean(values)), 3),
            "max": round(float(np.max(values)), 3),
        }
        for name, values in sorted(components.items())
    }


def evaluate_proxy(assignments, roles, scorer, config, limit, seed,
                   score_writer=None, row_metadata=None):
    combinations, exhaustive, total = proxy_combinations(
        assignments, roles, limit, seed
    )
    names = referenced_components(config)
    component_parts = {}
    for start in range(0, len(combinations), 10000):
        part = scorer.score(combinations[start:start + 10000], names)
        for name, values in part.items():
            component_parts.setdefault(name, []).append(values)
    components = {
        name: np.concatenate(parts) if parts else np.asarray([], dtype=float)
        for name, parts in component_parts.items()
    }
    decision = combine_scores(components, config)
    passing = int(np.count_nonzero(decision["keep"]))

    if score_writer is not None:
        metadata = row_metadata or {}
        for number, rows in enumerate(combinations):
            score_writer.writerow({
                "reference": metadata.get("reference", ""),
                "hypothesis": metadata.get("hypothesis", ""),
                "enumeration": metadata.get("enumeration", ""),
                "reaction_sequence": metadata.get("reaction_sequence", ""),
                "reactant_indices": json.dumps(
                    {role: rows[i]["index"] for i, role in enumerate(roles)},
                    separators=(",", ":"),
                ),
                "reactant_ids": json.dumps(
                    {role: rows[i]["reactant_id"] for i, role in enumerate(roles)},
                    separators=(",", ":"),
                ),
                "selected": str(bool(decision["keep"][number])),
                "combined_score": "%.3f" % decision["combined_score"][number],
                "component_scores": json.dumps(
                    {name: round(float(values[number]), 3)
                     for name, values in components.items()},
                    sort_keys=True, separators=(",", ":"),
                ),
            })
    return {
        "total": total,
        "evaluated": len(combinations),
        "exhaustive": exhaustive,
        "passing": passing,
        "pass_fraction": passing / len(combinations) if combinations else 0.0,
        "statistics": proxy_statistics(components),
    }


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_mask(path, sequence, assignments, file_cache):
    roles = sequence["roles"]
    arrays = {}
    combination_sets = []
    for number, assignment in enumerate(assignments, 1):
        mapping = {}
        for role in roles:
            name = "set_%d_%s" % (number, role)
            arrays[name] = np.asarray(sorted({row["index"] for row in assignment[role]}),
                                      dtype=np.uint32)
            mapping[role] = name
        combination_sets.append(mapping)
    for role in roles:
        source = file_cache[sequence["role_files"][role]]
        if "sha256" not in source:
            source["sha256"] = sha256(source["path"])
    metadata = {
        "version": 1, "enumeration": sequence["enumeration"],
        "reaction_sequence": sequence["number"], "reactants": roles,
        "combination_count": combination_count(assignments, roles),
        "reactant_files": {
            role: {"path": sequence["role_files"][role],
                   "rows": file_cache[sequence["role_files"][role]]["rows"],
                   "sha256": file_cache[sequence["role_files"][role]]["sha256"]}
            for role in roles
        },
        "combination_sets": combination_sets,
    }
    arrays["metadata"] = np.asarray(json.dumps(metadata, separators=(",", ":")))
    np.savez_compressed(str(path), **arrays)
    return metadata


def assignment_hit_counts(assignments, roles):
    memberships = {}
    for assignment in assignments:
        for role in roles:
            for row in assignment[role]:
                state = memberships.setdefault((role, row["index"]), {})
                for name, passed in row["component_passes"].items():
                    state[name] = state.get(name, False) or passed
    component_hits = {
        name: sum(state.get(name, False) for state in memberships.values())
        for name in sorted({name for state in memberships.values() for name in state})
    }
    return len(memberships), component_hits


def write_fragments(path, reference_id, hypotheses):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(("reference", "hypothesis", "mode", "fragment", "smiles"))
        for hypothesis in hypotheses:
            for name, smiles in hypothesis["fragments"].items():
                writer.writerow((reference_id, hypothesis["name"], hypothesis["mode"], name, smiles))


def open_component_scores(path):
    columns = (
        "enumeration", "reactant_file", "reactant", "fragment",
        "fragment_smiles", "reactant_index", "feature_index", "reactant_id",
        "selected", "combined_score", "component_scores",
    )
    handle = path.open("w", encoding="utf-8", newline="")
    writer = csv.DictWriter(
        handle, fieldnames=columns, delimiter="\t", lineterminator="\n"
    )
    writer.writeheader()
    return handle, writer


def open_proxy_scores(path):
    columns = (
        "reference", "hypothesis", "enumeration", "reaction_sequence",
        "reactant_indices", "reactant_ids", "selected", "combined_score",
        "component_scores",
    )
    handle = path.open("w", encoding="utf-8", newline="")
    writer = csv.DictWriter(
        handle, fieldnames=columns, delimiter="\t", lineterminator="\n"
    )
    writer.writeheader()
    return handle, writer


def select(args):
    args.outdir.mkdir(parents=True, exist_ok=True)
    for stale_name in ("component_scores.tsv", "proxy_scores.tsv"):
        stale_path = args.outdir / stale_name
        if stale_path.is_file():
            stale_path.unlink()
    mask_dir = args.outdir / "masks"
    mask_dir.mkdir(exist_ok=True)
    for path in mask_dir.glob("*.npz"):
        path.unlink()
    reference_id, reference_smiles, reference = read_reference(
        args.references, args.reference
    )
    scoring_config, fragment_config, enumeration_config = load_selection_config(
        args.scoring_config
    )
    scoring_hash = config_hash(scoring_config)
    (args.outdir / "scoring.json").write_text(
        json.dumps(scoring_config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    hypotheses = make_hypotheses(reference, args.reactants)
    sequences = parse_configs(args.wuxi, args.enumeration)
    if not sequences:
        raise ValueError("No reaction sequences found under %s" % args.wuxi)
    rows_by_use, file_cache = load_reactant_index(args.reactants, args.wuxi)
    engine = FragmentSimilarity(
        args.feature_db,
        args.chemsailor_model,
        reactants_path=args.reactants,
        arthor_db=args.arthor_db,
        arthor_smiles=args.arthor_smiles,
        arthor_dir=args.arthor_dir,
        arthor_jobs=args.arthor_jobs,
    )
    proxy_engine = None
    if enumeration_config is not None:
        proxy_engine = ProxyScorer(
            engine,
            reference_smiles,
            uniprot=args.uniprot,
            bioml_root=args.bioml_root,
            arthor_dir=args.arthor_dir,
            arthor_workers=args.arthor_jobs,
        )
    cache = {}
    score_handle = None
    score_writer = None
    if args.write_component_scores:
        score_path = args.outdir / "component_scores.tsv"
        score_handle, score_writer = open_component_scores(score_path)
    proxy_score_handle = None
    proxy_score_writer = None
    if args.write_proxy_scores:
        proxy_score_path = args.outdir / "proxy_scores.tsv"
        proxy_score_handle, proxy_score_writer = open_proxy_scores(proxy_score_path)
    manifest = []
    print("reference=%s scoring=%s hypotheses=%d sequences=%d" %
          (reference_id, scoring_config["name"], len(hypotheses), len(sequences)))
    write_fragments(args.outdir / "fragments.tsv", reference_id, hypotheses)
    for hypothesis in hypotheses:
        print("searching hypothesis=%s mode=%s" % (hypothesis["name"], hypothesis["mode"]))
        for sequence_number, sequence in enumerate(sequences, 1):
            if sequence_number % 100 == 0:
                print("  checked=%d/%d selected=%d" %
                      (sequence_number, len(sequences), len(manifest)))
            assignments = valid_assignments(sequence, hypothesis, rows_by_use, engine,
                                            fragment_config, scoring_hash,
                                            args.min_hits_per_role, cache, score_writer)
            if not assignments:
                continue
            roles = sequence["roles"]
            masked_size = combination_count(assignments, roles)
            proxy_result = {
                "total": masked_size,
                "evaluated": 0,
                "exhaustive": True,
                "passing": masked_size,
                "pass_fraction": 1.0,
                "statistics": {},
            }
            selected = True
            if enumeration_config is not None:
                seed = deterministic_seed(
                    args.seed, reference_id, hypothesis["name"],
                    sequence["enumeration"], sequence["number"],
                )
                proxy_result = evaluate_proxy(
                    assignments,
                    roles,
                    proxy_engine,
                    enumeration_config,
                    args.max_proxy_combinations,
                    seed,
                    proxy_score_writer,
                    {
                        "reference": reference_id,
                        "hypothesis": hypothesis["name"],
                        "enumeration": sequence["enumeration"],
                        "reaction_sequence": sequence["number"],
                    },
                )
                selected = proxy_result["passing"] >= int(
                    enumeration_config.get("min_passing_combinations", 1)
                )
            mask_name = "%s_%s_RS%03d_reactant_combinations.npz" % (
                hypothesis["name"], sequence["enumeration"], sequence["number"])
            mask_path = ""
            if selected and not args.no_masks:
                write_mask(mask_dir / mask_name, sequence, assignments, file_cache)
                mask_path = "masks/%s" % mask_name
            original_size = product(file_cache[sequence["role_files"][role]]["rows"]
                                    for role in roles)
            allowed, component_hits = assignment_hit_counts(assignments, roles)
            manifest.append({
                "reference": reference_id, "hypothesis": hypothesis["name"],
                "mode": hypothesis["mode"], "enumeration": sequence["enumeration"],
                "reaction_sequence": sequence["number"],
                "selected": selected,
                "reactants": json.dumps(roles, separators=(",", ":")),
                "combination_sets": len(assignments),
                "scoring_profile": scoring_config["name"],
                "scoring_config_hash": scoring_hash,
                "allowed_reactants": allowed,
                "component_hits": json.dumps(
                    component_hits, sort_keys=True, separators=(",", ":")
                ),
                "original_size": original_size,
                "fragment_selected_size": masked_size,
                "proxy_mode": (
                    "exhaustive" if proxy_result["exhaustive"] else "sampled"
                ) if enumeration_config is not None else "disabled",
                "proxy_combinations_evaluated": proxy_result["evaluated"],
                "proxy_passing_combinations": proxy_result["passing"],
                "proxy_pass_fraction": "%.6f" % proxy_result["pass_fraction"],
                "proxy_statistics": json.dumps(
                    proxy_result["statistics"], sort_keys=True, separators=(",", ":")
                ),
                "mask_path": mask_path,
            })
    manifest_path = args.outdir / "selection.tsv"
    columns = (
        "reference", "hypothesis", "mode", "enumeration", "reaction_sequence",
        "selected", "reactants", "combination_sets", "scoring_profile",
        "scoring_config_hash", "allowed_reactants", "component_hits",
        "original_size", "fragment_selected_size", "proxy_mode",
        "proxy_combinations_evaluated", "proxy_passing_combinations",
        "proxy_pass_fraction", "proxy_statistics", "mask_path",
    )
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(manifest)
    if score_handle is not None:
        score_handle.close()
        print(score_path)
    if proxy_score_handle is not None:
        proxy_score_handle.close()
        print(proxy_score_path)
    selected_rows = [row for row in manifest if row["selected"]]
    print("selected_sequences=%d" % len(selected_rows))
    print("fragment_selected_combinations=%d" %
          sum(row["fragment_selected_size"] for row in selected_rows))
    print(manifest_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", type=Path, default=DEFAULT_REFERENCES)
    parser.add_argument("--reference", type=int, default=1, help="One-based reference number")
    parser.add_argument("--wuxi", type=Path, default=DEFAULT_WUXI)
    parser.add_argument("--enumeration", help="Optional enumeration ID, e.g. WXE0038")
    parser.add_argument("--reactants", type=Path, default=DEFAULT_REACTANTS)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--scoring-config", type=Path, default=DEFAULT_SCORING_CONFIG)
    parser.add_argument("--chemsailor-model", default=DEFAULT_CHEMSAILOR)
    parser.add_argument("--feature-db", type=Path, default=DEFAULT_FEATURE_DB)
    parser.add_argument("--arthor-db", type=Path, default=DEFAULT_ARTHOR_DB)
    parser.add_argument("--arthor-smiles", type=Path, default=DEFAULT_ARTHOR_SMILES)
    parser.add_argument("--arthor-dir", type=Path, default=arthor.DEFAULT_ARTHOR_DIR)
    parser.add_argument("--arthor-jobs", type=int, default=8)
    parser.add_argument("--uniprot", help="UniProt ID for proxy_bioml components")
    parser.add_argument("--bioml-root", type=Path, default=DEFAULT_BIOML_ROOT)
    parser.add_argument("--max-proxy-combinations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--min-hits-per-role", type=int, default=10)
    parser.add_argument("--no-masks", action="store_true",
                        help="Do not write optional factorised mask files")
    parser.add_argument("--write-component-scores", action="store_true")
    parser.add_argument("--write-proxy-scores", action="store_true")
    select(parser.parse_args())


if __name__ == "__main__":
    main()
