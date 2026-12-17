#!/usr/bin/env python3
"""Benchmark exhaustive synthon scoring followed by limited product rediscovery."""

import argparse
import csv
import hashlib
import heapq
import itertools
import json
import os
import sqlite3
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path

# The server RDKit and TensorFlow builds both load native protobuf code.  Load
# TensorFlow first, as target2pop does, to avoid duplicate descriptor
# registration when ChemSailor is initialised later in the scoring run.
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
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, inchi
try:
    from rdkit.Chem import rdFingerprintGenerator
except ImportError:  # Older server RDKit releases use the AllChem API.
    rdFingerprintGenerator = None


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import enumerate as enumeration  # noqa: E402
import select_enumerations as selection  # noqa: E402
from fragment import arthor  # noqa: E402
from fragment import features as fragment_features  # noqa: E402
from fragment.proxy import squared_cosine  # noqa: E402
from fragment.similarity import FragmentSimilarity  # noqa: E402
from reference import fragmentation  # noqa: E402


INDIVIDUAL_METHODS = ("ecfp4", "sybyl", "wecfp4", "chemsailor")
FRAGMENT_METHODS = INDIVIDUAL_METHODS + ("balanced", "rank_fusion")
PROXY_BASE_METHODS = ("wecfp4", "chemsailor", "balanced")
DEFAULT_CHEMSAILOR = "/opt/pharmenable/Models/ChemSpace.hdf5"
try:
    _ECFP4_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=1024
    ) if rdFingerprintGenerator is not None else None
except AttributeError:
    _ECFP4_GENERATOR = None


def ecfp4_fingerprint(molecule):
    """Return the 1024-bit binary ECFP4 used for product comparisons."""
    if _ECFP4_GENERATOR is not None:
        return _ECFP4_GENERATOR.GetFingerprint(molecule)
    return AllChem.GetMorganFingerprintAsBitVect(molecule, 2, nBits=1024)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_preparation(prepared, config_path):
    metadata_path = prepared / "preparation.json"
    if not metadata_path.is_file():
        raise ValueError("Prepared metadata was not found: %s" % metadata_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("config_sha256") != sha256_file(config_path):
        raise ValueError("GApars has changed; rerun prepare_rediscovery.py")
    for filename, details in metadata.get("reactant_files", {}).items():
        path = Path(filename)
        if not path.is_file() or details.get("sha256") != sha256_file(path):
            raise ValueError("Reactant file has changed; rerun preparation: %s" % path)
    if metadata.get("mode") == "wuxi_indexed":
        reactants_path = Path(metadata["reactants_path"])
        if (
            not reactants_path.is_file()
            or metadata.get("reactants_sha256") != sha256_file(reactants_path)
        ):
            raise ValueError(
                "Indexed WuXi reactants have changed; rerun preparation: %s" %
                reactants_path
            )
        for name, filename in metadata.get("feature_paths", {}).items():
            exists = (
                fragment_features.cfs_exists(filename)
                if name == "cfs" else Path(filename).is_file()
            )
            if not exists:
                raise ValueError("Indexed WuXi feature file was not found: %s" % filename)
    return metadata


def sequence_roles(sequence):
    if "roles" in sequence:
        return list(sequence["roles"])
    roles = []
    for _, _, step_roles, _ in sequence["steps"]:
        for role in step_roles:
            if role.startswith("r") and role not in roles:
                roles.append(role)
    return roles


def load_roles(path):
    rows = defaultdict(lambda: defaultdict(list))
    with Path(path).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            row["row_index"] = int(row["row_index"])
            row["feature_index"] = int(row["feature_index"])
            rows[row["sequence"]][row["role"]].append(row)
    for sequence in rows.values():
        for role, values in sequence.items():
            values.sort(key=lambda row: row["row_index"])
            if [row["row_index"] for row in values] != list(range(len(values))):
                raise ValueError("Non-contiguous row indices for role %s" % role)
    return rows


def target_hypotheses(target, reactants_path=None):
    molecule = Chem.MolFromSmiles(target)
    if molecule is None:
        raise ValueError("Invalid target SMILES")
    if reactants_path is not None:
        hypotheses = selection.make_hypotheses(molecule, reactants_path)
        output = [
            {
                "id": hypothesis["name"],
                "mode": hypothesis["mode"],
                "fragments": hypothesis["fragments"],
            }
            for hypothesis in hypotheses
        ]
        if not output:
            raise ValueError("No usable target fragmentations were generated")
        return molecule, output
    output = []
    mode_counts = defaultdict(int)
    for result in fragmentation.classify_all(molecule):
        if result["mode"] not in {"core", "coupling"}:
            continue
        mode_counts[result["mode"]] += 1
        fragmented = Chem.FragmentOnBonds(
            molecule, result["cut_bonds"], addDummies=True
        )
        mappings = []
        parts = Chem.GetMolFrags(
            fragmented, asMols=True, sanitizeFrags=True,
            fragsMolAtomMapping=mappings,
        )
        if result["mode"] == "core":
            core_number = max(
                range(len(parts)),
                key=lambda i: len(set(mappings[i]) & result["core_atoms"]),
            )
            named = {"core": parts[core_number]}
            branches = [part for i, part in enumerate(parts) if i != core_number]
            named.update({chr(ord("a") + i): part for i, part in enumerate(branches)})
        else:
            named = {chr(ord("a") + i): part for i, part in enumerate(parts)}
        output.append({
            "id": "%s%d" % (result["mode"], mode_counts[result["mode"]]),
            "mode": result["mode"],
            "fragments": {
                name: Chem.MolToSmiles(part, canonical=True)
                for name, part in named.items()
            },
        })
    if not output:
        raise ValueError("No usable target fragmentations were generated")
    return molecule, output


def indexed_target_hypothesis(target, sequence_name, role_codes,
                              sequence_objects, roles):
    """Build a target hypothesis from known indexed benchmark reactants."""
    molecule = Chem.MolFromSmiles(target)
    if molecule is None:
        raise ValueError("Invalid target SMILES")
    sequence = next(
        (item for item in sequence_objects if item["name"] == sequence_name),
        None,
    )
    if sequence is None:
        raise ValueError("Target sequence was not found: %s" % sequence_name)
    expected_roles = sequence_roles(sequence)
    if set(role_codes) != set(expected_roles):
        raise ValueError(
            "Target role codes for %s must name exactly: %s" %
            (sequence_name, ",".join(expected_roles))
        )

    selected = {}
    for role in expected_roles:
        matches = [
            row for row in roles[sequence_name][role]
            if row["code"] == role_codes[role]
        ]
        if len(matches) != 1:
            raise ValueError(
                "%s %s expected one indexed row for %s, found %d" %
                (sequence_name, role, role_codes[role], len(matches))
            )
        selected[role] = matches[0]

    fragments = {}
    peripheral_number = 0
    for role in expected_roles:
        if role in sequence["core_roles"]:
            name = "core"
        else:
            name = chr(ord("a") + peripheral_number)
            peripheral_number += 1
        fragments[name] = selected[role]["synthon"]
    mode = "core" if sequence["core_roles"] else "coupling"
    return molecule, [{
        "id": "indexed_%s" % sequence_name.replace("#", ""),
        "mode": mode,
        "fragments": fragments,
    }]


def write_fragments(path, target, hypotheses):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(("target", "hypothesis", "mode", "fragment", "smiles"))
        for hypothesis in hypotheses:
            for name, smiles in hypothesis["fragments"].items():
                writer.writerow((target, hypothesis["id"], hypothesis["mode"], name, smiles))


def score_key(sequence, hypothesis, role, fragment_name, component):
    return (sequence, hypothesis, role, fragment_name, component)


def role_fragment_assignments(role_names, fragment_names):
    """Assign every role while ensuring every reference fragment is covered."""
    role_names = tuple(role_names)
    fragment_names = tuple(fragment_names)
    if len(role_names) < len(fragment_names):
        return
    for assignment in itertools.product(fragment_names, repeat=len(role_names)):
        if set(assignment) == set(fragment_names):
            yield assignment


def assignment_fragments(value):
    return (value,) if isinstance(value, str) else tuple(value)


def sequence_fragment_assignments(sequence, hypothesis):
    """Return layouts shared with selection, retaining legacy compatibility."""
    role_names = sequence_roles(sequence)
    if "core_roles" not in sequence:
        for assignment in role_fragment_assignments(
            role_names, tuple(hypothesis["fragments"])
        ):
            yield assignment
        return
    selection_hypothesis = {
        "name": hypothesis["id"],
        "mode": hypothesis["mode"],
        "fragments": hypothesis["fragments"],
    }
    for layout in selection.fragment_role_assignments(
        sequence, selection_hypothesis
    ):
        yield tuple(
            names[0] if len(names) == 1 else tuple(names)
            for names in (layout[role] for role in role_names)
        )


def score_all_fragments(engine, roles, hypotheses, sequence_objects, output_path):
    scores = {}
    coverage = []
    calculated = {}
    for sequence in sequence_objects:
        sequence_name = sequence["name"]
        role_names = sequence_roles(sequence)
        compatible = []
        layouts_by_hypothesis = {}
        for hypothesis in hypotheses:
            layouts = list(sequence_fragment_assignments(sequence, hypothesis))
            if layouts:
                compatible.append(hypothesis)
                layouts_by_hypothesis[hypothesis["id"]] = layouts
        print(
            "Scoring %s: roles=%d compatible_fragmentations=%d" %
            (sequence_name, len(role_names), len(compatible))
        )
        for hypothesis in compatible:
            role_fragments = {role: set() for role in role_names}
            for assignment in layouts_by_hypothesis[hypothesis["id"]]:
                for role, role_assignment in zip(role_names, assignment):
                    role_fragments[role].update(
                        assignment_fragments(role_assignment)
                    )
            for role in role_names:
                feature_indices = [
                    row["feature_index"] for row in roles[sequence_name][role]
                ]
                for fragment_name in sorted(role_fragments[role]):
                    fragment_smiles = hypothesis["fragments"][fragment_name]
                    cache_key = (sequence_name, role, fragment_smiles)
                    if cache_key not in calculated:
                        calculated[cache_key] = engine.score_components(
                            fragment_smiles,
                            feature_indices,
                            INDIVIDUAL_METHODS,
                        )
                    components = calculated[cache_key]
                    for component in INDIVIDUAL_METHODS:
                        values = np.asarray(components[component], dtype=np.float32)
                        scores[score_key(
                            sequence_name, hypothesis["id"], role,
                            fragment_name, component,
                        )] = values
                        coverage.append({
                            "sequence": sequence_name,
                            "hypothesis": hypothesis["id"],
                            "role": role,
                            "fragment": fragment_name,
                            "component": component,
                            "reactants_scored": len(values),
                            "minimum": "%.3f" % float(values.min()),
                            "mean": "%.3f" % float(values.mean()),
                            "maximum": "%.3f" % float(values.max()),
                        })

    arrays = {}
    manifest = []
    for number, (key, values) in enumerate(sorted(scores.items())):
        array_name = "score_%06d" % number
        arrays[array_name] = values
        manifest.append({"array": array_name, "key": list(key)})
    arrays["metadata"] = np.asarray(json.dumps(manifest, separators=(",", ":")))
    np.savez_compressed(str(output_path), **arrays)
    return scores, coverage


def percentile_scores(values):
    if len(values) == 1:
        return np.ones(1, dtype=np.float32)
    order = np.argsort(-values, kind="stable")
    result = np.empty(len(values), dtype=np.float32)
    result[order] = 1.0 - np.arange(len(values), dtype=np.float32) / (len(values) - 1)
    return result


def method_values(scores, sequence, hypothesis, role, fragment_name, method,
                  derived_cache):
    key = (sequence, hypothesis, role, fragment_name, method)
    if key in derived_cache:
        return derived_cache[key]
    if method in INDIVIDUAL_METHODS:
        values = scores[score_key(sequence, hypothesis, role, fragment_name, method)]
    else:
        wecfp4 = scores[score_key(
            sequence, hypothesis, role, fragment_name, "wecfp4"
        )]
        chemsailor = scores[score_key(
            sequence, hypothesis, role, fragment_name, "chemsailor"
        )]
        if method == "balanced":
            values = np.sqrt(wecfp4 * chemsailor)
        elif method == "rank_fusion":
            values = 0.5 * (
                percentile_scores(wecfp4) + percentile_scores(chemsailor)
            )
        else:
            raise ValueError("Unknown fragment method %s" % method)
    derived_cache[key] = np.asarray(values, dtype=np.float32)
    return derived_cache[key]


def assigned_method_values(scores, sequence, hypothesis, role, assignment,
                           method, derived_cache):
    values = [
        method_values(
            scores, sequence, hypothesis, role, fragment_name, method,
            derived_cache,
        )
        for fragment_name in assignment_fragments(assignment)
    ]
    return np.sum(values, axis=0) if len(values) > 1 else values[0]


def top_indices(values, count):
    count = min(count, len(values))
    if count == len(values):
        selected = np.arange(len(values))
    else:
        selected = np.argpartition(-values, count - 1)[:count]
    return selected[np.argsort(-values[selected], kind="stable")]


def assignment_stream(sequence, role_names, hypothesis, assignment, method,
                      scores, derived_cache, top_k, sequence_object=None):
    candidates = []
    candidate_scores = []
    for role, role_assignment in zip(role_names, assignment):
        values = assigned_method_values(
            scores, sequence, hypothesis, role, role_assignment, method,
            derived_cache,
        )
        indices = top_indices(values, top_k)
        candidates.append(indices)
        candidate_scores.append(values[indices])

    start = tuple(0 for _ in role_names)
    heap = []
    seen = {start}

    def combined(position):
        return float(np.sum([
            candidate_scores[i][position[i]] for i in range(len(role_names))
        ]))

    heapq.heappush(heap, (-combined(start), start))
    while heap:
        negative_score, position = heapq.heappop(heap)
        row_indices = tuple(
            int(candidates[i][position[i]]) for i in range(len(role_names))
        )
        yield {
            "sequence": sequence,
            "roles": tuple(role_names),
            "row_indices": row_indices,
            "score": -negative_score,
            "hypothesis": hypothesis,
            "assignment": tuple(assignment),
            "sequence_object": sequence_object,
        }
        for dimension in range(len(role_names)):
            neighbour = list(position)
            neighbour[dimension] += 1
            neighbour = tuple(neighbour)
            if neighbour in seen or neighbour[dimension] >= len(candidates[dimension]):
                continue
            seen.add(neighbour)
            heapq.heappush(heap, (-combined(neighbour), neighbour))


def candidate_streams(method, hypotheses, sequence_objects, scores,
                      derived_cache, top_k):
    streams = []
    for sequence in sequence_objects:
        sequence_name = sequence["name"]
        role_names = sequence_roles(sequence)
        for hypothesis in hypotheses:
            for assignment in sequence_fragment_assignments(sequence, hypothesis):
                streams.append(iter(assignment_stream(
                    sequence_name, role_names, hypothesis["id"], assignment,
                    method, scores, derived_cache, top_k, sequence,
                )))
    return streams


def write_selected_reactants(path, hypotheses, sequence_objects, roles, scores,
                             derived_cache, top_k):
    columns = (
        "method", "sequence", "hypothesis", "assignment", "role",
        "fragment", "role_rank", "score", "row_index", "reactant_code",
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=columns, delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        for method in FRAGMENT_METHODS:
            for sequence in sequence_objects:
                sequence_name = sequence["name"]
                role_names = sequence_roles(sequence)
                for hypothesis in hypotheses:
                    for assignment_number, assignment in enumerate(
                        sequence_fragment_assignments(sequence, hypothesis), 1
                    ):
                        assignment_id = "%s_assignment%d" % (
                            hypothesis["id"], assignment_number
                        )
                        for role, role_assignment in zip(role_names, assignment):
                            values = assigned_method_values(
                                scores, sequence_name, hypothesis["id"], role,
                                role_assignment, method, derived_cache,
                            )
                            for rank, row_index in enumerate(
                                top_indices(values, top_k), 1
                            ):
                                record = roles[sequence_name][role][int(row_index)]
                                writer.writerow({
                                    "method": method,
                                    "sequence": sequence_name,
                                    "hypothesis": hypothesis["id"],
                                    "assignment": assignment_id,
                                    "role": role,
                                    "fragment": "+".join(
                                        assignment_fragments(role_assignment)
                                    ),
                                    "role_rank": rank,
                                    "score": "%.6f" % values[row_index],
                                    "row_index": int(row_index),
                                    "reactant_code": record["code"],
                                })


def merge_streams(streams, limit=None):
    heap = []
    serial = itertools.count()
    for stream in streams:
        try:
            item = next(stream)
        except StopIteration:
            continue
        heapq.heappush(heap, (-item["score"], next(serial), item, stream))
    seen = set()
    yielded = 0
    while heap and (limit is None or yielded < limit):
        _, _, item, stream = heapq.heappop(heap)
        key = (item["sequence"], item["row_indices"])
        if key not in seen:
            seen.add(key)
            yielded += 1
            yield item
        try:
            following = next(stream)
            heapq.heappush(
                heap, (-following["score"], next(serial), following, stream)
            )
        except StopIteration:
            pass


class ProductCache(object):
    def __init__(self, path, sequences, roles, fixed_smiles, cache_token=""):
        self.connection = sqlite3.connect(str(path))
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS products ("
            "cache_key TEXT PRIMARY KEY, smiles TEXT, inchikey TEXT)"
        )
        self.sequences = {sequence["name"]: sequence for sequence in sequences}
        self.roles = roles
        self.cache_token = cache_token
        self.fixed = {}
        for label, smiles in fixed_smiles.items():
            molecule = Chem.MolFromSmiles(smiles)
            if molecule is None:
                raise ValueError("Invalid fixed reactant %s" % label)
            self.fixed[label] = molecule
        self.molecules = {}

    def key(self, item):
        return "%s|%s|%s" % (
            self.cache_token,
            item["sequence"],
            ",".join(map(str, item["row_indices"])),
        )

    def product(self, item):
        cache_key = self.key(item)
        cached = self.connection.execute(
            "SELECT smiles, inchikey FROM products WHERE cache_key=?", (cache_key,)
        ).fetchone()
        if cached is not None:
            return cached[0] or None, cached[1] or None

        selected = {}
        for role, row_index in zip(item["roles"], item["row_indices"]):
            record = self.roles[item["sequence"]][role][row_index]
            molecule_key = (item["sequence"], role, row_index, "synthon")
            molecule = self.molecules.get(molecule_key)
            if molecule is None:
                molecule = Chem.MolFromSmiles(record["synthon"])
                if molecule is None:
                    raise ValueError("Invalid synthon for %s" % record["code"])
                self.molecules[molecule_key] = molecule
            selected[role] = {"mol": molecule}
        product = enumeration.run_sequence(
            self.sequences[item["sequence"]], selected, self.fixed
        )
        if product is None:
            selected = {}
            for role, row_index in zip(item["roles"], item["row_indices"]):
                record = self.roles[item["sequence"]][role][row_index]
                molecule_key = (item["sequence"], role, row_index, "smiles")
                molecule = self.molecules.get(molecule_key)
                if molecule is None:
                    molecule = Chem.MolFromSmiles(record["smiles"])
                    if molecule is None:
                        raise ValueError("Invalid reactant SMILES for %s" % record["code"])
                    self.molecules[molecule_key] = molecule
                selected[role] = {"mol": molecule}
            product = enumeration.run_sequence(
                self.sequences[item["sequence"]], selected, self.fixed
            )
        if product is None:
            result = (None, None)
        else:
            smiles = Chem.MolToSmiles(product, canonical=True)
            inchikey = inchi.MolToInchiKey(product)
            result = (smiles, inchikey or None)
        self.connection.execute(
            "INSERT OR REPLACE INTO products VALUES (?, ?, ?)",
            (cache_key, result[0] or "", result[1] or ""),
        )
        return result

    def commit(self):
        self.connection.commit()

    def close(self):
        self.connection.commit()
        self.connection.close()


def role_ranks(item, method, scores, derived_cache):
    ranks = {}
    for role, row_index, role_assignment in zip(
        item["roles"], item["row_indices"], item.get("assignment", ())
    ):
        values = assigned_method_values(
            scores, item["sequence"], item["hypothesis"], role,
            role_assignment, method, derived_cache,
        )
        ranks[role] = int(np.count_nonzero(values > values[row_index]) + 1)
    return ranks


def evaluate_method(method, candidates, product_cache, roles, target_key,
                    target_fingerprint,
                    max_combinations, top_count, output_path,
                    scores=None, derived_cache=None):
    started = time.time()
    attempted = failures = duplicates = valid = 0
    seen_products = set()
    target_rank = None
    target_item = None
    best_similarity = -1.0
    best_similarity_rank = None
    best_similarity_smiles = ""
    best_similarity_key = ""
    top_rows = []
    for item in candidates:
        if attempted >= max_combinations:
            break
        attempted += 1
        smiles, product_key = product_cache.product(item)
        if not product_key:
            failures += 1
            continue
        valid += 1
        if product_key in seen_products:
            duplicates += 1
            continue
        seen_products.add(product_key)
        unique_rank = len(seen_products)
        product = Chem.MolFromSmiles(smiles)
        if product is None:
            raise ValueError("Could not parse enumerated product: %s" % smiles)
        target_similarity = DataStructs.TanimotoSimilarity(
            target_fingerprint, ecfp4_fingerprint(product)
        )
        if target_similarity > best_similarity:
            best_similarity = target_similarity
            best_similarity_rank = unique_rank
            best_similarity_smiles = smiles
            best_similarity_key = product_key
        codes = [
            roles[item["sequence"]][role][row_index]["code"]
            for role, row_index in zip(item["roles"], item["row_indices"])
        ]
        if len(top_rows) < top_count:
            top_rows.append({
                "rank": unique_rank,
                "score": "%.6f" % item["score"],
                "smiles": smiles,
                "inchikey": product_key,
                "sequence": item["sequence"],
                "reactant_codes": "+".join(codes),
                "hypothesis": item.get("hypothesis", ""),
                "target_ecfp4_similarity": "%.6f" % target_similarity,
            })
        if product_key == target_key:
            target_rank = unique_rank
            target_item = dict(item)
            target_item["codes"] = codes
            if len(top_rows) >= top_count:
                break
    product_cache.commit()

    columns = (
        "rank", "score", "smiles", "inchikey", "sequence",
        "reactant_codes", "hypothesis", "target_ecfp4_similarity",
    )
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=columns, delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(top_rows)

    ranks = {}
    if target_item is not None and method in FRAGMENT_METHODS:
        ranks = role_ranks(target_item, method, scores, derived_cache)
    return {
        "method": method,
        "target_found": str(target_rank is not None),
        "target_unique_product_rank": target_rank or "",
        "combinations_enumerated": attempted,
        "valid_products": valid,
        "unique_products": len(seen_products),
        "reaction_failures": failures,
        "duplicate_products": duplicates,
        "target_reactant_codes": (
            "+".join(target_item["codes"]) if target_item else ""
        ),
        "full_role_ranks": json.dumps(ranks, sort_keys=True, separators=(",", ":")),
        "best_fragmentation": target_item.get("hypothesis", "") if target_item else "",
        "best_product_ecfp4_similarity": (
            "%.6f" % best_similarity if best_similarity >= 0.0 else ""
        ),
        "best_product_rank": best_similarity_rank or "",
        "best_product_smiles": best_similarity_smiles,
        "best_product_inchikey": best_similarity_key,
        "runtime_seconds": "%.2f" % (time.time() - started),
    }


def combo_fragment_score(item, component, hypotheses, scores):
    best = (-1.0, "", ())
    role_names = item["roles"]
    for hypothesis in hypotheses:
        sequence = item.get("sequence_object")
        assignments = (
            sequence_fragment_assignments(sequence, hypothesis)
            if sequence is not None else
            role_fragment_assignments(role_names, tuple(hypothesis["fragments"]))
        )
        for assignment in assignments:
            value = 0.0
            for role, row_index, role_assignment in zip(
                role_names, item["row_indices"], assignment
            ):
                value += sum(
                    float(scores[score_key(
                        item["sequence"], hypothesis["id"], role,
                        fragment_name, component,
                    )][row_index])
                    for fragment_name in assignment_fragments(role_assignment)
                )
            if value > best[0]:
                best = (value, hypothesis["id"], assignment)
    return best


def proxy_candidates(engine, pool, hypotheses, roles, scores, target_smiles):
    if not pool:
        return {"proxy_sim": [], "combined_proxy": []}
    proxy_values = np.empty(len(pool), dtype=np.float32)
    target_embedding = engine.embedding_for_smiles(target_smiles)
    for start in range(0, len(pool), 10000):
        batch = pool[start:start + 10000]
        indices = np.asarray([
            [roles[item["sequence"]][role][row_index]["feature_index"]
             for role, row_index in zip(item["roles"], item["row_indices"])]
            for item in batch
        ], dtype=np.int64)
        embeddings = engine.embeddings[indices].sum(axis=1)
        proxy_values[start:start + len(batch)] = squared_cosine(
            embeddings, target_embedding
        )

    proxy_items = []
    combined_items = []
    for index, original in enumerate(pool):
        wecfp4, hypothesis, assignment = combo_fragment_score(
            original, "wecfp4", hypotheses, scores
        )
        chemsailor, _, _ = combo_fragment_score(
            original, "chemsailor", hypotheses, scores
        )
        proxy_item = dict(original)
        proxy_item.update({
            "score": float(proxy_values[index]),
            "hypothesis": hypothesis,
            "assignment": assignment,
        })
        combined_item = dict(proxy_item)
        role_count = float(len(original["roles"]))
        combined_item["score"] = float(
            (wecfp4 / role_count + chemsailor / role_count + proxy_values[index])
            / 3.0
        )
        proxy_items.append(proxy_item)
        combined_items.append(combined_item)
    proxy_items.sort(key=lambda item: item["score"], reverse=True)
    combined_items.sort(key=lambda item: item["score"], reverse=True)
    return {"proxy_sim": proxy_items, "combined_proxy": combined_items}


def write_table(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=columns, delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    config_path = args.ga_pars.resolve()
    prepared = args.prepared.resolve()
    outdir = args.outdir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    top_dir = outdir / "top_products"
    top_dir.mkdir(exist_ok=True)

    preparation = validate_preparation(prepared, config_path)
    reactant_files, fixed_smiles, product_sequences = enumeration.parse_config(
        config_path
    )
    del reactant_files
    roles = load_roles(prepared / "roles.tsv")
    if preparation.get("mode") == "wuxi_indexed":
        wuxi_root = Path(preparation["wuxi_root"])
        reactants_path = Path(preparation["reactants_path"])
        feature_paths = {
            name: Path(path)
            for name, path in preparation["feature_paths"].items()
        }
        sequences = selection.parse_configs(
            wuxi_root, preparation["enumeration"]
        )
        for sequence in sequences:
            sequence["name"] = "RS#%d" % sequence["number"]
        parsed_by_name = {
            sequence["name"]: sequence for sequence in product_sequences
        }
        if len(sequences) != len(product_sequences):
            raise ValueError(
                "Selection and enumeration parsers found different sequence counts"
            )
        for sequence in sequences:
            parsed = parsed_by_name.get(sequence["name"])
            if parsed is None or sequence["roles"] != sequence_roles(parsed):
                raise ValueError(
                    "Selection and enumeration parsers disagree for %s" %
                    sequence["name"]
                )
    else:
        sequences = product_sequences
        reactants_path = prepared / "reactants.tsv"
        feature_paths = {
            "cfs": prepared / "features" / "reactants.atm_map.cfs",
            "arthor_db": prepared / "features" / "reactants.atfp",
            "arthor_smiles": prepared / "features" / "reactants.arthor.smi",
        }
    if args.target_sequence:
        if preparation.get("mode") != "wuxi_indexed":
            raise ValueError(
                "--target-sequence requires indexed WuXi preparation"
            )
        target_molecule, hypotheses = indexed_target_hypothesis(
            args.target, args.target_sequence, args.target_role_codes,
            sequences, roles,
        )
    else:
        target_molecule, hypotheses = target_hypotheses(
            args.target,
            reactants_path if preparation.get("mode") == "wuxi_indexed" else None,
        )
    target_smiles = Chem.MolToSmiles(target_molecule, canonical=True)
    target_key = inchi.MolToInchiKey(target_molecule)
    target_fingerprint = ecfp4_fingerprint(target_molecule)
    write_fragments(outdir / "target_fragments.tsv", target_smiles, hypotheses)
    compatible_count = sum(
        bool(tuple(sequence_fragment_assignments(sequence, hypothesis)))
        for sequence in sequences for hypothesis in hypotheses
    )
    if not compatible_count:
        raise ValueError(
            "No target fragmentation has no more fragments than a reaction sequence has roles"
        )
    print(
        "Target %s: %d fragmentation hypotheses" %
        (target_key, len(hypotheses))
    )

    engine = FragmentSimilarity(
        feature_paths["cfs"],
        args.chemsailor_model,
        reactants_path=reactants_path,
        production_path=args.production_path,
        arthor_db=feature_paths["arthor_db"],
        arthor_smiles=feature_paths["arthor_smiles"],
        arthor_dir=args.arthor_dir,
        arthor_jobs=args.arthor_jobs,
    )
    scores, coverage = score_all_fragments(
        engine, roles, hypotheses, sequences, outdir / "fragment_scores.npz"
    )
    coverage_columns = (
        "sequence", "hypothesis", "role", "fragment", "component",
        "reactants_scored", "minimum", "mean", "maximum",
    )
    write_table(outdir / "fragment_coverage.tsv", coverage_columns, coverage)

    derived_cache = {}
    write_selected_reactants(
        outdir / "selected_reactants.tsv",
        hypotheses,
        sequences,
        roles,
        scores,
        derived_cache,
        args.role_top_k,
    )
    product_cache = ProductCache(
        outdir / "products.sqlite",
        product_sequences,
        roles,
        fixed_smiles,
        hashlib.sha256(
            json.dumps(preparation, sort_keys=True).encode("utf-8")
        ).hexdigest(),
    )
    ranking_rows = []
    try:
        for method in FRAGMENT_METHODS:
            print("Ranking fragment method: %s" % method)
            streams = candidate_streams(
                method, hypotheses, sequences, scores, derived_cache,
                args.role_top_k,
            )
            ranking_rows.append(evaluate_method(
                method,
                merge_streams(streams, args.max_combinations),
                product_cache,
                roles,
                target_key,
                target_fingerprint,
                args.max_combinations,
                args.top,
                top_dir / (method + ".tsv"),
                scores,
                derived_cache,
            ))

        if not args.fragment_only:
            pool_by_key = {}
            for method in PROXY_BASE_METHODS:
                streams = candidate_streams(
                    method, hypotheses, sequences, scores, derived_cache,
                    args.role_top_k,
                )
                for item in merge_streams(streams, args.proxy_pool):
                    key = (item["sequence"], item["row_indices"])
                    pool_by_key.setdefault(key, item)
            reranked = proxy_candidates(
                engine, list(pool_by_key.values()), hypotheses, roles, scores,
                target_smiles,
            )
            for method in ("proxy_sim", "combined_proxy"):
                print("Ranking product-proxy method: %s" % method)
                ranking_rows.append(evaluate_method(
                    method,
                    iter(reranked[method]),
                    product_cache,
                    roles,
                    target_key,
                    target_fingerprint,
                    args.max_combinations,
                    args.top,
                    top_dir / (method + ".tsv"),
                ))
    finally:
        product_cache.close()

    for row in ranking_rows:
        row["target_inchikey"] = target_key
        row["role_top_k"] = args.role_top_k
        row["proxy_pool"] = "" if args.fragment_only else args.proxy_pool
    ranking_columns = (
        "method", "target_found", "target_unique_product_rank",
        "combinations_enumerated", "valid_products", "unique_products",
        "reaction_failures", "duplicate_products", "target_reactant_codes",
        "full_role_ranks", "best_fragmentation", "runtime_seconds",
        "best_product_ecfp4_similarity", "best_product_rank",
        "best_product_smiles", "best_product_inchikey",
        "target_inchikey", "role_top_k", "proxy_pool",
    )
    rankings_path = outdir / "rankings.tsv"
    write_table(rankings_path, ranking_columns, ranking_rows)
    print(rankings_path)
    return rankings_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ga_pars", type=Path)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument(
        "--target-sequence",
        help="Known indexed sequence for a prepared benchmark target, e.g. RS#58",
    )
    parser.add_argument(
        "--target-role-code", action="append", default=[], metavar="ROLE=CODE",
        help="Known indexed reactant for one target role; repeat for every role",
    )
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--role-top-k", type=int, default=1000)
    parser.add_argument("--max-combinations", type=int, default=100000)
    parser.add_argument("--proxy-pool", type=int, default=100000)
    parser.add_argument(
        "--fragment-only", action="store_true",
        help="Run fragment ranking methods without product-proxy reranking",
    )
    parser.add_argument("--top", type=int, default=100)
    parser.add_argument("--chemsailor-model", default=DEFAULT_CHEMSAILOR)
    parser.add_argument("--production-path", default="/opt/pharmenable/Production")
    parser.add_argument("--arthor-dir", type=Path, default=arthor.DEFAULT_ARTHOR_DIR)
    parser.add_argument("--arthor-jobs", type=int, default=8)
    args = parser.parse_args()
    args.target_role_codes = {}
    for value in args.target_role_code:
        if "=" not in value:
            parser.error("--target-role-code must use ROLE=CODE")
        role, code = value.split("=", 1)
        if not role or not code or role in args.target_role_codes:
            parser.error("invalid or duplicate --target-role-code: %s" % value)
        args.target_role_codes[role] = code
    if bool(args.target_sequence) != bool(args.target_role_codes):
        parser.error(
            "--target-sequence and --target-role-code must be supplied together"
        )
    for name in ("role_top_k", "max_combinations", "proxy_pool", "top"):
        if getattr(args, name) < 1:
            parser.error("--%s must be at least 1" % name.replace("_", "-"))
    try:
        run(args)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
