#!/usr/bin/env python3
"""Prepare all GApars synthons for exhaustive fragment-level scoring."""

import argparse
import csv
import hashlib
import json
import logging
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
CONVERTERS = SCRIPTS / "converters"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(CONVERTERS))

import enumerate as enumeration  # noqa: E402
import select_enumerations as selection  # noqa: E402
import wuxi as wuxi_converter  # noqa: E402
from fragment import arthor, features  # noqa: E402
from rdkit import Chem  # noqa: E402
from rdkit.Chem import AllChem  # noqa: E402


wuxi_converter.Chem = Chem
wuxi_converter.AllChem = AllChem


LOG = logging.getLogger("prepare_rediscovery")
ROLE_COLUMNS = (
    "sequence", "role", "row_index", "code", "smiles", "synthon",
    "feature_index", "reactant_file", "source_index",
)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sequence_roles(sequence):
    roles = []
    for _, _, step_roles, _ in sequence["steps"]:
        for role in step_roles:
            if role.startswith("r") and role not in roles:
                roles.append(role)
    return roles


def read_reactants(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fields = {name.lower(): name for name in (reader.fieldnames or ())}
        if "smiles" not in fields:
            raise ValueError("%s: missing column SMILES" % path)
        code_fields = [
            fields[name]
            for name in ("code", "catalog_id", "id", "wxid", "reactant_id")
            if name in fields
        ]
        if not code_fields:
            raise ValueError(
                "%s: missing code, catalog_id, ID, wxid or reactant_id column"
                % path
            )
        synthon_field = fields.get("smiles_synthon")
        LOG.info(
            "Reading %s: smiles=%s code_priority=%s supplied_synthon=%s",
            path,
            fields["smiles"],
            ",".join(code_fields),
            synthon_field or "no",
        )
        rows = []
        for line_number, row in enumerate(reader, 2):
            smiles = (row[fields["smiles"]] or "").strip()
            code = next(
                ((row[name] or "").strip() for name in code_fields
                 if (row[name] or "").strip()),
                "",
            )
            synthon = (row[synthon_field] or "").strip() if synthon_field else ""
            if not smiles or not code:
                raise ValueError("%s:%d: blank SMILES or reactant code" %
                                 (path, line_number))
            rows.append({
                "SMILES": smiles,
                "SMILES_synthon": synthon,
                "code": code,
                "source_line": line_number,
            })
    if not rows:
        raise ValueError("No reactants found in %s" % path)
    LOG.info("Read %d reactants from %s", len(rows), path)
    return rows


def first_role_use(sequence, role):
    for reaction_name, reaction, step_roles, _ in sequence["steps"]:
        for position, step_role in enumerate(step_roles):
            if step_role == role:
                return reaction_name, reaction, position
    raise ValueError("Role %s is not used by %s" % (role, sequence["name"]))


def infer_role_synthons(rows, sequence, role, path):
    """Return reaction-specific synthons, retaining supplied synthons verbatim."""
    if all(row["SMILES_synthon"] for row in rows):
        LOG.info(
            "%s %s: using %d supplied synthons from %s",
            sequence["name"], role, len(rows), path,
        )
        return rows

    reaction_name, reaction, position = first_role_use(sequence, role)
    smarts = AllChem.ReactionToSmarts(reaction)
    source = "%s %s/%s" % (path, sequence["name"], reaction_name)
    LOG.info(
        "%s %s: inferring synthons from reaction=%r reactant_position=%d "
        "source_rows=%d file=%s",
        sequence["name"], role, reaction_name, position + 1, len(rows), path,
    )
    LOG.debug("%s %s reaction SMARTS: %s", sequence["name"], role, smarts)
    try:
        prepared = wuxi_converter.prepare_synthon_reaction(
            smarts, position, source
        )
    except ValueError as exc:
        if "No product attachment found" not in str(exc):
            raise
        prepared = None
        LOG.info(
            "%s %s: reaction has no intermolecular product attachment; "
            "using canonical parent structures",
            sequence["name"], role,
        )

    inferred = []
    for row_number, row in enumerate(rows, 1):
        if row_number == 1 or row_number % 10000 == 0:
            LOG.info(
                "%s %s: processing reactant %d/%d",
                sequence["name"], role, row_number, len(rows),
            )
        if row["SMILES_synthon"]:
            synthons = [row["SMILES_synthon"]]
        else:
            molecule = Chem.MolFromSmiles(row["SMILES"])
            if molecule is None:
                raise ValueError(
                    "%s:%d: invalid SMILES" % (path, row["source_line"])
                )
            if prepared is None:
                synthons = [Chem.MolToSmiles(molecule, canonical=True)]
            else:
                try:
                    synthons = wuxi_converter.reactant_synthons(
                        molecule,
                        prepared,
                        "%s:%d (%s)" %
                        (path, row["source_line"], row["code"]),
                    )
                except ValueError as exc:
                    LOG.error(
                        "Synthon inference failed: sequence=%s reaction=%r "
                        "role=%s reactant_position=%d file=%s line=%d code=%s",
                        sequence["name"], reaction_name, role, position + 1,
                        path, row["source_line"], row["code"],
                    )
                    LOG.error("Reactant SMILES: %s", row["SMILES"])
                    LOG.error("Reaction SMARTS: %s", smarts)
                    LOG.error("RDKit/converter error: %s", exc)
                    raise ValueError(
                        "Synthon inference failed for %s %s reaction=%r "
                        "position=%d at %s:%d code=%s: %s" % (
                            sequence["name"], role, reaction_name, position + 1,
                            path, row["source_line"], row["code"], exc,
                        )
                    ) from exc
        for synthon in synthons:
            inferred.append({**row, "SMILES_synthon": synthon})
    LOG.info(
        "%s %s: generated %d synthons from %d reactants",
        sequence["name"], role, len(inferred), len(rows),
    )
    return inferred


def write_roles(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=ROLE_COLUMNS, delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def prepare_wuxi_indexed(config_path, outdir, wuxi_root):
    """Prepare roles from the same indexed rows used by select_enumerations."""
    config_path = Path(config_path).resolve()
    outdir = Path(outdir).resolve()
    wuxi_root = Path(wuxi_root).resolve()
    enumeration_id = config_path.name.split("_gapars", 1)[0]
    expected_config = (wuxi_root / config_path.name).resolve()
    if config_path != expected_config:
        raise ValueError(
            "Indexed WuXi config must be directly under --wuxi-root: %s" %
            expected_config
        )

    reactants_path = wuxi_root / "reactants.tsv"
    feature_dir = wuxi_root / "features"
    feature_paths = {
        "cfs": feature_dir / "reactants.atm_map.cfs",
        "sybyl": feature_dir / "reactants.atm_map.sybyl.npy",
        "arthor_db": feature_dir / "reactants.atfp",
        "arthor_smiles": feature_dir / "reactants.arthor.smi",
        "metadata": feature_dir / "reactants.features.json",
    }
    required = [config_path, reactants_path] + [
        path for name, path in feature_paths.items() if name != "cfs"
    ]
    missing = [path for path in required if not path.is_file()]
    if not features.cfs_exists(feature_paths["cfs"]):
        missing.append(feature_paths["cfs"])
    if missing:
        raise ValueError("Required indexed WuXi input was not found: %s" % missing[0])

    sequences = selection.parse_configs(wuxi_root, enumeration_id)
    if not sequences:
        raise ValueError("No sequences found for %s under %s" %
                         (enumeration_id, wuxi_root))
    rows_by_use, _ = selection.load_reactant_index(
        reactants_path, wuxi_root
    )

    role_rows = []
    sequence_summary = []
    used_feature_indices = set()
    for sequence in sequences:
        sequence_name = "RS#%d" % sequence["number"]
        size = 1
        LOG.info(
            "%s: loading indexed roles %s", sequence_name,
            ",".join(sequence["roles"]),
        )
        for role in sequence["roles"]:
            rows = selection.candidate_rows(sequence, role, rows_by_use)
            if not rows:
                raise ValueError(
                    "%s %s has no indexed candidates for %s" %
                    (sequence_name, role, enumeration_id)
                )
            size *= len(rows)
            relative_path = sequence["role_files"][role]
            for row_index, row in enumerate(rows):
                feature_index = int(row["feature_index"])
                used_feature_indices.add(feature_index)
                role_rows.append({
                    "sequence": sequence_name,
                    "role": role,
                    "row_index": str(row_index),
                    "code": row["reactant_id"],
                    "smiles": row["smiles"],
                    "synthon": row["synthon"],
                    "feature_index": str(feature_index),
                    "reactant_file": relative_path,
                    "source_index": str(row["index"]),
                })
        sequence_summary.append({
            "sequence": sequence_name,
            "roles": sequence["roles"],
            "core_roles": sequence["core_roles"],
            "combination_count": size,
        })
        LOG.info(
            "%s: prepared %d indexed roles; candidate combinations=%d",
            sequence_name, len(sequence["roles"]), size,
        )

    outdir.mkdir(parents=True, exist_ok=True)
    roles_path = outdir / "roles.tsv"
    write_roles(roles_path, role_rows)
    metadata = {
        "version": 2,
        "mode": "wuxi_indexed",
        "enumeration": enumeration_id,
        "config_path": str(config_path),
        "config_sha256": sha256(config_path),
        "wuxi_root": str(wuxi_root),
        "reactants_path": str(reactants_path),
        "reactants_sha256": sha256(reactants_path),
        "feature_paths": {
            name: str(path) for name, path in feature_paths.items()
        },
        # The indexed structures, synthons and source-row mappings are all in
        # reactants.tsv. Raw source changes are irrelevant until it is rebuilt.
        "reactant_files": {},
        "sequences": sequence_summary,
        "role_rows": len(role_rows),
        "unique_synthons": len(used_feature_indices),
    }
    metadata_path = outdir / "preparation.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    LOG.info("Wrote indexed role mapping: %s", roles_path)
    LOG.info("Reusing indexed WuXi features: %s", feature_dir)
    print("sequences=%d" % len(sequence_summary))
    print("role_rows=%d" % len(role_rows))
    print("unique_synthons=%d" % len(used_feature_indices))
    print(metadata_path)
    return metadata_path


def prepare(config_path, outdir, workers=None, gen_cs_command="genCSfeats.py",
            production_path=features.DEFAULT_PRODUCTION,
            arthor_dir=arthor.DEFAULT_ARTHOR_DIR, arthor_jobs=8,
            skip_features=False, wuxi_root=None):
    if wuxi_root is not None:
        return prepare_wuxi_indexed(config_path, outdir, wuxi_root)
    config_path = Path(config_path).resolve()
    outdir = Path(outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    LOG.info("Preparing GApars: %s", config_path)
    LOG.info("Preparation output: %s", outdir)
    reactant_files, _, sequences = enumeration.parse_config(config_path)
    LOG.info(
        "Parsed %d reaction sequences and %d reactant labels",
        len(sequences), len(reactant_files),
    )

    role_rows = []
    feature_indices = {}
    file_cache = {}
    sequence_summary = []
    for sequence in sequences:
        roles = sequence_roles(sequence)
        LOG.info("%s: preparing roles %s", sequence["name"], ",".join(roles))
        size = 1
        for role in roles:
            path = reactant_files.get(role)
            if path is None:
                raise ValueError("Undefined reactant role %s" % role)
            if path not in file_cache:
                file_cache[path] = read_reactants(path)
            rows = infer_role_synthons(file_cache[path], sequence, role, path)
            size *= len(rows)
            for row_index, row in enumerate(rows):
                synthon = row["SMILES_synthon"]
                if synthon not in feature_indices:
                    feature_indices[synthon] = len(feature_indices)
                role_rows.append({
                    "sequence": sequence["name"],
                    "role": role,
                    "row_index": str(row_index),
                    "code": row["code"],
                    "smiles": row["SMILES"],
                    "synthon": synthon,
                    "feature_index": str(feature_indices[synthon]),
                    "reactant_file": str(path),
                    "source_index": str(row["source_line"] - 2),
                })
        sequence_summary.append({
            "sequence": sequence["name"],
            "roles": roles,
            "combination_count": size,
        })
        LOG.info(
            "%s: prepared %d roles; candidate combinations=%d",
            sequence["name"], len(roles), size,
        )

    roles_path = outdir / "roles.tsv"
    write_roles(roles_path, role_rows)

    reactants_path = outdir / "reactants.tsv"
    by_index = [None] * len(feature_indices)
    for synthon, index in feature_indices.items():
        by_index[index] = synthon
    with reactants_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(("synthon", "feature_index"))
        for index, synthon in enumerate(by_index):
            writer.writerow((synthon, index))

    metadata = {
        "version": 1,
        "config_path": str(config_path),
        "config_sha256": sha256(config_path),
        "reactant_files": {
            str(path): {"rows": len(rows), "sha256": sha256(path)}
            for path, rows in file_cache.items()
        },
        "sequences": sequence_summary,
        "role_rows": len(role_rows),
        "unique_synthons": len(feature_indices),
    }
    metadata_path = outdir / "preparation.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    LOG.info("Wrote role mapping: %s", roles_path)
    LOG.info("Wrote unique synthon mapping: %s", reactants_path)
    LOG.info("Wrote preparation metadata: %s", metadata_path)

    if not skip_features:
        LOG.info(
            "Generating ChemSailor, SYBYL and Arthor features for %d unique synthons",
            len(feature_indices),
        )
        features.build_features(
            reactants_path,
            outdir / "features",
            command=gen_cs_command,
            workers=workers,
            production_path=production_path,
            arthor_dir=arthor_dir,
            arthor_jobs=arthor_jobs,
        )
        LOG.info("Feature generation complete: %s", outdir / "features")
    else:
        LOG.info("Feature generation skipped")
    print("sequences=%d" % len(sequence_summary))
    print("role_rows=%d" % len(role_rows))
    print("unique_synthons=%d" % len(feature_indices))
    print(metadata_path)
    return metadata_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ga_pars", type=Path)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--gen-cs-command", default="genCSfeats.py")
    parser.add_argument("--production-path", default=features.DEFAULT_PRODUCTION)
    parser.add_argument("--arthor-dir", type=Path, default=arthor.DEFAULT_ARTHOR_DIR)
    parser.add_argument("--arthor-jobs", type=int, default=8)
    parser.add_argument(
        "--wuxi-root", type=Path,
        help="Reuse the indexed reactants and features used by select_enumerations",
    )
    parser.add_argument("--skip-features", action="store_true",
                        help="Write mappings without server feature generation")
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        prepare(
            args.ga_pars, args.outdir, args.workers, args.gen_cs_command,
            args.production_path, args.arthor_dir, args.arthor_jobs,
            args.skip_features, args.wuxi_root,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
