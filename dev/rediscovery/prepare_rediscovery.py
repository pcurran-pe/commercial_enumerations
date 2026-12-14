#!/usr/bin/env python3
"""Prepare all GApars synthons for exhaustive fragment-level scoring."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import enumerate as enumeration  # noqa: E402
from fragment import arthor, features  # noqa: E402


ROLE_COLUMNS = (
    "sequence", "role", "row_index", "code", "smiles", "synthon",
    "feature_index", "reactant_file",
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
        required = {"SMILES", "SMILES_synthon", "code"}
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(
                "%s: missing columns %s" % (path, ", ".join(sorted(missing)))
            )
        rows = []
        for line_number, row in enumerate(reader, 2):
            values = {name: (row[name] or "").strip() for name in required}
            if not all(values.values()):
                raise ValueError("%s:%d: blank reactant value" % (path, line_number))
            rows.append(values)
    if not rows:
        raise ValueError("No reactants found in %s" % path)
    return rows


def prepare(config_path, outdir, workers=None, gen_cs_command="genCSfeats.py",
            production_path=features.DEFAULT_PRODUCTION,
            arthor_dir=arthor.DEFAULT_ARTHOR_DIR, arthor_jobs=8,
            skip_features=False):
    config_path = Path(config_path).resolve()
    outdir = Path(outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    reactant_files, _, sequences = enumeration.parse_config(config_path)

    role_rows = []
    feature_indices = {}
    file_cache = {}
    sequence_summary = []
    for sequence in sequences:
        roles = sequence_roles(sequence)
        size = 1
        for role in roles:
            path = reactant_files.get(role)
            if path is None:
                raise ValueError("Undefined reactant role %s" % role)
            if path not in file_cache:
                file_cache[path] = read_reactants(path)
            rows = file_cache[path]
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
                })
        sequence_summary.append({
            "sequence": sequence["name"],
            "roles": roles,
            "combination_count": size,
        })

    roles_path = outdir / "roles.tsv"
    with roles_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=ROLE_COLUMNS, delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(role_rows)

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

    if not skip_features:
        features.build_features(
            reactants_path,
            outdir / "features",
            command=gen_cs_command,
            workers=workers,
            production_path=production_path,
            arthor_dir=arthor_dir,
            arthor_jobs=arthor_jobs,
        )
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
    parser.add_argument("--skip-features", action="store_true",
                        help="Write mappings without server feature generation")
    args = parser.parse_args()
    try:
        prepare(
            args.ga_pars, args.outdir, args.workers, args.gen_cs_command,
            args.production_path, args.arthor_dir, args.arthor_jobs,
            args.skip_features,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
