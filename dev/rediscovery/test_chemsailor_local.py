#!/usr/bin/env python3
"""Run a small local ChemSailor job and validate its CFS row alignment."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from fragment import features  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input",
        type=Path,
        help="Generated reactants.atm_map.smi containing SMILES, synthon and index",
    )
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=10)
    parser.add_argument("--command", default="genCSfeats.py")
    args = parser.parse_args()

    if args.rows < 1:
        parser.error("--rows must be at least 1")
    input_path = args.input.resolve()
    if not input_path.is_file():
        parser.error("input file not found: %s" % input_path)
    command = shutil.which(args.command)
    if command is None:
        parser.error("command not found: %s" % args.command)

    lines = []
    with input_path.open(encoding="utf-8") as handle:
        for raw_line in handle:
            if raw_line.strip():
                lines.append(raw_line.rstrip("\n"))
            if len(lines) == args.rows:
                break
    if not lines:
        parser.error("input file is empty: %s" % input_path)

    expected_synthons = []
    expected_indices = []
    for line_number, line in enumerate(lines, 1):
        fields = line.split("\t")
        if len(fields) != 3:
            parser.error("input row %d does not have three tab-separated fields" %
                         line_number)
        expected_synthons.append(fields[1])
        try:
            expected_indices.append(int(fields[2]))
        except ValueError:
            parser.error("input row %d has an invalid feature index" % line_number)
    if expected_indices != list(range(len(lines))):
        parser.error("the selected head must have contiguous indices starting at zero")

    outdir = args.outdir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    test_input = outdir / "chemsailor_local_test.smi"
    test_input.write_text("\n".join(lines) + "\n", encoding="utf-8")
    cfs_path = test_input.with_suffix(".cfs")
    if cfs_path.exists():
        cfs_path.unlink()

    invocation = [command, "-m", str(test_input)]
    print("Running locally (no -r): %s" % " ".join(invocation))
    subprocess.run(invocation, cwd=str(outdir), check=True)
    if not features.cfs_exists(cfs_path):
        raise RuntimeError("ChemSailor did not create %s" % cfs_path)

    records = features.read_cfs(cfs_path)
    cfs_bytes = cfs_path.read_bytes()
    feature_indices = {}
    for index, synthon in enumerate(expected_synthons):
        for identifier in {synthon, features.feature_smiles(synthon)}:
            feature_indices.setdefault(identifier, index)
    raw_indices = [
        feature_indices.get(str(record[0]), feature_indices.get(str(record[1])))
        for record in records
    ]
    print("Raw ChemSailor feature-index order: %s" % raw_indices)
    aligned_records = features.order_cfs_records(records, expected_synthons)
    aligned_indices = [
        feature_indices.get(str(record[0]), feature_indices.get(str(record[1])))
        for record in aligned_records
    ]
    if aligned_indices != list(range(len(lines))):
        raise RuntimeError("aligned CFS indices are not contiguous")
    if cfs_path.read_bytes() != cfs_bytes:
        raise RuntimeError("CFS file was unexpectedly modified during validation")

    print("PASS: validated %d local ChemSailor rows without rewriting CFS" %
          len(lines))
    print(cfs_path)


if __name__ == "__main__":
    main()
