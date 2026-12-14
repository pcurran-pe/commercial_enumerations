#!/usr/bin/env python3
"""Print the combinatorial enumeration size of each GA pars reaction sequence."""

import argparse
import csv
import math
from pathlib import Path


def reactant_count(path):
    if not path.is_file():
        raise ValueError(f"Reactant file was not found: {path}")
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader, None)
        if not header:
            raise ValueError(f"Reactant file has no header: {path}")
        count = sum(1 for row in reader if any(value.strip() for value in row))
    if count == 0:
        raise ValueError(f"Reactant file is empty: {path}")
    return count


def parse_gapars(path):
    reactant_files = {}
    sequences = []
    current = None

    with path.open(encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("# Reaction Sequence"):
                number = line.rsplit(" ", 1)[-1]
                current = {"name": f"RS#{number}", "roles": []}
                sequences.append(current)
                continue
            if line.startswith("#"):
                continue

            fields = line.split("\t")
            label = fields[0].rstrip(":")
            if label.startswith("r") and label[1:].isdigit():
                if len(fields) != 2:
                    raise ValueError(f"{path}:{line_number}: invalid reactant line")
                reactant_files[label] = (path.parent / fields[1]).resolve()
            elif label.startswith("R") and label[1:].isdigit():
                if current is None or len(fields) != 4:
                    raise ValueError(f"{path}:{line_number}: invalid reaction line")
                roles_text = fields[3].split(":", 1)[0]
                for role in roles_text.split("+"):
                    if role.startswith("r") and role not in current["roles"]:
                        current["roles"].append(role)

    if not reactant_files:
        raise ValueError(f"No reactant files found in {path}")
    if not sequences:
        raise ValueError(f"No reaction sequences found in {path}")
    return reactant_files, sequences


def sequence_sizes(path):
    reactant_files, sequences = parse_gapars(path)
    counts = {role: reactant_count(file_path) for role, file_path in reactant_files.items()}
    results = []
    for sequence in sequences:
        missing = [role for role in sequence["roles"] if role not in counts]
        if missing:
            raise ValueError(
                f"{sequence['name']} references undefined reactants: {', '.join(missing)}"
            )
        results.append(
            (sequence["name"], math.prod(counts[role] for role in sequence["roles"]))
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gapars", type=Path, help="GA pars .new file")
    args = parser.parse_args()
    path = args.gapars.resolve()
    if not path.is_file():
        parser.error(f"GA pars file was not found: {path}")

    try:
        results = sequence_sizes(path)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    print("reaction_sequence\tenumeration_size")
    for name, size in results:
        print(f"{name}\t{size}")


if __name__ == "__main__":
    main()
