#!/usr/bin/env python3
"""Search WuXi reactants for any supplied SMILES or SMARTS substructure.

Examples:
    python dev/reactant_search/search_wuxi_reactants.py 'C(=O)N'
    python dev/reactant_search/search_wuxi_reactants.py '[NH2]' 'C#N' --core false
    python dev/reactant_search/search_wuxi_reactants.py 'N1CCNCC1' --output matches.smi
    python dev/reactant_search/search_wuxi_reactants.py 'N1CCNCC1' --core true --num-rings 1
"""

import argparse
import csv
import json
import multiprocessing
import os
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REACTANTS = ROOT / "data/enumerations/wuxi/reactants.tsv"
OUTPUT_COLUMNS = ("smiles", "reactant_id", "reactant_file", "enumeration", "core")
QUERIES = ()
NUM_RINGS = None


def compile_query(text):
    query = Chem.MolFromSmarts(text)
    if query is None:
        query = Chem.MolFromSmiles(text)
    if query is None:
        raise ValueError(f"Invalid SMILES/SMARTS: {text}")
    return query


def init_worker(query_texts, num_rings):
    global QUERIES, NUM_RINGS
    RDLogger.DisableLog("rdApp.error")
    RDLogger.DisableLog("rdApp.warning")
    QUERIES = tuple(compile_query(text) for text in query_texts)
    NUM_RINGS = num_rings


def search_chunk(rows):
    enumeration_ids = set()
    matches = []
    for row_number, row in rows:
        molecule = Chem.MolFromSmiles(row["smiles"])
        if molecule is None:
            continue
        if (
            NUM_RINGS is not None
            and rdMolDescriptors.CalcNumRings(molecule) != NUM_RINGS
        ):
            continue
        if any(molecule.HasSubstructMatch(query) for query in QUERIES):
            enumeration_ids.update(json.loads(row["enumeration"]))
            matches.append((row_number, row))
    return enumeration_ids, matches


def read_rows(path, core_filter):
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = set(OUTPUT_COLUMNS)
        if not required.issubset(reader.fieldnames or ()):
            missing = sorted(required.difference(reader.fieldnames or ()))
            raise ValueError(f"Missing columns in {path}: {', '.join(missing)}")

        for row_number, row in enumerate(reader):
            if core_filter != "any" and row["core"].lower() != core_filter:
                continue
            yield row_number, {column: row[column] for column in OUTPUT_COLUMNS}


def chunked(rows, size):
    chunk = []
    for row in rows:
        chunk.append(row)
        if len(chunk) == size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def enumeration_sort_key(identifier):
    if identifier.startswith("WXE") and identifier[3:].isdigit():
        return 0, int(identifier[3:])
    return 1, identifier


def search(
    path,
    query_texts,
    core_filter="any",
    processes=None,
    chunk_size=1000,
    num_rings=None,
):
    for text in query_texts:
        compile_query(text)

    rows = chunked(read_rows(path, core_filter), chunk_size)
    enumeration_ids = set()
    matching_rows = []
    process_count = processes or os.cpu_count() or 1
    if process_count == 1:
        init_worker(query_texts, num_rings)
        for chunk in rows:
            chunk_ids, chunk_matches = search_chunk(chunk)
            enumeration_ids.update(chunk_ids)
            matching_rows.extend(chunk_matches)
    else:
        with multiprocessing.Pool(
            processes=process_count,
            initializer=init_worker,
            initargs=(query_texts, num_rings),
        ) as pool:
            for chunk_ids, chunk_matches in pool.imap_unordered(
                search_chunk, rows, chunksize=1
            ):
                enumeration_ids.update(chunk_ids)
                matching_rows.extend(chunk_matches)
    matching_rows.sort(key=lambda item: item[0])
    return (
        sorted(enumeration_ids, key=enumeration_sort_key),
        [row for _, row in matching_rows],
    )


def write_matches(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=OUTPUT_COLUMNS,
            delimiter="\t",
            lineterminator="\n",
            quoting=csv.QUOTE_NONE,
            quotechar=None,
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "queries",
        nargs="+",
        help="One or more SMILES/SMARTS queries; a reactant matching any query is returned",
    )
    parser.add_argument(
        "--reactants",
        type=Path,
        default=DEFAULT_REACTANTS,
        help=f"Reactant index (default: {DEFAULT_REACTANTS})",
    )
    parser.add_argument(
        "--core",
        choices=("any", "true", "false"),
        default="any",
        help="Prefilter the core column (default: any)",
    )
    parser.add_argument(
        "--processes",
        type=int,
        default=None,
        help="Worker count (default: all available CPUs)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Write matching reactant rows to a headered .smi file",
    )
    parser.add_argument(
        "--num-rings",
        type=int,
        help="Require exactly this many RDKit rings",
    )
    parser.add_argument("--chunk-size", type=int, default=1000)
    args = parser.parse_args()

    if args.processes is not None and args.processes < 1:
        parser.error("--processes must be positive")
    if args.chunk_size < 1:
        parser.error("--chunk-size must be positive")
    if args.num_rings is not None and args.num_rings < 0:
        parser.error("--num-rings cannot be negative")
    if not args.reactants.is_file():
        parser.error(f"Reactant index was not found: {args.reactants}")

    try:
        enumeration_ids, matching_rows = search(
            args.reactants,
            args.queries,
            args.core,
            args.processes,
            args.chunk_size,
            args.num_rings,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))

    if args.output:
        write_matches(args.output, matching_rows)

    for enumeration_id in enumeration_ids:
        print(enumeration_id)


if __name__ == "__main__":
    main()
