#!/usr/bin/env python3
"""Build cached ChemSailor, ECFP4 and SYBYL features for WuXi synthons."""

import argparse
import csv
import hashlib
import json
import multiprocessing
import os
import pickle
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from . import arthor


SYBYL_ORDER = ["0", "H", "R", "A", "D", "N", "P", "X"]
DEFAULT_PRODUCTION = "/opt/pharmenable/Production"
_MOL2SYBYLMAP = None


def attachment_map_smiles(smiles):
    """Normalise supported attachment labels to [*:1], [*:2], ... order."""
    patterns = (
        r"\[(?:\d+)\*\]",
        r"\[R(?:\d+)\]",
        r"\[\*:(?:\d+)\]",
        r"\[(?:Al|Si|Ga|Ge|As|Se|In|Sn|Sb|Te|U|Np|Pu|Am)\]",
    )
    matches = []
    for pattern in patterns:
        found = list(re.finditer(pattern, smiles))
        if found:
            matches = found
            break
    if not matches:
        raise ValueError("No recognised attachment label in synthon: %s" % smiles)
    output = smiles
    for number, match in reversed(list(enumerate(matches, 1))):
        output = output[:match.start()] + "[*:%d]" % number + output[match.end():]
    return output


def feature_smiles(smiles):
    """Map attachment atoms when present, otherwise retain an ordinary SMILES."""
    try:
        return attachment_map_smiles(smiles)
    except ValueError:
        return smiles


def read_unique_synthons(reactants_path):
    by_index = {}
    with reactants_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"synthon", "feature_index"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("%s must contain synthon and feature_index" % reactants_path)
        for line_number, row in enumerate(reader, 2):
            try:
                index = int(row["feature_index"])
            except ValueError:
                raise ValueError("%s:%d invalid feature_index" % (reactants_path, line_number))
            previous = by_index.setdefault(index, row["synthon"])
            if previous != row["synthon"]:
                raise ValueError("feature_index %d maps to multiple synthons" % index)
    expected = list(range(len(by_index)))
    if sorted(by_index) != expected:
        raise ValueError("feature_index values must be contiguous from zero")
    return [by_index[index] for index in expected]


def write_feature_input(path, synthons):
    with path.open("w", encoding="utf-8", newline="") as handle:
        for index, synthon in enumerate(synthons):
            handle.write("%s\t%s\t%d\n" %
                         (feature_smiles(synthon), synthon, index))


def run_chemsailor(input_path, command):
    if isinstance(command, (tuple, list)):
        args = list(command)
    else:
        args = [command]
    args.extend(["-m", str(input_path.resolve()), "-r"])
    print("Running: %s" % " ".join(args))
    subprocess.run(args, cwd=str(input_path.parent), check=True)
    cfs_path = input_path.with_suffix(".cfs")
    if not cfs_exists(cfs_path):
        raise RuntimeError("genCSfeats.py did not create %s" % cfs_path)
    return cfs_path


def cfs_files(path):
    """Return the pickle streams in a file- or directory-form CFS database."""
    path = Path(path)
    if path.is_file():
        return [path]
    if path.is_dir():
        shards = sorted(
            candidate for candidate in path.iterdir()
            if candidate.is_file() and candidate.suffix == ".cfs"
        )
        if shards:
            return shards
        raise RuntimeError("CFS directory contains no .cfs files: %s" % path)
    raise RuntimeError("CFS database not found: %s" % path)


def cfs_exists(path):
    """Return whether path is a CFS file or a directory containing CFS shards."""
    try:
        cfs_files(path)
    except RuntimeError:
        return False
    return True


def read_cfs(path):
    records = []
    for cfs_file in cfs_files(path):
        with cfs_file.open("rb") as handle:
            while True:
                try:
                    records.append(pickle.load(handle))
                except EOFError:
                    break
    return records


def order_cfs_records(records, synthons):
    """Validate ChemSailor records and return them in feature-index order."""
    if len(records) != len(synthons):
        raise RuntimeError("ChemSailor rows (%d) do not match synthons (%d)" %
                           (len(records), len(synthons)))

    feature_indices = {}
    for index, synthon in enumerate(synthons):
        for identifier in {synthon, feature_smiles(synthon)}:
            feature_indices.setdefault(identifier, []).append(index)
    aligned = [None] * len(synthons)
    assigned = set()
    for output_position, record in enumerate(records):
        if len(record) != 3 or np.asarray(record[2]).size != 128:
            raise RuntimeError(
                "Invalid ChemSailor record at output position %d" % output_position
            )
        identifiers = (str(record[0]), str(record[1]))
        matching_indices = []
        for identifier in identifiers:
            for index in feature_indices.get(identifier, ()):
                if index not in assigned and index not in matching_indices:
                    matching_indices.append(index)
        if not matching_indices:
            raise RuntimeError(
                "ChemSailor returned unknown SMILES at output position %d: "
                "%s / %s" % (output_position, identifiers[0], identifiers[1])
            )
        feature_index = matching_indices[0]
        if aligned[feature_index] is not None:
            raise RuntimeError(
                "ChemSailor returned duplicate SMILES for feature_index %d" %
                feature_index
            )
        aligned[feature_index] = record
        assigned.add(feature_index)

    missing = [index for index, record in enumerate(aligned) if record is None]
    if missing:
        raise RuntimeError(
            "ChemSailor did not return feature_index %d" % missing[0]
        )

    return aligned


def _initialise_worker(production_path):
    global _MOL2SYBYLMAP
    if production_path not in sys.path:
        sys.path.insert(0, production_path)
    from chemo_utils import mol2sybylmap
    _MOL2SYBYLMAP = mol2sybylmap


def _sybyl_features(smiles):
    from rdkit import Chem

    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError("Invalid synthon SMILES: %s" % smiles)
    features = list(_MOL2SYBYLMAP(molecule, return_feats=True).values())
    codes = [SYBYL_ORDER.index(value) for value in features if value in SYBYL_ORDER]
    return np.asarray((codes + [0] * 25)[:25], dtype=np.int8)


def generate_sybyl_features(synthons, workers, production_path):
    if workers == 1:
        _initialise_worker(production_path)
        values = list(map(_sybyl_features, synthons))
    else:
        with multiprocessing.Pool(
            processes=workers,
            initializer=_initialise_worker,
            initargs=(production_path,),
        ) as pool:
            values = list(pool.imap(_sybyl_features, synthons, chunksize=500))
    return np.vstack(values)


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_arthor_input(path, synthons):
    with path.open("w", encoding="utf-8", newline="") as handle:
        for index, synthon in enumerate(synthons):
            handle.write("%s\t%d\n" % (feature_smiles(synthon), index))


def build_features(reactants_path, outdir, command="genCSfeats.py", workers=None,
                   production_path=DEFAULT_PRODUCTION,
                   arthor_dir=arthor.DEFAULT_ARTHOR_DIR, arthor_jobs=8,
                   skip_remote=False, force=False):
    reactants_path = Path(reactants_path).resolve()
    outdir = Path(outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    synthons = read_unique_synthons(reactants_path)
    if not synthons:
        raise ValueError("No synthons found in %s" % reactants_path)

    input_path = outdir / "reactants.atm_map.smi"
    if force or not input_path.is_file():
        write_feature_input(input_path, synthons)
        print("Wrote ChemSailor input: %s" % input_path)
    else:
        print("Reusing ChemSailor input: %s" % input_path)
    cfs_path = input_path.with_suffix(".cfs")
    if cfs_exists(cfs_path) and not (force and not skip_remote):
        try:
            order_cfs_records(read_cfs(cfs_path), synthons)
        except RuntimeError as exc:
            raise RuntimeError(
                "Existing ChemSailor features do not match the current "
                "reactants; remove %s to regenerate them: %s" %
                (cfs_path, exc)
            ) from exc
        print("Reusing existing ChemSailor features: %s" % cfs_path)
    else:
        if skip_remote:
            print(
                "Skipping remote ChemSailor; CFS is still missing: %s" %
                cfs_path
            )
        else:
            if cfs_path.is_dir():
                shutil.rmtree(str(cfs_path))
            elif cfs_path.is_file():
                cfs_path.unlink()
            cfs_path = run_chemsailor(input_path, command)
            order_cfs_records(read_cfs(cfs_path), synthons)

    sybyl_path = cfs_path.with_suffix(".sybyl.npy")
    arthor_smiles_path = outdir / "reactants.arthor.smi"
    atfp_path = outdir / "reactants.atfp"
    mapping_path = outdir / "reactants.features.tsv"
    metadata_path = outdir / "reactants.features.json"
    if not force and all(path.is_file() for path in (
        sybyl_path, arthor_smiles_path, atfp_path, mapping_path, metadata_path,
    )):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("reactants_sha256") == file_sha256(reactants_path):
            print("All local fragment features already exist: %s" % outdir)
            return cfs_path if cfs_exists(cfs_path) else None

    if force or not (arthor_smiles_path.is_file() and atfp_path.is_file()):
        write_arthor_input(arthor_smiles_path, synthons)
        arthor.build_database(
            arthor_smiles_path,
            atfp_path,
            jobs=arthor_jobs,
            arthor_dir=arthor_dir,
        )
    else:
        print("Reusing existing Arthor features: %s" % atfp_path)

    if force or not sybyl_path.is_file():
        worker_count = workers or max(1, (os.cpu_count() or 1) - 1)
        sybyl = generate_sybyl_features(
            synthons, worker_count, production_path
        )
        np.save(str(sybyl_path), sybyl)
    else:
        sybyl = np.load(str(sybyl_path))
        if sybyl.shape != (len(synthons), 25):
            raise RuntimeError(
                "Existing SYBYL features do not match current reactants: %s" %
                sybyl_path
            )
        print("Reusing existing SYBYL features: %s" % sybyl_path)
    stale_rdkit_fps = cfs_path.with_suffix(".fps")
    if stale_rdkit_fps.is_file():
        stale_rdkit_fps.unlink()

    with mapping_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(("feature_index", "synthon"))
        for index, synthon in enumerate(synthons):
            writer.writerow((index, synthon))

    metadata = {
        "version": 2,
        "rows": len(synthons),
        "embedding_dimensions": 128,
        "sybyl_dimensions": int(sybyl.shape[1]),
        "reactants_path": str(reactants_path),
        "reactants_sha256": file_sha256(reactants_path),
        "input": input_path.name,
        "cfs": cfs_path.name,
        "sybyl": sybyl_path.name,
        "arthor_smiles": arthor_smiles_path.name,
        "atfp": atfp_path.name,
        "arthor_version": arthor.version(arthor_dir),
        "arthor_bits": 1024,
        "arthor_jobs": arthor_jobs,
        "arthor_smiles_sha256": file_sha256(arthor_smiles_path),
        "atfp_sha256": file_sha256(atfp_path),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print("features=%d" % len(synthons))
    if cfs_exists(cfs_path):
        print(cfs_path)
        return cfs_path
    print("Local fragment features complete; CFS is still missing: %s" % cfs_path)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reactants", type=Path)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--gen-cs-command", default="genCSfeats.py")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--production-path", default=DEFAULT_PRODUCTION)
    parser.add_argument("--arthor-dir", type=Path, default=arthor.DEFAULT_ARTHOR_DIR)
    parser.add_argument("--arthor-jobs", type=int, default=8)
    parser.add_argument("--skip-remote", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    build_features(
        args.reactants,
        args.outdir,
        args.gen_cs_command,
        args.workers,
        args.production_path,
        args.arthor_dir,
        args.arthor_jobs,
        args.skip_remote,
        args.force,
    )


if __name__ == "__main__":
    main()
