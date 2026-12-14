#!/usr/bin/env python3
"""Small command-line interface to NextMove Arthor similarity databases."""

import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


DEFAULT_ARTHOR_DIR = Path("/opt/nextmove/arthor")


def executable(arthor_dir, name):
    path = Path(arthor_dir) / "bin" / name
    if not path.is_file():
        raise RuntimeError("Arthor executable not found: %s" % path)
    return path


def version(arthor_dir):
    command = [str(executable(arthor_dir, "smi2atfp")), "-h"]
    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        universal_newlines=True,
    )
    first_line = result.stdout.splitlines()[0] if result.stdout else "unknown"
    return first_line.strip()


def build_database(smiles_path, atfp_path, jobs=8,
                   arthor_dir=DEFAULT_ARTHOR_DIR):
    """Build a 1024-bit binary ECFP4 Arthor database."""
    if jobs < 1:
        raise ValueError("Arthor jobs must be at least 1")
    smiles_path = Path(smiles_path).resolve()
    atfp_path = Path(atfp_path).resolve()
    command = [
        str(executable(arthor_dir, "smi2atfp")),
        "-1024",
        "-j", str(jobs),
        "-p",
        str(smiles_path),
        str(atfp_path),
    ]
    print("Running: %s" % " ".join(command))
    subprocess.run(command, check=True)
    if not atfp_path.is_file():
        raise RuntimeError("smi2atfp did not create %s" % atfp_path)
    return atfp_path


def query_smiles(smiles):
    """Escape mapped wildcard atoms using the syntax accepted by atfpsim."""
    return re.sub(
        r"\[\*:(\d+)\]",
        lambda match: r"[\*:%s]" % match.group(1),
        smiles,
    )


def search_all(query, atfp_path, smiles_path, record_count, jobs=8,
               arthor_dir=DEFAULT_ARTHOR_DIR):
    """Return every Arthor ECFP4 similarity indexed by feature_index."""
    if jobs < 1:
        raise ValueError("Arthor jobs must be at least 1")
    if record_count < 1:
        raise ValueError("Arthor database must contain at least one record")
    command = [
        str(executable(arthor_dir, "atfpsim")),
        "-a",
        "-j", str(jobs),
        query_smiles(query),
        str(Path(atfp_path).resolve()),
        "-s", str(Path(smiles_path).resolve()),
    ]
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        universal_newlines=True,
    )
    scores = np.zeros(record_count, dtype=np.float32)
    seen = np.zeros(record_count, dtype=bool)
    parsed = 0
    assert process.stdout is not None
    for line_number, line in enumerate(process.stdout, 1):
        line = line.rstrip("\n")
        if not line:
            continue
        fields = line.split("\t")
        if len(fields) < 4:
            process.kill()
            process.wait()
            raise RuntimeError("Unexpected atfpsim output at line %d: %s" %
                               (line_number, line))
        try:
            similarity = float(fields[1])
            feature_index = int(fields[3])
        except ValueError:
            process.kill()
            process.wait()
            raise RuntimeError("Invalid atfpsim result at line %d: %s" %
                               (line_number, line))
        if feature_index < 0 or feature_index >= record_count:
            process.kill()
            process.wait()
            raise RuntimeError("Arthor returned feature_index outside the database")
        if seen[feature_index]:
            process.kill()
            process.wait()
            raise RuntimeError("Arthor returned duplicate feature_index %d" % feature_index)
        scores[feature_index] = similarity
        seen[feature_index] = True
        parsed += 1

    return_code = process.wait()
    if return_code:
        raise RuntimeError("atfpsim failed with exit code %d" % return_code)
    if parsed != record_count or not np.all(seen):
        raise RuntimeError(
            "Incomplete Arthor result: expected %d records, received %d" %
            (record_count, parsed)
        )
    return scores


def nearest_similarity(query, atfp_path, arthor_dir=DEFAULT_ARTHOR_DIR):
    """Return the best similarity from an Arthor database."""
    command = [
        str(executable(arthor_dir, "atfpsim")),
        "-n", "1",
        query_smiles(query),
        str(Path(atfp_path).resolve()),
    ]
    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
    )
    if result.returncode:
        raise RuntimeError(
            "atfpsim failed for %s: %s" % (query, result.stderr.strip())
        )
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        fields = line.split("\t")
        if len(fields) < 2:
            raise RuntimeError("Unexpected atfpsim output: %s" % line)
        try:
            return float(fields[1])
        except ValueError:
            raise RuntimeError("Invalid atfpsim similarity: %s" % line)
    return 0.0


def nearest_similarities(queries, atfp_path, workers=8,
                         arthor_dir=DEFAULT_ARTHOR_DIR):
    """Query independent proxy molecules concurrently, preserving order."""
    if workers < 1:
        raise ValueError("Arthor workers must be at least 1")

    def search(query):
        return nearest_similarity(query, atfp_path, arthor_dir)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return np.asarray(list(pool.map(search, queries)), dtype=np.float32)
