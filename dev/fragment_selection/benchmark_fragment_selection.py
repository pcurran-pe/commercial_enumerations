#!/usr/bin/env python3
"""Benchmark fragment-guided selection against full-product ECFP4 similarity."""

import argparse
import csv
import itertools
import math
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import select_enumerations as selection


DEFAULT_OUTPUT = Path(__file__).resolve().parent / "outputs/single_reference"


def tied_ranks(values):
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2
        start = end
    return ranks


def correlations(fragment_scores, full_scores):
    pearson = np.corrcoef(fragment_scores, full_scores)[0, 1]
    spearman = np.corrcoef(
        tied_ranks(fragment_scores), tied_ranks(full_scores)
    )[0, 1]
    return pearson, spearman


def deterministic_subset(rows, count, seed):
    """Choose a reproducible subset, returned in source-file order."""
    if count >= len(rows):
        return list(rows)
    generator = np.random.default_rng(seed)
    chosen = sorted(generator.choice(len(rows), size=count, replace=False).tolist())
    return [rows[index] for index in chosen]


def score_by_index(rows):
    return {row["index"]: row for row in rows}


def role_fragment_scores(
    sequence,
    role,
    hypothesis,
    rows_by_use,
    fp_cache,
    search_cache,
):
    scores = {}
    for fragment_name in ("core", "a", "b"):
        if fragment_name not in hypothesis["fingerprints"]:
            continue
        rows = selection.search_role(
            sequence,
            role,
            hypothesis["fingerprints"][fragment_name],
            rows_by_use,
            0.0,
            fp_cache,
            search_cache,
            hypothesis["name"] + fragment_name,
        )
        scores[fragment_name] = score_by_index(rows)
    return scores


def best_fragment_score(core, first, second, scores, core_role, first_role, second_role):
    core_score = scores[core_role]["core"][core["index"]]["score"]
    orientation_ab = sum((
        core_score,
        scores[first_role]["a"][first["index"]]["score"],
        scores[second_role]["b"][second["index"]]["score"],
    ))
    orientation_ba = sum((
        core_score,
        scores[first_role]["b"][first["index"]]["score"],
        scores[second_role]["a"][second["index"]]["score"],
    ))
    if orientation_ab >= orientation_ba:
        return orientation_ab, "a-b"
    return orientation_ba, "b-a"


def threshold_statistics(full_scores, fragment_scores, threshold):
    selected = fragment_scores >= threshold
    order = np.argsort(-full_scores, kind="stable")
    definitions = [
        ("top_100", min(100, len(order))),
        ("top_1000", min(1000, len(order))),
        ("top_1_percent", max(1, math.ceil(len(order) * 0.01))),
        ("top_5_percent", max(1, math.ceil(len(order) * 0.05))),
        ("top_10_percent", max(1, math.ceil(len(order) * 0.10))),
    ]
    rows = []
    selected_fraction = selected.mean() if len(selected) else 0.0
    for name, count in definitions:
        top_indices = order[:count]
        retained = int(selected[top_indices].sum())
        recall = retained / count
        rows.append(
            {
                "group": name,
                "top_molecules": count,
                "selected_top_molecules": retained,
                "top_recall_percent": 100 * recall,
                "all_molecules_selected_percent": 100 * selected_fraction,
                "enrichment": recall / selected_fraction if selected_fraction else 0.0,
            }
        )
    return rows


def write_plot(path, fragment_scores, full_scores, pearson, spearman, threshold):
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(8, 7))
    density = axis.hexbin(
        fragment_scores,
        full_scores,
        gridsize=55,
        mincnt=1,
        bins="log",
        cmap="viridis",
    )
    axis.axvline(threshold, color="#d62728", linestyle="--", linewidth=1.5)
    axis.set_xlabel("Fragment similarity sum (best valid assignment)")
    axis.set_ylabel("Full-product ECFP4 similarity")
    axis.set_title("WXE0038 RS58 fragment versus full similarity")
    axis.text(
        0.02,
        0.98,
        f"Pearson r = {pearson:.3f}\nSpearman ρ = {spearman:.3f}\nN = {len(full_scores):,}",
        transform=axis.transAxes,
        va="top",
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
    )
    figure.colorbar(density, ax=axis, label="log10 count")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def benchmark(args):
    args.outdir.mkdir(parents=True, exist_ok=True)
    reference_id, _, reference = selection.read_reference(args.references, args.reference)
    hypotheses = selection.make_hypotheses(reference, args.reactants)
    hypothesis = next(
        item for item in hypotheses if item["name"] == args.hypothesis
    )
    if hypothesis["mode"] != "core":
        raise ValueError("WXE0038 RS58 benchmark requires a core hypothesis")

    sequences = selection.parse_configs(args.wuxi)
    sequence = next(
        item
        for item in sequences
        if item["enumeration"] == args.enumeration
        and item["number"] == args.reaction_sequence
    )
    core_role = sequence["core_roles"][0]
    peripheral_roles = [role for role in sequence["roles"] if role != core_role]
    if len(peripheral_roles) != 2:
        raise ValueError("Expected one core and two peripheral roles")
    first_role, second_role = peripheral_roles

    rows_by_use, _ = selection.load_reactant_index(args.reactants, args.wuxi)
    fp_cache = {}
    search_cache = {}
    scores = {
        role: role_fragment_scores(
            sequence,
            role,
            hypothesis,
            rows_by_use,
            fp_cache,
            search_cache,
        )
        for role in sequence["roles"]
    }

    cores = list(scores[core_role]["core"].values())
    first_pool = list(scores[first_role]["a"].values())
    second_pool = list(scores[second_role]["a"].values())
    per_library = min(
        len(first_pool),
        len(second_pool),
        max(1, round(math.sqrt(args.target_molecules / len(cores)))),
    )
    first_pool = deterministic_subset(first_pool, per_library, args.seed)
    second_pool = deterministic_subset(second_pool, per_library, args.seed + 1)
    expected = len(cores) * len(first_pool) * len(second_pool)

    reference_fp = selection.fingerprint(reference)
    results_path = args.outdir / "benchmark.tsv"
    full_scores = []
    fragment_scores = []
    failures = 0
    RDLogger.DisableLog("rdApp.warning")
    try:
        with results_path.open("w", encoding="utf-8", newline="") as handle:
            columns = (
                "core_index", "first_index", "second_index",
                "core_reactant_id", "first_reactant_id", "second_reactant_id",
                "fragment_similarity", "full_similarity", "orientation", "product_smiles",
            )
            writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            for core, first, second in itertools.product(cores, first_pool, second_pool):
                fragment_score, orientation = best_fragment_score(
                    core,
                    first,
                    second,
                    scores,
                    core_role,
                    first_role,
                    second_role,
                )
                selected = {core_role: core, first_role: first, second_role: second}
                product = selection.run_sequence(sequence, selected)
                if product is None:
                    failures += 1
                    continue
                full_score = selection.DataStructs.TanimotoSimilarity(
                    reference_fp, selection.fingerprint(product)
                )
                fragment_scores.append(fragment_score)
                full_scores.append(full_score)
                writer.writerow(
                    {
                        "core_index": core["index"],
                        "first_index": first["index"],
                        "second_index": second["index"],
                        "core_reactant_id": core["reactant_id"],
                        "first_reactant_id": first["reactant_id"],
                        "second_reactant_id": second["reactant_id"],
                        "fragment_similarity": f"{fragment_score:.6f}",
                        "full_similarity": f"{full_score:.6f}",
                        "orientation": orientation,
                        "product_smiles": Chem.MolToSmiles(product, canonical=True),
                    }
                )
    finally:
        RDLogger.EnableLog("rdApp.warning")

    fragment_scores = np.asarray(fragment_scores)
    full_scores = np.asarray(full_scores)
    pearson, spearman = correlations(fragment_scores, full_scores)
    stats_rows = threshold_statistics(
        full_scores, fragment_scores, args.fragment_threshold
    )
    stats_path = args.outdir / "threshold_stats.tsv"
    with stats_path.open("w", encoding="utf-8", newline="") as handle:
        columns = (
            "group", "top_molecules", "selected_top_molecules",
            "top_recall_percent", "all_molecules_selected_percent", "enrichment",
        )
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in stats_rows:
            writer.writerow(
                {
                    **row,
                    "top_recall_percent": f"{row['top_recall_percent']:.2f}",
                    "all_molecules_selected_percent": f"{row['all_molecules_selected_percent']:.2f}",
                    "enrichment": f"{row['enrichment']:.3f}",
                }
            )

    summary_path = args.outdir / "summary.tsv"
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(("metric", "value"))
        writer.writerows(
            (
                ("reference", reference_id),
                ("hypothesis", hypothesis["name"]),
                ("enumeration", sequence["enumeration"]),
                ("reaction_sequence", sequence["number"]),
                ("cores", len(cores)),
                ("substituents_per_library", per_library),
                ("expected_combinations", expected),
                ("valid_products", len(full_scores)),
                ("reaction_failures", failures),
                ("pearson_r", f"{pearson:.6f}"),
                ("spearman_rho", f"{spearman:.6f}"),
                ("fragment_threshold", f"{args.fragment_threshold:.3f}"),
            )
        )
    plot_path = args.outdir / "fragment_vs_full_similarity.png"
    write_plot(
        plot_path,
        fragment_scores,
        full_scores,
        pearson,
        spearman,
        args.fragment_threshold,
    )
    print(f"expected_combinations={expected}")
    print(f"valid_products={len(full_scores)}")
    print(f"reaction_failures={failures}")
    print(f"pearson_r={pearson:.3f}")
    print(f"spearman_rho={spearman:.3f}")
    print(results_path)
    print(summary_path)
    print(stats_path)
    print(plot_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", type=Path, default=selection.DEFAULT_REFERENCES)
    parser.add_argument("--reference", type=int, default=1)
    parser.add_argument("--hypothesis", default="core1")
    parser.add_argument("--wuxi", type=Path, default=selection.DEFAULT_WUXI)
    parser.add_argument("--reactants", type=Path, default=selection.DEFAULT_REACTANTS)
    parser.add_argument("--enumeration", default="WXE0038")
    parser.add_argument("--reaction-sequence", type=int, default=58)
    parser.add_argument("--target-molecules", type=int, default=50000)
    parser.add_argument("--fragment-threshold", type=float, default=0.90)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTPUT)
    benchmark(parser.parse_args())


if __name__ == "__main__":
    main()
