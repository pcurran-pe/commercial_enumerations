#!/usr/bin/env python3
"""Build controlled references and repeat the fragment-similarity benchmark."""

import argparse
import csv
import itertools
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import Draw


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import benchmark_fragment_selection as benchmark
import select_enumerations as selection


DEFAULT_BENCHMARK = Path(__file__).resolve().parent / "outputs/single_reference/benchmark.tsv"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "outputs/reference_set"


def read_tsv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def closest_product(sequence, fixed, variable_pools, reference_fp, target, known_products):
    best = None
    for variables in itertools.product(*variable_pools):
        selected = {**fixed, **dict(variables)}
        product = selection.run_sequence(sequence, selected)
        if product is None:
            continue
        smiles = Chem.MolToSmiles(product, canonical=True)
        if smiles in known_products:
            continue
        similarity = DataStructs.TanimotoSimilarity(
            reference_fp, selection.fingerprint(product)
        )
        candidate = (
            abs(similarity - target),
            -similarity,
            tuple(row["index"] for _, row in variables),
            similarity,
            smiles,
            selected,
            product,
        )
        if best is None or candidate[:3] < best[:3]:
            best = candidate
    if best is None:
        raise ValueError(f"No novel product found near target {target}")
    return {
        "similarity": best[3],
        "smiles": best[4],
        "selected": best[5],
        "molecule": best[6],
    }


def role_entries(sequence, hypothesis, rows_by_use):
    fp_cache = {}
    search_cache = {}
    return {
        role: benchmark.role_fragment_scores(
            sequence,
            role,
            hypothesis,
            rows_by_use,
            fp_cache,
            search_cache,
        )
        for role in sequence["roles"]
    }


def entry_maps(scores, core_role, first_role, second_role):
    return {
        core_role: scores[core_role]["core"],
        first_role: scores[first_role]["a"],
        second_role: scores[second_role]["a"],
    }


def synthon_fingerprint(entry):
    molecule = Chem.MolFromSmiles(entry["synthon"])
    if molecule is None:
        raise ValueError(f"Invalid synthon for {entry['reactant_id']}")
    return selection.fingerprint(molecule)


def fragment_scores_for_reference(rows, reference, maps, roles):
    core_role, first_role, second_role = roles
    queries = {
        role: synthon_fingerprint(reference["selected"][role]) for role in roles
    }
    comparison = {}
    for source_role in roles:
        comparison[source_role] = {}
        for query_role in roles:
            comparison[source_role][query_role] = {
                index: DataStructs.TanimotoSimilarity(
                    synthon_fingerprint(entry), queries[query_role]
                )
                for index, entry in maps[source_role].items()
            }

    result = np.empty(len(rows), dtype=float)
    for number, row in enumerate(rows):
        core_index = int(row["core_index"])
        first_index = int(row["first_index"])
        second_index = int(row["second_index"])
        core_score = comparison[core_role][core_role][core_index]
        normal = sum((
            core_score,
            comparison[first_role][first_role][first_index],
            comparison[second_role][second_role][second_index],
        ))
        reversed_score = sum((
            core_score,
            comparison[first_role][second_role][first_index],
            comparison[second_role][first_role][second_index],
        ))
        result[number] = max(normal, reversed_score)
    return result


def write_reference_files(references, output_dir):
    smiles_path = output_dir / "references.smi"
    metadata_path = output_dir / "references.tsv"
    with smiles_path.open("w", encoding="utf-8", newline="") as smiles_handle, metadata_path.open(
        "w", encoding="utf-8", newline=""
    ) as metadata_handle:
        columns = (
            "reference", "smiles", "target_similarity", "actual_similarity",
            "core_reactant_id", "first_reactant_id", "second_reactant_id",
            "core_index", "first_index", "second_index", "changed_fragments",
        )
        writer = csv.DictWriter(metadata_handle, fieldnames=columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for reference in references:
            smiles_handle.write(f"{reference['smiles']}\t{reference['name']}\n")
            selected = reference["selected"]
            roles = reference["roles"]
            writer.writerow(
                {
                    "reference": reference["name"],
                    "smiles": reference["smiles"],
                    "target_similarity": f"{reference['target']:.3f}",
                    "actual_similarity": f"{reference['similarity']:.6f}",
                    "core_reactant_id": selected[roles[0]]["reactant_id"],
                    "first_reactant_id": selected[roles[1]]["reactant_id"],
                    "second_reactant_id": selected[roles[2]]["reactant_id"],
                    "core_index": selected[roles[0]]["index"],
                    "first_index": selected[roles[1]]["index"],
                    "second_index": selected[roles[2]]["index"],
                    "changed_fragments": reference["changes"],
                }
            )

    molecules = [reference["molecule"] for reference in references]
    legends = [
        f"{reference['name']} | target {reference['target']:.2f} | actual {reference['similarity']:.3f}\n{reference['changes']}"
        for reference in references
    ]
    image = Draw.MolsToGridImage(
        molecules, molsPerRow=3, subImgSize=(500, 380), legends=legends, useSVG=False
    )
    image_path = output_dir / "references.png"
    if isinstance(image, Image.Image):
        image.save(image_path)
    else:
        image_path.write_bytes(image.data)
    return smiles_path, metadata_path, image_path


def write_comparison_plot(path, references, fragment_scores, full_scores, correlations, threshold):
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(18, 5.5), sharex=True, sharey=True)
    density = None
    for axis, reference in zip(axes, references):
        name = reference["name"]
        density = axis.hexbin(
            fragment_scores[name],
            full_scores[name],
            gridsize=42,
            mincnt=1,
            bins="log",
            cmap="viridis",
        )
        axis.axvline(threshold, color="#d62728", linestyle="--", linewidth=1.2)
        pearson, spearman = correlations[name]
        axis.set_title(
            f"{name}\nproduct similarity {reference['similarity']:.3f}\n"
            f"r={pearson:.3f}, ρ={spearman:.3f}"
        )
        axis.set_xlabel("Fragment similarity sum")
    axes[0].set_ylabel("Full-product ECFP4 similarity")
    figure.colorbar(density, ax=axes, label="count (log scale)", shrink=0.85)
    figure.suptitle("Controlled-reference fragment selection benchmark")
    figure.subplots_adjust(left=0.06, right=0.92, bottom=0.12, top=0.82, wspace=0.10)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def run(args):
    args.outdir.mkdir(parents=True, exist_ok=True)
    benchmark_rows = read_tsv(args.benchmark)
    known_products = {row["product_smiles"] for row in benchmark_rows}

    reference_id, _, original_reference = selection.read_reference(
        selection.DEFAULT_REFERENCES, 1
    )
    hypothesis = next(
        item
        for item in selection.make_hypotheses(original_reference, args.reactants)
        if item["name"] == "core1"
    )
    sequence = next(
        item
        for item in selection.parse_configs(args.wuxi)
        if item["enumeration"] == args.enumeration
        and item["number"] == args.reaction_sequence
    )
    core_role = sequence["core_roles"][0]
    first_role, second_role = [role for role in sequence["roles"] if role != core_role]
    roles = (core_role, first_role, second_role)

    rows_by_use, _ = selection.load_reactant_index(args.reactants, args.wuxi)
    scores = role_entries(sequence, hypothesis, rows_by_use)
    maps = entry_maps(scores, *roles)
    sampled_first = {int(row["first_index"]) for row in benchmark_rows}
    sampled_second = {int(row["second_index"]) for row in benchmark_rows}

    generator = np.random.default_rng(args.seed)
    original_row = benchmark_rows[int(generator.integers(len(benchmark_rows)))]
    original_selected = {
        core_role: maps[core_role][int(original_row["core_index"])],
        first_role: maps[first_role][int(original_row["first_index"])],
        second_role: maps[second_role][int(original_row["second_index"])],
    }
    original_molecule = Chem.MolFromSmiles(original_row["product_smiles"])
    original_fp = selection.fingerprint(original_molecule)
    references = [
        {
            "name": "reference_1_in_set",
            "target": 1.0,
            "similarity": 1.0,
            "smiles": original_row["product_smiles"],
            "molecule": original_molecule,
            "selected": original_selected,
            "roles": roles,
            "changes": "none",
        }
    ]

    outside_first = [entry for index, entry in maps[first_role].items() if index not in sampled_first]
    outside_second = [entry for index, entry in maps[second_role].items() if index not in sampled_second]

    one_change_options = []
    for changed_role, candidates in (
        (first_role, outside_first),
        (second_role, outside_second),
    ):
        one_change_options.append(
            closest_product(
                sequence,
                {role: entry for role, entry in original_selected.items() if role != changed_role},
                [[(changed_role, entry) for entry in candidates]],
                original_fp,
                0.70,
                known_products,
            )
        )
        one_change_options[-1]["changed_role"] = changed_role
    one_change = min(
        one_change_options,
        key=lambda item: (abs(item["similarity"] - 0.70), -item["similarity"]),
    )
    references.append(
        {
            "name": "reference_2_one_change",
            "target": 0.70,
            **one_change,
            "roles": roles,
            "changes": one_change["changed_role"],
        }
    )

    two_change = closest_product(
        sequence,
        {core_role: original_selected[core_role]},
        [
            [(first_role, entry) for entry in outside_first],
            [(second_role, entry) for entry in outside_second],
        ],
        original_fp,
        0.50,
        known_products,
    )
    references.append(
        {
            "name": "reference_3_two_changes",
            "target": 0.50,
            **two_change,
            "roles": roles,
            "changes": f"{first_role},{second_role}",
        }
    )

    smiles_path, metadata_path, image_path = write_reference_files(
        references, args.outdir
    )

    product_molecules = [Chem.MolFromSmiles(row["product_smiles"]) for row in benchmark_rows]
    product_fps = [selection.fingerprint(molecule) for molecule in product_molecules]
    fragment_scores = {}
    full_scores = {}
    correlations = {}
    stats_rows = []
    score_path = args.outdir / "benchmark_scores.tsv"
    with score_path.open("w", encoding="utf-8", newline="") as handle:
        columns = (
            "reference", "core_index", "first_index", "second_index",
            "fragment_similarity", "full_similarity",
        )
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for reference in references:
            name = reference["name"]
            fragment_scores[name] = fragment_scores_for_reference(
                benchmark_rows, reference, maps, roles
            )
            reference_fp = selection.fingerprint(reference["molecule"])
            full_scores[name] = np.asarray(
                DataStructs.BulkTanimotoSimilarity(reference_fp, product_fps)
            )
            correlations[name] = benchmark.correlations(
                fragment_scores[name], full_scores[name]
            )
            for row, fragment_score, full_score in zip(
                benchmark_rows, fragment_scores[name], full_scores[name]
            ):
                writer.writerow(
                    {
                        "reference": name,
                        "core_index": row["core_index"],
                        "first_index": row["first_index"],
                        "second_index": row["second_index"],
                        "fragment_similarity": f"{fragment_score:.6f}",
                        "full_similarity": f"{full_score:.6f}",
                    }
                )
            for row in benchmark.threshold_statistics(
                full_scores[name], fragment_scores[name], args.fragment_threshold
            ):
                stats_rows.append({"reference": name, **row})

    summary_path = args.outdir / "summary.tsv"
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        columns = (
            "reference", "target_product_similarity", "actual_product_similarity",
            "pearson_r", "spearman_rho",
        )
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for reference in references:
            pearson, spearman = correlations[reference["name"]]
            writer.writerow(
                {
                    "reference": reference["name"],
                    "target_product_similarity": f"{reference['target']:.3f}",
                    "actual_product_similarity": f"{reference['similarity']:.6f}",
                    "pearson_r": f"{pearson:.6f}",
                    "spearman_rho": f"{spearman:.6f}",
                }
            )

    stats_path = args.outdir / "threshold_stats.tsv"
    with stats_path.open("w", encoding="utf-8", newline="") as handle:
        columns = (
            "reference", "group", "top_molecules", "selected_top_molecules",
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

    plot_path = args.outdir / "reference_comparison.png"
    write_comparison_plot(
        plot_path,
        references,
        fragment_scores,
        full_scores,
        correlations,
        args.fragment_threshold,
    )
    for reference in references:
        print(
            f"{reference['name']} target={reference['target']:.3f} "
            f"actual={reference['similarity']:.3f} changes={reference['changes']}"
        )
    print(smiles_path)
    print(metadata_path)
    print(image_path)
    print(summary_path)
    print(stats_path)
    print(plot_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--wuxi", type=Path, default=selection.DEFAULT_WUXI)
    parser.add_argument("--reactants", type=Path, default=selection.DEFAULT_REACTANTS)
    parser.add_argument("--enumeration", default="WXE0038")
    parser.add_argument("--reaction-sequence", type=int, default=58)
    parser.add_argument("--fragment-threshold", type=float, default=0.90)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    # WXRXN017 has a harmless product-only atom map which RDKit otherwise
    # reports once per enumerated product.
    with rdBase.BlockLogs():
        run(args)


if __name__ == "__main__":
    main()
