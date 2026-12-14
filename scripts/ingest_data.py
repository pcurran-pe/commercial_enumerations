#!/usr/bin/env python3
"""Convert all supported raw vendor inputs into enumeration files."""

import argparse
import json
import logging
import operator
import sys
from functools import reduce
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONVERTER_DIR = Path(__file__).resolve().parent / "converters"
sys.path.insert(0, str(CONVERTER_DIR))

import otava  # noqa: E402
import wuxi  # noqa: E402
import chemspace  # noqa: E402
from fragment import features  # noqa: E402
from fragment import arthor  # noqa: E402
from utils import (  # noqa: E402
    MANIFEST_COLUMNS,
    REACTION_COLUMNS,
    ConversionError,
    read_tsv,
    repository_path,
    standard_form,
    write_tsv,
)


LOG = logging.getLogger("ingest_data")
SUMMARY_COLUMNS = (
    "provider",
    "reaction_count",
    "enumeration_file_count",
    "total_possible_molecules",
)


def product(values):
    return reduce(operator.mul, values, 1)


def find_otava_inputs(raw_root):
    raw_root = Path(raw_root)
    if not raw_root.is_dir():
        raise ConversionError(f"OTAVA raw directory was not found: {raw_root}")

    inputs = []
    for reactants_file in raw_root.rglob("reactants.txt"):
        input_dir = reactants_file.parent
        if (input_dir / "reactions.txt").is_file() or (
            input_dir / "reaction.txt"
        ).is_file():
            inputs.append(input_dir)
    if not inputs:
        raise ConversionError(f"No OTAVA inputs were found in {raw_root}")
    return sorted(set(inputs))


def find_chemspace_archive(raw_root):
    raw_root = Path(raw_root)
    archives = sorted(raw_root.glob("*.zip")) if raw_root.is_dir() else []
    if len(archives) != 1:
        raise ConversionError(
            f"Expected one Chemspace ZIP under {raw_root}, found {len(archives)}"
        )
    return archives[0]


def smi_size(path):
    with Path(path).open(encoding="utf-8") as handle:
        size = sum(1 for _ in handle) - 1
    if size < 1:
        raise ConversionError(f"No reactants were written to {path}")
    return size


def config_enumeration_size(config_path, reactant_size_cache):
    config_path = Path(config_path).resolve()
    reactant_files = {}
    sequences = []
    current_roles = None

    with config_path.open(encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("# Reaction Sequence"):
                current_roles = []
                sequences.append(current_roles)
                continue
            if line.startswith("#"):
                continue

            fields = line.split("\t")
            label = fields[0].rstrip(":")
            if label.startswith("r") and label[1:].isdigit():
                if len(fields) != 2:
                    raise ConversionError(
                        f"{config_path}:{line_number}: invalid reactant line"
                    )
                reactant_files[label] = (config_path.parent / fields[1]).resolve()
            elif label.startswith("R") and label[1:].isdigit():
                if current_roles is None or len(fields) != 4:
                    raise ConversionError(
                        f"{config_path}:{line_number}: invalid reaction line"
                    )
                roles_text, _ = fields[3].split(":", 1)
                current_roles.extend(roles_text.split("+"))

    if not sequences:
        raise ConversionError(f"No reaction sequences found in {config_path}")

    total = 0
    for roles in sequences:
        variable_roles = []
        for role in roles:
            if role.startswith("r") and role not in variable_roles:
                variable_roles.append(role)
        missing = [role for role in variable_roles if role not in reactant_files]
        if missing:
            raise ConversionError(
                f"Undefined reactants in {config_path}: {', '.join(missing)}"
            )
        sizes = []
        for role in variable_roles:
            path = reactant_files[role]
            if path not in reactant_size_cache:
                reactant_size_cache[path] = smi_size(path)
            sizes.append(reactant_size_cache[path])
        total += product(sizes)
    return total


def write_summary(output_root):
    manifest_rows = read_tsv(output_root / "manifest.tsv", MANIFEST_COLUMNS)
    providers = {}
    reactant_size_cache = {}

    for row in manifest_rows:
        provider = row["provider"]
        summary = providers.setdefault(
            provider,
            {"reaction_ids": set(), "enumeration_count": 0, "molecule_count": 0},
        )
        reaction_sequences = json.loads(row["reaction_ids"])
        for sequence in reaction_sequences:
            summary["reaction_ids"].update(sequence)

        config_path = Path(row["config_path"])
        if not config_path.is_absolute():
            config_path = PROJECT_ROOT / config_path
        if not config_path.is_file():
            raise ConversionError(f"Enumeration file was not found: {config_path}")
        summary["enumeration_count"] += 1
        summary["molecule_count"] += config_enumeration_size(
            config_path, reactant_size_cache
        )

    summary_rows = [
        {
            "provider": provider,
            "reaction_count": str(len(values["reaction_ids"])),
            "enumeration_file_count": str(values["enumeration_count"]),
            "total_possible_molecules": standard_form(values["molecule_count"]),
        }
        for provider, values in providers.items()
    ]
    summary_path = output_root / "summary.tsv"
    write_tsv(summary_path, SUMMARY_COLUMNS, summary_rows)
    return summary_path


def register_otava(input_dir, output_dir, written, registry_dir):
    enum_id, reaction_smarts = otava.read_reaction(input_dir)
    config_path = output_dir / f"{enum_id}_gapars.new"
    reactant_sizes = [smi_size(path) for path in written if path.suffix == ".smi"]
    enumeration_size = product(reactant_sizes)

    reactions_path = registry_dir / "reactions.tsv"
    reaction_rows = read_tsv(reactions_path, REACTION_COLUMNS)
    for row in reaction_rows:
        if row["reaction_id"] == enum_id and row["reaction_smarts"] != reaction_smarts:
            raise ConversionError(
                f"Reaction name {enum_id!r} is already assigned to different SMARTS"
            )
    reaction_rows = [row for row in reaction_rows if row["reaction_id"] != enum_id]
    reaction_rows.append(
        {"reaction_id": enum_id, "reaction_smarts": reaction_smarts}
    )
    reaction_rows.sort(key=lambda row: row["reaction_id"])
    write_tsv(reactions_path, REACTION_COLUMNS, reaction_rows)

    manifest_path = registry_dir / "manifest.tsv"
    manifest_rows = read_tsv(manifest_path, MANIFEST_COLUMNS)
    manifest_rows = [
        row
        for row in manifest_rows
        if not (row["provider"] == "otava" and row["enumeration_id"] == enum_id)
    ]
    manifest_rows.append(
        {
            "enumeration_id": enum_id,
            "provider": "otava",
            "library": enum_id.split("_", 1)[0],
            "reaction_ids": json.dumps([[enum_id]]),
            "reaction_smarts": reaction_smarts,
            "sequence_count": "1",
            "enumeration_size": standard_form(enumeration_size),
            "config_path": repository_path(config_path),
        }
    )
    manifest_rows.sort(key=lambda row: row["enumeration_id"])
    write_tsv(manifest_path, MANIFEST_COLUMNS, manifest_rows)


def process_all(raw_root, output_root, wuxi_only=False, chemspace_only=False,
                generate_features=False,
                gen_cs_command="genCSfeats.py", feature_workers=None,
                arthor_dir=arthor.DEFAULT_ARTHOR_DIR, arthor_jobs=8,
                conversion_workers=None):
    raw_root = Path(raw_root).resolve()
    output_root = Path(output_root).resolve()

    written = []
    if not chemspace_only:
        wuxi_raw = raw_root / "wuxi" / "WuXi_Virtual_Library_Raw_Data"
        for part, converter in (
            (1, wuxi.convert_part1),
            (2, wuxi.convert_part2),
            (3, wuxi.convert_part3),
        ):
            LOG.info("Processing WuXi Part %d from %s", part, wuxi_raw)
            written.extend(converter(wuxi_raw, output_root / "wuxi"))

        wuxi_reactants_path = wuxi.write_reactant_index(output_root / "wuxi")
        written.append(wuxi_reactants_path)
        LOG.info("Wrote WuXi reactant index to %s", wuxi_reactants_path)

        if generate_features:
            feature_path = features.build_features(
                wuxi_reactants_path,
                output_root / "wuxi" / "features",
                command=gen_cs_command,
                workers=feature_workers,
                arthor_dir=arthor_dir,
                arthor_jobs=arthor_jobs,
            )
            written.append(feature_path)
            LOG.info("Wrote WuXi fragment features to %s", feature_path.parent)

    if not wuxi_only and not chemspace_only:
        otava_raw = raw_root / "otava"
        for input_dir in find_otava_inputs(otava_raw):
            enum_id, _ = otava.read_reaction(input_dir)
            output_dir = output_root / "otava"
            LOG.info("Processing OTAVA %s from %s", enum_id, input_dir)
            otava_written = otava.convert(input_dir, output_dir)
            register_otava(input_dir, output_dir, otava_written, output_root)
            written.extend(otava_written)

    if not wuxi_only:
        archive = find_chemspace_archive(raw_root / "chemspace")
        LOG.info("Processing Chemspace from %s", archive)
        chemspace_written = chemspace.convert(
            archive,
            output_root / "chemspace",
            workers=conversion_workers,
        )
        written.extend(chemspace_written)
        chemspace_reactants_path = output_root / "chemspace" / "reactants.tsv"
        if generate_features:
            feature_path = features.build_features(
                chemspace_reactants_path,
                output_root / "chemspace" / "features",
                command=gen_cs_command,
                workers=feature_workers,
                arthor_dir=arthor_dir,
                arthor_jobs=arthor_jobs,
            )
            written.append(feature_path)
            LOG.info("Wrote Chemspace fragment features to %s", feature_path.parent)

    summary_path = write_summary(output_root)
    written.append(summary_path)
    LOG.info("Wrote provider summary to %s", summary_path)

    LOG.info("Finished processing raw inputs")
    return tuple(written)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=PROJECT_ROOT / "data" / "enumerations",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
    )
    provider_group = parser.add_mutually_exclusive_group()
    provider_group.add_argument(
        "--wuxi-only",
        action="store_true",
        help="Process WuXi without processing OTAVA inputs",
    )
    provider_group.add_argument(
        "--chemspace-only",
        action="store_true",
        help="Process Chemspace without processing WuXi or OTAVA inputs",
    )
    parser.add_argument(
        "--generate-fragment-features",
        action="store_true",
        help="Run server-side ChemSailor, ECFP4 and SYBYL feature generation",
    )
    parser.add_argument(
        "--features-only",
        action="store_true",
        help="Generate features from an existing wuxi/reactants.tsv",
    )
    parser.add_argument("--gen-cs-command", default="genCSfeats.py")
    parser.add_argument("--feature-workers", type=int)
    parser.add_argument("--conversion-workers", type=int)
    parser.add_argument("--arthor-dir", type=Path, default=arthor.DEFAULT_ARTHOR_DIR)
    parser.add_argument("--arthor-jobs", type=int, default=8)
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(message)s",
    )

    try:
        if args.features_only:
            provider = "chemspace" if args.chemspace_only else "wuxi"
            features.build_features(
                args.outdir / provider / "reactants.tsv",
                args.outdir / provider / "features",
                command=args.gen_cs_command,
                workers=args.feature_workers,
                arthor_dir=args.arthor_dir,
                arthor_jobs=args.arthor_jobs,
            )
        else:
            process_all(
                args.raw_root,
                args.outdir,
                wuxi_only=args.wuxi_only,
                chemspace_only=args.chemspace_only,
                generate_features=args.generate_fragment_features,
                gen_cs_command=args.gen_cs_command,
                feature_workers=args.feature_workers,
                arthor_dir=args.arthor_dir,
                arthor_jobs=args.arthor_jobs,
                conversion_workers=args.conversion_workers,
            )
    except (ConversionError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
