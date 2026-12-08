#!/usr/bin/env python3
"""Convert WuXi virtual-library source data into enumeration inputs."""

import argparse
import csv
import itertools
import json
import logging
import math
from pathlib import Path

from utils import (
    MANIFEST_COLUMNS,
    REACTION_ID_PREFIXES,
    REACTION_COLUMNS,
    ConversionError,
    checked_tsv_value,
    read_sdf_properties,
    read_tsv,
    repository_path,
    standard_form,
    write_tsv,
)


LOG = logging.getLogger("wuxi_converter")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PART_LIBRARIES = {2: "WXCD", 3: "WXDL"}


def id_number(identifier, prefix):
    if not identifier.startswith(prefix):
        raise ConversionError(f"Invalid {prefix} identifier: {identifier}")
    try:
        return int(identifier[len(prefix) :])
    except ValueError as exc:
        raise ConversionError(f"Invalid {prefix} identifier: {identifier}") from exc


def ordered_unique(values):
    result = []
    for value in values:
        if value not in result:
            result.append(value)
    return result


def validate_reaction_smarts(smarts, source):
    try:
        from rdkit.Chem import AllChem
    except ImportError as exc:
        raise ConversionError("RDKit is required to validate reaction SMARTS") from exc

    reaction = AllChem.ReactionFromSmarts(smarts)
    if reaction is None:
        raise ConversionError(f"Invalid reaction SMARTS in {source}")
    if reaction.GetNumReactantTemplates() != 2:
        raise ConversionError(f"Expected two reactants in reaction SMARTS from {source}")


def read_part1_reactions(csv_path):
    rows = []
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        expected = ["BB1", "BB2", "Reaction Template"]
        if reader.fieldnames != expected:
            raise ConversionError(f"Unexpected header in {csv_path}: {reader.fieldnames}")

        for line_number, row in enumerate(reader, 2):
            values = [row[name].strip() for name in expected]
            if not any(values):
                continue
            if not all(values):
                raise ConversionError(f"{csv_path}:{line_number}: incomplete reaction row")
            bb1, bb2, smarts = values
            validate_reaction_smarts(smarts, f"{csv_path}:{line_number}")
            rows.append({"bb1": bb1, "bb2": bb2, "smarts": smarts})

    if not rows:
        raise ConversionError(f"No reactions found in {csv_path}")
    return rows


def group_by_smarts(rows):
    groups = []
    by_smarts = {}
    for row in rows:
        group = by_smarts.get(row["smarts"])
        if group is None:
            group = {"smarts": row["smarts"], "rows": []}
            by_smarts[row["smarts"]] = group
            groups.append(group)
        group["rows"].append(row)
    return groups


def referenced_building_blocks(rows):
    building_blocks = []
    for row in rows:
        for bbid in (row["bb1"], row["bb2"]):
            if bbid not in building_blocks:
                building_blocks.append(bbid)
    return building_blocks


def convert_reactant(sdf_path, smi_path):
    """Copy the complete WuXi metadata supplied in Part 1 and Step 2 SDFs."""
    records = read_sdf_properties(sdf_path, ("smiles", "inchikey", "wxid", "lnid"))
    seen_wxid = set()
    seen_lnid = set()

    smi_path.parent.mkdir(parents=True, exist_ok=True)
    with smi_path.open("w", encoding="utf-8", newline="") as handle:
        handle.write("smiles\tinchikey\twxid\tlnid\n")
        for record in records:
            wxid = record["wxid"]
            lnid = record["lnid"]
            if wxid in seen_wxid:
                raise ConversionError(f"Duplicate wxid {wxid!r} in {sdf_path}")
            if lnid in seen_lnid:
                raise ConversionError(f"Duplicate lnid {lnid!r} in {sdf_path}")
            seen_wxid.add(wxid)
            seen_lnid.add(lnid)
            values = (record["smiles"], record["inchikey"], wxid, lnid)
            handle.write(
                "\t".join(checked_tsv_value(value, sdf_path.name) for value in values)
                + "\n"
            )
    return len(records)


def convert_named_reactant(sdf_path, smi_path):
    """Convert a Step 1 SDF, where the name property is the WuXi ID."""
    try:
        from rdkit import Chem
        from rdkit.Chem import inchi
    except ImportError as exc:
        raise ConversionError("RDKit is required to convert Step 1 SDF files") from exc

    supplier = Chem.SDMolSupplier(str(sdf_path), removeHs=False)
    seen_wxid = set()
    rows = []
    for record_number, molecule in enumerate(supplier, 1):
        if molecule is None:
            raise ConversionError(f"Invalid molecule in {sdf_path}, record {record_number}")
        if not molecule.HasProp("name"):
            raise ConversionError(f"Missing name in {sdf_path}, record {record_number}")
        wxid = molecule.GetProp("name").strip()
        if not wxid:
            raise ConversionError(f"Blank name in {sdf_path}, record {record_number}")
        if wxid in seen_wxid:
            raise ConversionError(f"Duplicate wxid {wxid!r} in {sdf_path}")
        seen_wxid.add(wxid)
        smiles = Chem.MolToSmiles(molecule, canonical=True)
        inchikey = inchi.MolToInchiKey(molecule)
        if not smiles or not inchikey:
            raise ConversionError(f"Could not convert {sdf_path}, record {record_number}")
        rows.append((smiles, inchikey, wxid))

    if not rows:
        raise ConversionError(f"No records found in {sdf_path}")
    smi_path.parent.mkdir(parents=True, exist_ok=True)
    with smi_path.open("w", encoding="utf-8", newline="") as handle:
        handle.write("smiles\tinchikey\twxid\n")
        for row in rows:
            handle.write(
                "\t".join(checked_tsv_value(value, sdf_path.name) for value in row)
                + "\n"
            )
    return len(rows)


def write_core_reactant(cores, smi_path):
    try:
        from rdkit import Chem
        from rdkit.Chem import inchi
    except ImportError as exc:
        raise ConversionError("RDKit is required to convert core SMILES") from exc

    seen_wxid = set()
    rows = []
    for core in cores:
        wxid = core["core_id"]
        if wxid in seen_wxid:
            raise ConversionError(f"Duplicate core wxid {wxid!r}")
        seen_wxid.add(wxid)
        molecule = Chem.MolFromSmiles(core["smiles"])
        if molecule is None:
            raise ConversionError(f"Invalid core SMILES for {wxid}: {core['smiles']}")
        inchikey = inchi.MolToInchiKey(molecule)
        if not inchikey:
            raise ConversionError(f"Could not generate InChIKey for core {wxid}")
        rows.append((core["smiles"], inchikey, wxid))

    smi_path.parent.mkdir(parents=True, exist_ok=True)
    with smi_path.open("w", encoding="utf-8", newline="") as handle:
        handle.write("smiles\tinchikey\twxid\n")
        for row in rows:
            handle.write(
                "\t".join(checked_tsv_value(value, smi_path.name) for value in row)
                + "\n"
            )
    return len(rows)


def assign_reaction_ids(smarts_values, reaction_rows, provider):
    prefix = REACTION_ID_PREFIXES[provider]
    by_smarts = {
        row["reaction_smarts"]: row["reaction_id"]
        for row in reaction_rows
        if row["reaction_id"].startswith(prefix)
    }
    next_number = max(
        (
            id_number(row["reaction_id"], prefix)
            for row in reaction_rows
            if row["reaction_id"].startswith(prefix)
        ),
        default=0,
    )
    for smarts in ordered_unique(smarts_values):
        if smarts in by_smarts:
            continue
        next_number += 1
        reaction_id = f"{prefix}{next_number:03d}"
        by_smarts[smarts] = reaction_id
        reaction_rows.append({"reaction_id": reaction_id, "reaction_smarts": smarts})
    reaction_rows.sort(key=lambda row: row["reaction_id"])
    return by_smarts


def next_enumeration_number(manifest_rows):
    return max(
        (
            id_number(row["enumeration_id"], "WXE")
            for row in manifest_rows
            if row["enumeration_id"].startswith("WXE")
        ),
        default=0,
    )


def assign_part1_enumeration_ids(groups, manifest_rows):
    current = {
        row["reaction_smarts"]: row["enumeration_id"]
        for row in manifest_rows
        if row["provider"] == "wuxi" and row["library"] == "WXVL"
    }
    next_number = next_enumeration_number(manifest_rows)
    for group in groups:
        enumeration_id = current.get(group["smarts"])
        if enumeration_id is None:
            next_number += 1
            enumeration_id = f"WXE{next_number:04d}"
        group["enumeration_id"] = enumeration_id


def assign_group_enumeration_ids(groups, manifest_rows, library):
    current_ids = sorted(
        (
            row["enumeration_id"]
            for row in manifest_rows
            if row["provider"] == "wuxi" and row["library"] == library
        ),
        key=lambda value: id_number(value, "WXE"),
    )
    next_number = next_enumeration_number(manifest_rows)
    for index, group in enumerate(groups):
        if index < len(current_ids):
            group["enumeration_id"] = current_ids[index]
        else:
            next_number += 1
            group["enumeration_id"] = f"WXE{next_number:04d}"


def part1_enumeration_size(group, reactant_sizes):
    total = 0
    for row in group["rows"]:
        unique_ids = ordered_unique((row["bb1"], row["bb2"]))
        total += math.prod(reactant_sizes[bbid] for bbid in unique_ids)
    return total


def write_part1_gapars(group, output_root, reactant_sizes):
    bbids = referenced_building_blocks(group["rows"])
    labels = {bbid: f"r{number}" for number, bbid in enumerate(bbids, 1)}
    lines = ["# Reactant"]
    lines.extend(f"{labels[bbid]}:\treactants/WXVL_{bbid}.smi" for bbid in bbids)
    lines.extend(["", "# Fixed", ""])

    for sequence_number, row in enumerate(group["rows"], 1):
        connectivity = f"{labels[row['bb1']]}+{labels[row['bb2']]}:p1"
        lines.extend(
            [
                f"# Reaction Sequence {sequence_number}",
                f"R1:\t{group['reaction_id']}\t{group['smarts']}\t{connectivity}",
                "",
            ]
        )

    config_path = output_root / f"{group['enumeration_id']}_gapars.new"
    config_path.write_text("\n".join(lines), encoding="utf-8", newline="")
    return config_path, part1_enumeration_size(group, reactant_sizes)


def convert_part1(raw_root, output_root):
    raw_root = Path(raw_root).resolve()
    output_root = Path(output_root).resolve()
    part_dir = raw_root / "part1"
    reaction_csv = part_dir / "Reaction_template_part1.csv"
    if not reaction_csv.is_file():
        raise ConversionError(f"Reaction CSV was not found: {reaction_csv}")

    registry_dir = output_root.parent
    manifest_path = registry_dir / "manifest.tsv"
    reactions_path = registry_dir / "reactions.tsv"
    manifest_rows = read_tsv(manifest_path, MANIFEST_COLUMNS)
    reaction_rows = read_tsv(reactions_path, REACTION_COLUMNS)

    rows = read_part1_reactions(reaction_csv)
    groups = group_by_smarts(rows)
    reaction_ids = assign_reaction_ids(
        (group["smarts"] for group in groups), reaction_rows, "wuxi"
    )
    for group in groups:
        group["reaction_id"] = reaction_ids[group["smarts"]]
    assign_part1_enumeration_ids(groups, manifest_rows)

    LOG.info("Read %d reaction rows in %d canonical SMARTS groups", len(rows), len(groups))
    reactants_dir = output_root / "reactants"
    reactant_sizes = {}
    written = []
    for bbid in referenced_building_blocks(rows):
        sdf_path = part_dir / f"{bbid}.sdf"
        if not sdf_path.is_file():
            raise ConversionError(f"Referenced SDF was not found: {sdf_path}")
        smi_path = reactants_dir / f"WXVL_{bbid}.smi"
        reactant_sizes[bbid] = convert_reactant(sdf_path, smi_path)
        written.append(smi_path)
        LOG.info("Converted %s: %d records", bbid, reactant_sizes[bbid])

    current_manifest_rows = []
    for group in groups:
        config_path, size = write_part1_gapars(group, output_root, reactant_sizes)
        written.append(config_path)
        current_manifest_rows.append(
            {
                "enumeration_id": group["enumeration_id"],
                "provider": "wuxi",
                "library": "WXVL",
                "reaction_ids": json.dumps([[group["reaction_id"]]]),
                "reaction_smarts": group["smarts"],
                "sequence_count": str(len(group["rows"])),
                "enumeration_size": standard_form(size),
                "config_path": repository_path(config_path),
            }
        )
        LOG.info(
            "Wrote %s: %d sequences, size %s",
            group["enumeration_id"],
            len(group["rows"]),
            standard_form(size),
        )

    manifest_rows = [
        row
        for row in manifest_rows
        if not (row["provider"] == "wuxi" and row["library"] == "WXVL")
    ]
    manifest_rows.extend(current_manifest_rows)
    manifest_rows.sort(key=lambda row: row["enumeration_id"])
    write_tsv(manifest_path, MANIFEST_COLUMNS, manifest_rows)
    write_tsv(reactions_path, REACTION_COLUMNS, reaction_rows)
    written.extend((manifest_path, reactions_path))
    return tuple(written)


def split_bb_list(value, source):
    values = tuple(part.strip() for part in value.split(",") if part.strip())
    if not values:
        raise ConversionError(f"Empty building-block list in {source}")
    if len(values) != len(set(values)):
        raise ConversionError(f"Duplicate building block in {source}: {value}")
    return values


def read_core_groups(core_csv):
    expected = [
        "WXID CORE",
        "SMILES CORE",
        "Step1 RXN BB",
        "Step1 RXN CORE",
        "Step2 RXN BB",
        "Step2 RXN CORE",
    ]
    latest_by_id = {}
    source_rows = 0
    with Path(core_csv).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != expected:
            raise ConversionError(f"Unexpected header in {core_csv}: {reader.fieldnames}")
        for line_number, row in enumerate(reader, 2):
            values = [row[name].strip() for name in expected]
            if not any(values):
                continue
            if not all(values):
                raise ConversionError(f"{core_csv}:{line_number}: incomplete core row")
            source_rows += 1
            latest_by_id[values[0]] = {
                "core_id": values[0],
                "smiles": values[1],
                "step1_bbs": split_bb_list(values[2], f"{core_csv}:{line_number}"),
                "step1_core": values[3],
                "step2_bbs": split_bb_list(values[4], f"{core_csv}:{line_number}"),
                "step2_core": values[5],
            }

    groups = []
    by_recipe = {}
    for core in latest_by_id.values():
        recipe = (
            core["step1_bbs"],
            core["step1_core"],
            core["step2_bbs"],
            core["step2_core"],
        )
        group = by_recipe.get(recipe)
        if group is None:
            group = {
                "step1_bbs": core["step1_bbs"],
                "step1_core": core["step1_core"],
                "step2_bbs": core["step2_bbs"],
                "step2_core": core["step2_core"],
                "cores": [],
            }
            by_recipe[recipe] = group
            groups.append(group)
        group["cores"].append(core)

    if not groups:
        raise ConversionError(f"No core rows found in {core_csv}")
    return groups, source_rows, len(latest_by_id)


def read_reaction_lookup(reaction_csv):
    lookup = {}
    with Path(reaction_csv).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header is None or len(header) != 3:
            raise ConversionError(f"Unexpected header in {reaction_csv}: {header}")
        for line_number, fields in enumerate(reader, 2):
            if not fields or not any(field.strip() for field in fields):
                continue
            if len(fields) != 3 or not all(field.strip() for field in fields):
                raise ConversionError(f"{reaction_csv}:{line_number}: incomplete reaction row")
            bbid, core_reference, smarts = (field.strip() for field in fields)
            key = (bbid, core_reference)
            if key in lookup:
                raise ConversionError(f"Duplicate reaction lookup {key} in {reaction_csv}")
            validate_reaction_smarts(smarts, f"{reaction_csv}:{line_number}")
            lookup[key] = smarts
    if not lookup:
        raise ConversionError(f"No reaction templates found in {reaction_csv}")
    return lookup


def add_group_sequences(groups, reaction_lookup):
    for group in groups:
        sequences = []
        for step1_bb, step2_bb in itertools.product(
            group["step1_bbs"], group["step2_bbs"]
        ):
            step1_key = (step1_bb, group["step1_core"])
            step2_key = (step2_bb, group["step2_core"])
            if step1_key not in reaction_lookup:
                raise ConversionError(f"Reaction lookup was not found: {step1_key}")
            if step2_key not in reaction_lookup:
                raise ConversionError(f"Reaction lookup was not found: {step2_key}")
            sequences.append(
                {
                    "step1_bb": step1_bb,
                    "step1_smarts": reaction_lookup[step1_key],
                    "step2_bb": step2_bb,
                    "step2_smarts": reaction_lookup[step2_key],
                }
            )
        group["sequences"] = sequences


def referenced_step_bbs(groups, step):
    values = []
    key = f"step{step}_bbs"
    for group in groups:
        for bbid in group[key]:
            if bbid not in values:
                values.append(bbid)
    return values


def write_multistep_gapars(group, output_root, library, group_number, reactant_sizes):
    core_name = f"{library}_CORE_{group_number:03d}.smi"
    labels = {("core", None): "r1"}
    next_label = 2
    for step in (1, 2):
        for bbid in group[f"step{step}_bbs"]:
            labels[(step, bbid)] = f"r{next_label}"
            next_label += 1

    lines = ["# Reactant", f"r1:\treactants/{core_name}"]
    for step in (1, 2):
        for bbid in group[f"step{step}_bbs"]:
            name = f"{library}_{bbid}_{step}.smi"
            lines.append(f"{labels[(step, bbid)]}:\treactants/{name}")
    lines.extend(["", "# Fixed", ""])

    for sequence_number, sequence in enumerate(group["sequences"], 1):
        lines.extend(
            [
                f"# Reaction Sequence {sequence_number}",
                f"R1:\t{sequence['step1_reaction_id']}\t"
                f"{sequence['step1_smarts']}\t"
                f"{labels[(1, sequence['step1_bb'])]}+r1:p1",
                f"R2:\t{sequence['step2_reaction_id']}\t"
                f"{sequence['step2_smarts']}\t"
                f"{labels[(2, sequence['step2_bb'])]}+p1:p2",
                "",
            ]
        )

    config_path = output_root / f"{group['enumeration_id']}_gapars.new"
    config_path.write_text("\n".join(lines), encoding="utf-8", newline="")
    size = len(group["cores"]) * sum(
        reactant_sizes[(1, sequence["step1_bb"])]
        * reactant_sizes[(2, sequence["step2_bb"])]
        for sequence in group["sequences"]
    )
    return config_path, size


def convert_multistep_part(raw_root, output_root, part):
    raw_root = Path(raw_root).resolve()
    output_root = Path(output_root).resolve()
    library = PART_LIBRARIES[part]
    part_dir = raw_root / f"part{part}"
    core_csv = part_dir / f"part{part}_CORE.csv"
    reaction_csv = part_dir / "reaction_template2.csv"
    for path in (core_csv, reaction_csv):
        if not path.is_file():
            raise ConversionError(f"Required CSV was not found: {path}")

    registry_dir = output_root.parent
    manifest_path = registry_dir / "manifest.tsv"
    reactions_path = registry_dir / "reactions.tsv"
    manifest_rows = read_tsv(manifest_path, MANIFEST_COLUMNS)
    reaction_rows = read_tsv(reactions_path, REACTION_COLUMNS)

    groups, source_count, core_count = read_core_groups(core_csv)
    reaction_lookup = read_reaction_lookup(reaction_csv)
    add_group_sequences(groups, reaction_lookup)
    all_smarts = [
        smarts
        for group in groups
        for sequence in group["sequences"]
        for smarts in (sequence["step1_smarts"], sequence["step2_smarts"])
    ]
    reaction_ids = assign_reaction_ids(all_smarts, reaction_rows, "wuxi")
    for group in groups:
        for sequence in group["sequences"]:
            sequence["step1_reaction_id"] = reaction_ids[sequence["step1_smarts"]]
            sequence["step2_reaction_id"] = reaction_ids[sequence["step2_smarts"]]
    assign_group_enumeration_ids(groups, manifest_rows, library)

    LOG.info(
        "Read Part %d: %d source rows, %d unique cores, %d ordered recipe groups",
        part,
        source_count,
        core_count,
        len(groups),
    )
    reactants_dir = output_root / "reactants"
    reactant_sizes = {}
    written = []
    for step in (1, 2):
        for bbid in referenced_step_bbs(groups, step):
            sdf_path = part_dir / f"step{step} BB" / f"{bbid}.sdf"
            if not sdf_path.is_file():
                raise ConversionError(f"Referenced SDF was not found: {sdf_path}")
            smi_path = reactants_dir / f"{library}_{bbid}_{step}.smi"
            converter = convert_named_reactant if step == 1 else convert_reactant
            reactant_sizes[(step, bbid)] = converter(sdf_path, smi_path)
            written.append(smi_path)
            LOG.info(
                "Converted %s Step %d %s: %d records",
                library,
                step,
                bbid,
                reactant_sizes[(step, bbid)],
            )

    current_manifest_rows = []
    for group_number, group in enumerate(groups, 1):
        core_path = reactants_dir / f"{library}_CORE_{group_number:03d}.smi"
        write_core_reactant(group["cores"], core_path)
        written.append(core_path)
        config_path, size = write_multistep_gapars(
            group, output_root, library, group_number, reactant_sizes
        )
        written.append(config_path)
        reaction_sequences = ordered_unique(
            (
                sequence["step1_reaction_id"],
                sequence["step2_reaction_id"],
            )
            for sequence in group["sequences"]
        )
        smarts = ordered_unique(
            value
            for sequence in group["sequences"]
            for value in (sequence["step1_smarts"], sequence["step2_smarts"])
        )
        current_manifest_rows.append(
            {
                "enumeration_id": group["enumeration_id"],
                "provider": "wuxi",
                "library": library,
                "reaction_ids": json.dumps(
                    [list(sequence) for sequence in reaction_sequences]
                ),
                "reaction_smarts": ";".join(smarts),
                "sequence_count": str(len(group["sequences"])),
                "enumeration_size": standard_form(size),
                "config_path": repository_path(config_path),
            }
        )
        LOG.info(
            "Wrote %s (%s group %03d): %d cores, %d sequences, size %s",
            group["enumeration_id"],
            library,
            group_number,
            len(group["cores"]),
            len(group["sequences"]),
            standard_form(size),
        )

    manifest_rows = [
        row
        for row in manifest_rows
        if not (row["provider"] == "wuxi" and row["library"] == library)
    ]
    manifest_rows.extend(current_manifest_rows)
    manifest_rows.sort(key=lambda row: row["enumeration_id"])
    write_tsv(manifest_path, MANIFEST_COLUMNS, manifest_rows)
    write_tsv(reactions_path, REACTION_COLUMNS, reaction_rows)
    written.extend((manifest_path, reactions_path))
    return tuple(written)


def convert_part2(raw_root, output_root):
    return convert_multistep_part(raw_root, output_root, 2)


def convert_part3(raw_root, output_root):
    return convert_multistep_part(raw_root, output_root, 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_root", type=Path)
    parser.add_argument("--part", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument(
        "--outdir",
        type=Path,
        default=PROJECT_ROOT / "data" / "enumerations" / "wuxi",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(message)s",
    )

    converters = {1: convert_part1, 2: convert_part2, 3: convert_part3}
    try:
        written = converters[args.part](args.raw_root, args.outdir)
    except ConversionError as exc:
        parser.error(str(exc))
    for path in written:
        print(path)


if __name__ == "__main__":
    main()
