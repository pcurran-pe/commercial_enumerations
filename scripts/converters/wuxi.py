#!/usr/bin/env python3
"""Convert WuXi virtual-library source data into enumeration inputs."""

import argparse
import csv
import itertools
import json
import logging
import operator
from functools import reduce
from pathlib import Path

from utils import (
    MANIFEST_COLUMNS,
    REACTANT_INDEX_COLUMNS,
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
SYNTHON_SMARTS_OVERRIDES = {
    "[NH:1][NH2:2].[C:3][C:4](=O)[C:5]>>[C:3][C:4](=N[NH])[C:5]":
        "[NH:1][NH2:2].[C:3][C:4](=O)[C:5]>>[C:3][C:4](=[N:2][NH:1])[C:5]",
}


def product(values):
    return reduce(operator.mul, values, 1)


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


def config_reactant_files(config_path):
    paths = []
    with Path(config_path).open(encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split("\t")
            label = fields[0].rstrip(":")
            if not (label.startswith("r") and label[1:].isdigit()):
                continue
            if len(fields) != 2:
                raise ConversionError(
                    f"{config_path}:{line_number}: invalid reactant line"
                )
            path = (Path(config_path).parent / fields[1]).resolve()
            if path not in paths:
                paths.append(path)
    return paths


def config_reactant_uses(config_path):
    """Return reaction-specific uses of each variable reactant file."""
    config_path = Path(config_path)
    labels = {}
    uses = []
    with config_path.open(encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split("\t")
            label = fields[0].rstrip(":")
            if label.startswith("r") and label[1:].isdigit():
                if len(fields) != 2:
                    raise ConversionError(
                        f"{config_path}:{line_number}: invalid reactant line"
                    )
                labels[label] = (config_path.parent / fields[1]).resolve()
            elif label.startswith("R") and label[1:].isdigit():
                if len(fields) != 4:
                    raise ConversionError(
                        f"{config_path}:{line_number}: invalid reaction line"
                    )
                reaction_id = fields[1]
                reaction_smarts = fields[2]
                roles = fields[3].split(":", 1)[0].split("+")
                for position, role in enumerate(roles):
                    if role in labels:
                        uses.append(
                            (labels[role], reaction_id, reaction_smarts, position)
                        )
    return uses


def collect_reactant_uses(output_root):
    uses = {}
    for config_path in sorted(Path(output_root).glob("WXE*_gapars.new")):
        enumeration_id = config_path.name.split("_gapars", 1)[0]
        for reactant_path, reaction_id, smarts, position in config_reactant_uses(
            config_path
        ):
            key = (reaction_id, smarts, position)
            uses.setdefault(reactant_path, {}).setdefault(key, set()).add(
                enumeration_id
            )
    return uses


def standardize_parent(
    molecule, standardizer, metal_disconnector, reactant_template=None
):
    """Standardize and select the salt fragment matching the reaction role."""
    standardized = standardizer.standardize_mol(molecule)
    standardized = metal_disconnector.Disconnect(standardized)
    Chem.SanitizeMol(standardized)
    fragments = Chem.GetMolFrags(standardized, asMols=True, sanitizeFrags=True)
    matching = (
        [fragment for fragment in fragments if fragment.HasSubstructMatch(reactant_template)]
        if reactant_template is not None
        else []
    )
    if matching:
        parent = max(matching, key=lambda fragment: fragment.GetNumHeavyAtoms())
    elif len(fragments) > 1:
        parent, _ = standardizer.get_parent_mol(
            standardized, neutralize=False, check_exclusion=False
        )
    else:
        parent = standardized
    Chem.SanitizeMol(parent)
    return parent


def prepare_synthon_reaction(smarts, position, source):
    smarts = SYNTHON_SMARTS_OVERRIDES.get(smarts, smarts)
    reaction = AllChem.ReactionFromSmarts(smarts)
    if reaction is None or position >= reaction.GetNumReactantTemplates():
        raise ConversionError(f"Invalid reactant position for {source}")

    owners = {}
    for template_position in range(reaction.GetNumReactantTemplates()):
        template = reaction.GetReactantTemplate(template_position)
        for atom in template.GetAtoms():
            atom_map = atom.GetAtomMapNum()
            if atom_map:
                owners[atom_map] = template_position

    product_maps = {
        atom.GetAtomMapNum()
        for product_number in range(reaction.GetNumProductTemplates())
        for atom in reaction.GetProductTemplate(product_number).GetAtoms()
        if atom.GetAtomMapNum()
    }
    template = reaction.GetReactantTemplate(position)
    mapped_template_atoms = {
        atom.GetAtomMapNum(): atom.GetIdx()
        for atom in template.GetAtoms()
        if atom.GetAtomMapNum() in product_maps
    }
    leaving_atoms = tuple(
        atom.GetIdx()
        for atom in template.GetAtoms()
        if atom.GetAtomMapNum() not in product_maps
    )

    attachments = set()
    product_bonds = {}
    for product_number in range(reaction.GetNumProductTemplates()):
        product = reaction.GetProductTemplate(product_number)
        for bond in product.GetBonds():
            first_map = bond.GetBeginAtom().GetAtomMapNum()
            second_map = bond.GetEndAtom().GetAtomMapNum()
            if first_map and second_map:
                product_bonds[tuple(sorted((first_map, second_map)))] = bond.GetBondType()
            if first_map in mapped_template_atoms and owners.get(second_map) != position:
                attachments.add((mapped_template_atoms[first_map], str(bond.GetBondType())))
            if second_map in mapped_template_atoms and owners.get(first_map) != position:
                attachments.add((mapped_template_atoms[second_map], str(bond.GetBondType())))

    if not attachments:
        raise ConversionError(f"No product attachment found for {source}")
    bond_types = {
        "SINGLE": Chem.BondType.SINGLE,
        "DOUBLE": Chem.BondType.DOUBLE,
        "TRIPLE": Chem.BondType.TRIPLE,
        "AROMATIC": Chem.BondType.AROMATIC,
    }
    bond_changes = []
    for bond in template.GetBonds():
        first_map = bond.GetBeginAtom().GetAtomMapNum()
        second_map = bond.GetEndAtom().GetAtomMapNum()
        product_type = product_bonds.get(tuple(sorted((first_map, second_map))))
        if product_type is not None and product_type != bond.GetBondType():
            bond_changes.append(
                (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), product_type)
            )
    return {
        "reaction": reaction,
        "template": template,
        "leaving_atoms": leaving_atoms,
        "attachments": tuple(
            (atom_index, bond_types[bond_type])
            for atom_index, bond_type in sorted(attachments)
        ),
        "bond_changes": tuple(bond_changes),
    }


def reactant_synthons(molecule, prepared, source):
    matches = molecule.GetSubstructMatches(prepared["template"], uniquify=True)
    if not matches:
        raise ConversionError(f"Reactant does not match its reaction role: {source}")

    synthons = set()
    for match in matches:
        editable = Chem.RWMol(molecule)
        for first_template_atom, second_template_atom, bond_type in prepared[
            "bond_changes"
        ]:
            bond = editable.GetBondBetweenAtoms(
                match[first_template_atom], match[second_template_atom]
            )
            if bond is not None:
                # Product aromaticity can depend on a ring that is only formed
                # after this synthon is joined to another reactant.  Even when
                # the reactant bond is in a different, non-aromatic ring,
                # marking it aromatic can make the isolated synthon impossible
                # to kekulize.  Preserve every non-aromatic reactant bond.
                if bond_type == Chem.BondType.AROMATIC and not bond.GetIsAromatic():
                    continue
                bond.SetBondType(bond_type)
        for attachment_number, (template_atom, bond_type) in enumerate(
            prepared["attachments"], 1
        ):
            attachment_atom = editable.GetAtomWithIdx(match[template_atom])
            if attachment_atom.GetNumExplicitHs():
                attachment_atom.SetNumExplicitHs(
                    attachment_atom.GetNumExplicitHs() - 1
                )
            dummy = Chem.Atom(0)
            dummy.SetAtomMapNum(attachment_number)
            dummy_index = editable.AddAtom(dummy)
            # A bond to a dummy atom cannot be part of the product ring in an
            # isolated synthon.  Use a single attachment bond when the product
            # bond becomes aromatic after reactant assembly.
            attachment_bond_type = (
                Chem.BondType.SINGLE
                if bond_type == Chem.BondType.AROMATIC
                else bond_type
            )
            editable.AddBond(
                match[template_atom], dummy_index, attachment_bond_type
            )
        for atom_index in sorted(
            (match[index] for index in prepared["leaving_atoms"]), reverse=True
        ):
            editable.RemoveAtom(atom_index)
        synthon = editable.GetMol()
        try:
            Chem.SanitizeMol(synthon)
        except ValueError as exc:
            raise ConversionError(f"Could not sanitise synthon for {source}") from exc
        synthons.add(Chem.MolToSmiles(synthon, canonical=True))
    return sorted(synthons)


def write_reactant_index(output_root):
    """Write standardized reactants and their reaction-specific synthons."""
    global Chem, AllChem
    try:
        from chembl_structure_pipeline import standardizer
        from rdkit import Chem
        from rdkit.Chem import AllChem
        from rdkit.Chem.MolStandardize import rdMolStandardize
    except ImportError as exc:
        raise ConversionError(
            "WuXi synthon generation requires RDKit and chembl_structure_pipeline; "
            "run processing in my_rdkit_env"
        ) from exc

    output_root = Path(output_root).resolve()
    metal_disconnector = rdMolStandardize.MetalDisconnector()
    uses_by_file = collect_reactant_uses(output_root)

    if not uses_by_file:
        raise ConversionError(f"No WuXi enumeration files found in {output_root}")

    rows = []
    reaction_cache = {}
    molecule_cache = {}
    for reactant_path in sorted(uses_by_file):
        if not reactant_path.is_file():
            raise ConversionError(f"Reactant file was not found: {reactant_path}")
        try:
            relative_path = reactant_path.relative_to(output_root).as_posix()
        except ValueError as exc:
            raise ConversionError(
                f"Reactant file is outside the WuXi output directory: {reactant_path}"
            ) from exc

        library = reactant_path.name.split("_", 1)[0]
        if library not in {"WXVL", "WXCD", "WXDL"}:
            raise ConversionError(
                f"Could not identify WuXi library from reactant file: {reactant_path}"
            )
        is_core = str(library in {"WXCD", "WXDL"})

        with reactant_path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            fields = set(reader.fieldnames or ())
            if not {"smiles", "wxid"}.issubset(fields):
                raise ConversionError(
                    f"Expected smiles and wxid columns in {reactant_path}"
                )
            for line_number, row in enumerate(reader, 2):
                input_smiles = row["smiles"].strip()
                reactant_id = row["wxid"].strip()
                if not input_smiles or not reactant_id:
                    raise ConversionError(
                        f"{reactant_path}:{line_number}: blank smiles or wxid"
                    )
                input_molecule = Chem.MolFromSmiles(input_smiles)
                if input_molecule is None:
                    raise ConversionError(
                        f"{reactant_path}:{line_number}: invalid SMILES"
                    )
                for use, enumeration_set in sorted(uses_by_file[reactant_path].items()):
                    reaction_id, smarts, position = use
                    if use not in reaction_cache:
                        reaction_cache[use] = prepare_synthon_reaction(
                            smarts, position, f"{reaction_id} reactant {position}"
                        )
                    cache_key = (input_smiles, use)
                    cached = molecule_cache.get(cache_key)
                    if cached is None:
                        molecule = standardize_parent(
                            input_molecule,
                            standardizer,
                            metal_disconnector,
                            reaction_cache[use]["template"],
                        )
                        smiles = Chem.MolToSmiles(molecule, canonical=True)
                        molecule_cache[cache_key] = (smiles, molecule)
                    else:
                        smiles, molecule = cached
                    source = f"{reactant_path}:{line_number} ({reaction_id}, role {position})"
                    for synthon in reactant_synthons(
                        molecule, reaction_cache[use], source
                    ):
                        rows.append(
                            {
                                "smiles": smiles,
                                "synthon": synthon,
                                "reactant_id": reactant_id,
                                "reactant_file": relative_path,
                                "enumeration": json.dumps(
                                    sorted(enumeration_set), separators=(",", ":")
                                ),
                                "reaction_id": reaction_id,
                                "reactant_position": str(position),
                                "core": is_core,
                            }
                        )

    feature_indices = {}
    for row in rows:
        synthon = row["synthon"]
        if synthon not in feature_indices:
            feature_indices[synthon] = len(feature_indices)
        row["feature_index"] = str(feature_indices[synthon])

    index_path = output_root / "reactants.tsv"
    write_tsv(index_path, REACTANT_INDEX_COLUMNS, rows)
    LOG.info(
        "Wrote %d reaction-specific synthon rows (%d unique features) from %d reactant files",
        len(rows),
        len(feature_indices),
        len(uses_by_file),
    )
    return index_path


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
        total += product(reactant_sizes[bbid] for bbid in unique_ids)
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


def convert_part1(raw_root, output_root, registry_dir=None):
    raw_root = Path(raw_root).resolve()
    output_root = Path(output_root).resolve()
    part_dir = raw_root / "part1"
    reaction_csv = part_dir / "Reaction_template_part1.csv"
    if not reaction_csv.is_file():
        raise ConversionError(f"Reaction CSV was not found: {reaction_csv}")

    registry_dir = Path(registry_dir) if registry_dir is not None else output_root.parent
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


def convert_multistep_part(raw_root, output_root, part, registry_dir=None):
    raw_root = Path(raw_root).resolve()
    output_root = Path(output_root).resolve()
    library = PART_LIBRARIES[part]
    part_dir = raw_root / f"part{part}"
    core_csv = part_dir / f"part{part}_CORE.csv"
    reaction_csv = part_dir / "reaction_template2.csv"
    for path in (core_csv, reaction_csv):
        if not path.is_file():
            raise ConversionError(f"Required CSV was not found: {path}")

    registry_dir = Path(registry_dir) if registry_dir is not None else output_root.parent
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


def convert_part2(raw_root, output_root, registry_dir=None):
    return convert_multistep_part(
        raw_root, output_root, 2, registry_dir=registry_dir
    )


def convert_part3(raw_root, output_root, registry_dir=None):
    return convert_multistep_part(
        raw_root, output_root, 3, registry_dir=registry_dir
    )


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
