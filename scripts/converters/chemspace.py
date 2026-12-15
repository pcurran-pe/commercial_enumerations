#!/usr/bin/env python3
"""Convert a Chemspace Freedom synthon archive into enumeration inputs."""

import argparse
import csv
import io
import json
import logging
import multiprocessing
import re
import zipfile
from collections import defaultdict
from pathlib import Path

from utils import (
    MANIFEST_COLUMNS,
    REACTION_COLUMNS,
    REACTANT_INDEX_COLUMNS,
    ConversionError,
    checked_tsv_value,
    read_tsv,
    repository_path,
    standard_form,
    write_tsv,
)


LOG = logging.getLogger("chemspace_converter")
REACTION_SUFFIX = "_reactions_SMARTS.txt"
SYNTHON_SUFFIX = "_synthons.txt"
REACTION_HEADER = ("reaction_id", "components", "Reaction", "Product",
                   "R1", "R2", "R3", "R4")
SYNTHON_HEADER = ("SMILES", "synton_id", "synton#", "reaction_id")
SOURCE_ID = re.compile(r"^[A-Za-z0-9_-]+$")
LIBRARY = "Freedom_5_2026-01"
FILE_PREFIX = "CSF5"


def archive_member(archive, suffix):
    matches = [name for name in archive.namelist() if name.endswith(suffix)]
    if len(matches) != 1:
        raise ConversionError(
            "Expected one *%s member, found %d" % (suffix, len(matches))
        )
    return matches[0]


def text_member(archive, member):
    return io.TextIOWrapper(archive.open(member), encoding="utf-8-sig", newline="")


def placeholder_counts(value):
    return value.count("[U]"), value.count("[Np]")


def enumeration_id(source_reaction_id):
    return "CSE_%s" % source_reaction_id


def reaction_id(source_reaction_id):
    return "CSRXN%s" % source_reaction_id


def role_filename(source_reaction_id, role):
    return "%s_%s_R%d.smi" % (FILE_PREFIX, source_reaction_id, role)


def read_reactions(archive_path):
    """Read and validate the reaction table in source order."""
    try:
        from rdkit.Chem import AllChem
    except ImportError as exc:
        raise ConversionError("RDKit is required for Chemspace conversion") from exc

    rows = []
    seen_ids = set()
    with zipfile.ZipFile(archive_path) as archive:
        member = archive_member(archive, REACTION_SUFFIX)
        with text_member(archive, member) as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            if tuple(reader.fieldnames or ()) != REACTION_HEADER:
                raise ConversionError("Unexpected reaction header in %s" % member)
            for line_number, row in enumerate(reader, 2):
                values = {name: (row[name] or "").strip() for name in REACTION_HEADER}
                source_id = values["reaction_id"]
                if not source_id or not SOURCE_ID.match(source_id):
                    raise ConversionError(
                        "%s:%d: invalid reaction_id %r" %
                        (member, line_number, source_id)
                    )
                if source_id in seen_ids:
                    raise ConversionError("%s:%d: duplicate reaction_id %s" %
                                          (member, line_number, source_id))
                seen_ids.add(source_id)
                try:
                    components = int(values["components"])
                except ValueError as exc:
                    raise ConversionError("%s:%d: invalid components" %
                                          (member, line_number)) from exc
                if components not in (2, 3):
                    raise ConversionError("%s:%d: expected 2 or 3 components" %
                                          (member, line_number))
                roles = [values["R%d" % number] for number in range(1, 5)]
                if any(not value or value == "-" for value in roles[:components]):
                    raise ConversionError("%s:%d: missing reactant role" %
                                          (member, line_number))
                if any(value != "-" for value in roles[components:]):
                    raise ConversionError("%s:%d: unexpected extra reactant role" %
                                          (member, line_number))
                reaction = AllChem.ReactionFromSmarts(values["Reaction"])
                if reaction is None or reaction.GetNumReactantTemplates() != components:
                    raise ConversionError("%s:%d: invalid reaction SMARTS" %
                                          (member, line_number))
                values["components"] = components
                values["roles"] = tuple(roles[:components])
                rows.append(values)
    if not rows:
        raise ConversionError("No Chemspace reactions found in %s" % archive_path)
    return rows


def iter_synthons(archive_path):
    """Stream the source synthon table without extracting the archive."""
    with zipfile.ZipFile(archive_path) as archive:
        member = archive_member(archive, SYNTHON_SUFFIX)
        with text_member(archive, member) as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            if tuple(reader.fieldnames or ()) != SYNTHON_HEADER:
                raise ConversionError("Unexpected synthon header in %s" % member)
            for line_number, row in enumerate(reader, 2):
                yield line_number, {
                    name: (row[name] or "").strip() for name in SYNTHON_HEADER
                }


def inspect_synthons(archive_path, reactions):
    """Validate groups and collect unique chemistry for cached conversion."""
    reaction_lookup = {row["reaction_id"]: row for row in reactions}
    expected_groups = {
        (row["reaction_id"], role)
        for row in reactions
        for role in range(1, row["components"] + 1)
    }
    counts = defaultdict(int)
    unique_smiles = set()
    completed_groups = set()
    current_group = None
    current_ids = set()

    for line_number, row in iter_synthons(archive_path):
        source_id = row["reaction_id"]
        if source_id not in reaction_lookup:
            raise ConversionError("Synthon row %d references unknown reaction %s" %
                                  (line_number, source_id))
        try:
            role = int(row["synton#"])
        except ValueError as exc:
            raise ConversionError("Synthon row %d has invalid synton#" %
                                  line_number) from exc
        reaction = reaction_lookup[source_id]
        if role < 1 or role > reaction["components"]:
            raise ConversionError("Synthon row %d has invalid role %d for %s" %
                                  (line_number, role, source_id))
        group = (source_id, role)
        if group != current_group:
            if group in completed_groups:
                raise ConversionError("Synthon group %s/R%d is not contiguous" % group)
            if current_group is not None:
                completed_groups.add(current_group)
            current_group = group
            current_ids = set()

        synthon_id = row["synton_id"]
        smiles = row["SMILES"]
        if not synthon_id or not smiles:
            raise ConversionError("Synthon row %d has a blank ID or SMILES" % line_number)
        if synthon_id in current_ids:
            raise ConversionError("Duplicate synthon ID %s in %s/R%d" %
                                  (synthon_id, source_id, role))
        current_ids.add(synthon_id)
        expected_placeholders = placeholder_counts(reaction["roles"][role - 1])
        if placeholder_counts(smiles) != expected_placeholders:
            raise ConversionError(
                "Synthon row %d placeholder signature does not match %s R%d" %
                (line_number, source_id, role)
            )
        counts[group] += 1
        unique_smiles.add(smiles)

    if current_group is not None:
        completed_groups.add(current_group)
    missing = expected_groups - set(counts)
    unexpected = set(counts) - expected_groups
    if missing or unexpected:
        raise ConversionError(
            "Chemspace synthon groups do not match reactions; missing=%s unexpected=%s" %
            (sorted(missing), sorted(unexpected))
        )
    return counts, unique_smiles


def convert_synthon_smiles(raw_smiles):
    """Return reaction SMILES, parent SMILES, InChIKey and mapped synthon."""
    try:
        from rdkit import Chem
        from rdkit.Chem import inchi
    except ImportError as exc:
        raise ConversionError("RDKit is required for Chemspace conversion") from exc

    molecule = Chem.MolFromSmiles(raw_smiles)
    if molecule is None:
        raise ConversionError("Invalid Chemspace synthon SMILES: %s" % raw_smiles)
    fragments = Chem.GetMolFrags(molecule, asMols=True, sanitizeFrags=True)
    placeholder_numbers = {92, 93}
    candidates = [
        fragment for fragment in fragments
        if any(atom.GetAtomicNum() in placeholder_numbers for atom in fragment.GetAtoms())
    ]
    if not candidates:
        raise ConversionError("Synthon has no [U] or [Np] attachment: %s" % raw_smiles)
    main = max(
        candidates,
        key=lambda fragment: sum(
            atom.GetAtomicNum() not in placeholder_numbers
            for atom in fragment.GetAtoms()
        ),
    )
    source_components = [
        component for component in raw_smiles.split(".")
        if "[U]" in component or "[Np]" in component
    ]
    if len(source_components) != 1:
        raise ConversionError(
            "Expected one placeholder-bearing component in %s" % raw_smiles
        )
    # Preserve the vendor syntax for enumeration. Canonicalising metal-bound
    # synthons makes ordinary attachment carbons appear as radicals.
    reaction_smiles = source_components[0]

    present = {
        atom.GetAtomicNum() for atom in main.GetAtoms()
        if atom.GetAtomicNum() in placeholder_numbers
    }
    map_by_element = {92: 1, 93: 2} if len(present) == 2 else {
        next(iter(present)): 1
    }
    mapped_editable = Chem.RWMol(main)
    for atom in mapped_editable.GetAtoms():
        if atom.GetAtomicNum() in placeholder_numbers:
            element = atom.GetAtomicNum()
            atom.SetAtomicNum(0)
            atom.SetIsotope(0)
            atom.SetFormalCharge(0)
            atom.SetAtomMapNum(map_by_element[element])
    mapped = mapped_editable.GetMol()
    Chem.SanitizeMol(mapped)
    synthon = Chem.MolToSmiles(mapped, canonical=True)

    parent_editable = Chem.RWMol(main)
    attachment_indices = sorted(
        (atom.GetIdx() for atom in parent_editable.GetAtoms()
         if atom.GetAtomicNum() in placeholder_numbers),
        reverse=True,
    )
    for atom_index in attachment_indices:
        attachment = parent_editable.GetAtomWithIdx(atom_index)
        bonds = list(attachment.GetBonds())
        if len(bonds) != 1:
            raise ConversionError("Attachment atom must have one bond in %s" % raw_smiles)
        bond = bonds[0]
        neighbour = bond.GetOtherAtom(attachment)
        if bond.GetBondType() in (Chem.BondType.DOUBLE, Chem.BondType.TRIPLE):
            # H cannot cap a multiple-bond attachment. A terminal carbon keeps
            # the attachment bond order and yields a stable surrogate parent.
            attachment.SetAtomicNum(6)
            attachment.SetIsotope(0)
            attachment.SetFormalCharge(0)
            attachment.SetAtomMapNum(0)
            attachment.SetNoImplicit(False)
            continue
        if neighbour.GetIsAromatic() and neighbour.GetAtomicNum() == 7:
            neighbour.SetNumExplicitHs(neighbour.GetNumExplicitHs() + 1)
            neighbour.SetNoImplicit(True)
        parent_editable.RemoveAtom(atom_index)
    parent = parent_editable.GetMol()
    try:
        Chem.SanitizeMol(parent)
    except (ValueError, RuntimeError) as exc:
        raise ConversionError(
            "Could not make a parent surrogate for %s: %s" % (raw_smiles, exc)
        ) from exc
    parent_smiles = Chem.MolToSmiles(parent, canonical=True)
    inchikey = inchi.MolToInchiKey(parent)
    if not parent_smiles or not inchikey:
        raise ConversionError("Could not generate parent identifiers for %s" % raw_smiles)
    return raw_smiles, reaction_smiles, parent_smiles, inchikey, synthon


def convert_unique_synthons(unique_smiles, workers=None):
    values = sorted(unique_smiles)
    worker_count = workers or max(1, (multiprocessing.cpu_count() or 1) - 1)
    if worker_count < 1:
        raise ConversionError("Chemspace workers must be at least 1")
    if worker_count == 1:
        converted = map(convert_synthon_smiles, values)
        return {row[0]: row[1:] for row in converted}
    with multiprocessing.Pool(processes=worker_count) as pool:
        converted = pool.imap(convert_synthon_smiles, values, chunksize=500)
        return {row[0]: row[1:] for row in converted}


def write_reactants(archive_path, output_root, conversions):
    """Write role files and the provider-level reaction-specific index."""
    output_root = Path(output_root)
    reactants_dir = output_root / "reactants"
    reactants_dir.mkdir(parents=True, exist_ok=True)
    for path in reactants_dir.glob(FILE_PREFIX + "_*.smi"):
        path.unlink()

    index_path = output_root / "reactants.tsv"
    feature_indices = {}
    current_group = None
    role_handle = None
    role_writer = None
    written = [index_path]
    row_count = 0

    with index_path.open("w", encoding="utf-8", newline="") as index_handle:
        index_writer = csv.DictWriter(
            index_handle,
            fieldnames=REACTANT_INDEX_COLUMNS,
            delimiter="\t",
            lineterminator="\n",
            quoting=csv.QUOTE_NONE,
            quotechar=None,
        )
        index_writer.writeheader()
        try:
            for _, row in iter_synthons(archive_path):
                row_count += 1
                source_id = row["reaction_id"]
                role = int(row["synton#"])
                group = (source_id, role)
                if group != current_group:
                    if role_handle is not None:
                        role_handle.close()
                    role_path = reactants_dir / role_filename(source_id, role)
                    role_handle = role_path.open("w", encoding="utf-8", newline="")
                    role_writer = csv.writer(
                        role_handle, delimiter="\t", lineterminator="\n",
                        quoting=csv.QUOTE_NONE, quotechar=None,
                    )
                    role_writer.writerow(("smiles", "inchikey", "synton_id"))
                    written.append(role_path)
                    current_group = group

                reaction_smiles, parent_smiles, inchikey, synthon = conversions[
                    row["SMILES"]
                ]
                role_writer.writerow((reaction_smiles, inchikey, row["synton_id"]))
                if synthon not in feature_indices:
                    feature_indices[synthon] = len(feature_indices)
                relative_path = "reactants/%s" % role_filename(source_id, role)
                index_writer.writerow({
                    "smiles": checked_tsv_value(parent_smiles, "Chemspace parent"),
                    "synthon": checked_tsv_value(synthon, "Chemspace synthon"),
                    "feature_index": str(feature_indices[synthon]),
                    "reactant_id": checked_tsv_value(row["synton_id"], "synton_id"),
                    "reactant_file": relative_path,
                    "enumeration": json.dumps(
                        [enumeration_id(source_id)], separators=(",", ":")
                    ),
                    "reaction_id": reaction_id(source_id),
                    "reactant_position": str(role - 1),
                    "core": "False",
                })
        finally:
            if role_handle is not None:
                role_handle.close()

    LOG.info(
        "Wrote %d reaction-specific rows with %d unique synthon features",
        row_count,
        len(feature_indices),
    )
    return tuple(written), len(feature_indices)


def write_configs(output_root, reactions, counts):
    output_root = Path(output_root)
    for path in output_root.glob("CSE_*_gapars.new"):
        path.unlink()
    written = []
    sizes = {}
    for reaction in reactions:
        source_id = reaction["reaction_id"]
        enum_id = enumeration_id(source_id)
        roles = ["r%d" % number for number in range(1, reaction["components"] + 1)]
        lines = ["# Reactant"]
        lines.extend(
            "%s:\treactants/%s" % (role, role_filename(source_id, number))
            for number, role in enumerate(roles, 1)
        )
        lines.extend([
            "", "# Fixed", "", "# Reaction Sequence 1",
            "R1:\t%s\t%s\t%s:p1" % (
                reaction_id(source_id), reaction["Reaction"], "+".join(roles)
            ),
            "",
        ])
        config_path = output_root / (enum_id + "_gapars.new")
        config_path.write_text("\n".join(lines), encoding="utf-8", newline="")
        size = 1
        for role in range(1, reaction["components"] + 1):
            size *= counts[(source_id, role)]
        sizes[source_id] = size
        written.append(config_path)
    return tuple(written), sizes


def update_registries(output_root, reactions, sizes, registry_dir=None):
    registry_dir = (
        Path(registry_dir) if registry_dir is not None else Path(output_root).parent
    )
    reactions_path = registry_dir / "reactions.tsv"
    reaction_rows = read_tsv(reactions_path, REACTION_COLUMNS)
    reaction_rows = [
        row for row in reaction_rows if not row["reaction_id"].startswith("CSRXN")
    ]
    reaction_rows.extend({
        "reaction_id": reaction_id(row["reaction_id"]),
        "reaction_smarts": row["Reaction"],
    } for row in reactions)
    reaction_rows.sort(key=lambda row: row["reaction_id"])
    write_tsv(reactions_path, REACTION_COLUMNS, reaction_rows)

    manifest_path = registry_dir / "manifest.tsv"
    manifest_rows = read_tsv(manifest_path, MANIFEST_COLUMNS)
    manifest_rows = [row for row in manifest_rows if row["provider"] != "chemspace"]
    for row in reactions:
        source_id = row["reaction_id"]
        config_path = Path(output_root) / (enumeration_id(source_id) + "_gapars.new")
        manifest_rows.append({
            "enumeration_id": enumeration_id(source_id),
            "provider": "chemspace",
            "library": LIBRARY,
            "reaction_ids": json.dumps([[reaction_id(source_id)]], separators=(",", ":")),
            "reaction_smarts": row["Reaction"],
            "sequence_count": "1",
            "enumeration_size": standard_form(sizes[source_id]),
            "config_path": repository_path(config_path),
        })
    manifest_rows.sort(key=lambda row: row["enumeration_id"])
    write_tsv(manifest_path, MANIFEST_COLUMNS, manifest_rows)
    return manifest_path, reactions_path


def convert(archive_path, output_root, workers=None, registry_dir=None):
    archive_path = Path(archive_path).resolve()
    output_root = Path(output_root).resolve()
    if not archive_path.is_file():
        raise ConversionError("Chemspace archive not found: %s" % archive_path)
    output_root.mkdir(parents=True, exist_ok=True)

    reactions = read_reactions(archive_path)
    counts, unique_smiles = inspect_synthons(archive_path, reactions)
    LOG.info(
        "Read %d reactions, %d role groups and %d unique synthon structures",
        len(reactions), len(counts), len(unique_smiles),
    )
    conversions = convert_unique_synthons(unique_smiles, workers)
    reactant_paths, feature_count = write_reactants(
        archive_path, output_root, conversions
    )
    config_paths, sizes = write_configs(output_root, reactions, counts)
    manifest_path, reactions_path = update_registries(
        output_root, reactions, sizes, registry_dir=registry_dir
    )
    LOG.info(
        "Converted Chemspace %s: %d enumerations, %d unique features",
        LIBRARY, len(reactions), feature_count,
    )
    return reactant_paths + config_paths + (manifest_path, reactions_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level))
    try:
        convert(args.archive, args.outdir, args.workers)
    except (ConversionError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
