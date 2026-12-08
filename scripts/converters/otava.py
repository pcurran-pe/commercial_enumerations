#!/usr/bin/env python3
"""Convert one OTAVA enumeration directory into ChemSailor input files."""

import argparse
from pathlib import Path

from utils import ConversionError, checked_tsv_value, read_sdf_properties


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SMI_HEADER = "SMILES\tiky\tcode\tSMILES_synthon\n"


def reaction_path(input_dir):
    reaction_file = input_dir / "reactions.txt"
    if not reaction_file.is_file():
        reaction_file = input_dir / "reaction.txt"
    if not reaction_file.is_file():
        raise ConversionError("reactions.txt was not found")
    return reaction_file


def read_reaction(input_dir):
    """Return the supplied enumeration/reaction name and reaction SMARTS."""
    reaction_file = reaction_path(input_dir)

    lines = [
        line.strip()
        for line in reaction_file.read_text(encoding="utf-8-sig").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if len(lines) != 1:
        raise ConversionError(
            f"Expected one reaction in {reaction_file}, found {len(lines)}"
        )

    fields = lines[0].split("\t", 1)
    if len(fields) != 2:
        raise ConversionError(
            f"Expected '<enumid><tab><SMARTS>' in {reaction_file}"
        )
    return fields[0].strip(), fields[1].strip()


def read_reactants(input_dir, enum_id):
    """Return the ordered SDF paths for the enumeration."""
    reactants_file = input_dir / "reactants.txt"
    if not reactants_file.is_file():
        raise ConversionError("reactants.txt was not found")

    lines = [
        line.strip()
        for line in reactants_file.read_text(encoding="utf-8-sig").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if len(lines) != 1:
        raise ConversionError(
            f"Expected one row in {reactants_file}, found {len(lines)}"
        )

    fields = [field.strip() for field in lines[0].split(";")]
    if len(fields) < 2 or any(not field for field in fields):
        raise ConversionError(
            f"Expected '<enumid>;<sdf>;<sdf>...' in {reactants_file}"
        )
    if fields[0] != enum_id:
        raise ConversionError(
            f"Reaction ID {enum_id!r} does not match reactants ID {fields[0]!r}"
        )

    paths = []
    for value in fields[1:]:
        path = Path(value)
        if not path.is_absolute():
            path = input_dir / path
        path = path.resolve()
        if not path.is_file():
            raise ConversionError(f"SDF file was not found: {path}")
        paths.append(path)
    return paths


def read_sdf(path):
    """Read SMILES, code and SMILES_synthon without parsing mol blocks."""
    properties = read_sdf_properties(path, ("smiles", "code", "smiles_synthon"))
    return [
        (record["smiles"], record["code"], record["smiles_synthon"])
        for record in properties
    ]


def make_inchi_key(smiles, source):
    try:
        from rdkit import Chem
        from rdkit.Chem import inchi
    except ImportError as exc:
        raise ConversionError(
            "RDKit is required to generate InChIKeys. Use a Python environment "
            "with RDKit installed."
        ) from exc

    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ConversionError(f"Invalid SMILES in {source}: {smiles!r}")
    key = inchi.MolToInchiKey(molecule)
    if not key:
        raise ConversionError(f"Could not generate an InChIKey for {smiles!r}")
    return key


def write_smi(path, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        output.write(SMI_HEADER)
        for smiles, code, synthon in rows:
            values = (smiles, make_inchi_key(smiles, path.name), code, synthon)
            output.write(
                "\t".join(checked_tsv_value(value, path.name) for value in values)
                + "\n"
            )


def convert(input_dir, output_dir, definition_name=None):
    input_dir = Path(input_dir).resolve()
    output_dir = Path(output_dir).resolve()
    if not input_dir.is_dir():
        raise ConversionError(f"Input directory was not found: {input_dir}")

    enum_id, reaction_smarts = read_reaction(input_dir)
    sdf_sequence = read_reactants(input_dir, enum_id)

    # Keep unique files in first-appearance order. Repeated files reuse a label.
    unique_sdfs = []
    for sdf_path in sdf_sequence:
        if sdf_path not in unique_sdfs:
            unique_sdfs.append(sdf_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    reactants_dir = output_dir / "reactants"
    labels = {}
    reactant_lines = []
    fixed_lines = []
    written = []
    reactant_sdfs = []
    fixed_sdfs = []

    for sdf_path in unique_sdfs:
        rows = read_sdf(sdf_path)
        if len(rows) == 1:
            fixed_sdfs.append(sdf_path)
            label = f"f{fixed_sdfs.index(sdf_path) + 1}"
            fixed_lines.append(f"{label}:\t{rows[0][0]}")
        else:
            reactant_sdfs.append(sdf_path)
            label = f"r{reactant_sdfs.index(sdf_path) + 1}"
            smi_name = f"{sdf_path.stem}.smi"
            smi_path = reactants_dir / smi_name
            reactants_dir.mkdir(parents=True, exist_ok=True)
            write_smi(smi_path, rows)
            reactant_lines.append(f"{label}:\treactants/{smi_name}")
            written.append(smi_path)
        labels[sdf_path] = label

    roles = "+".join(labels[sdf_path] for sdf_path in sdf_sequence)
    config = ["# Reactant", *reactant_lines, "", "# Fixed", *fixed_lines]
    config += [
        "",
        "# Reaction Sequence 1",
        f"R1:\t{enum_id}\t{reaction_smarts}\t{roles}:p1",
        "",
    ]

    if definition_name is None:
        definition_name = f"{enum_id}_gapars.new"
    if Path(definition_name).name != definition_name:
        raise ConversionError("--definition-name must be a filename, not a path")

    config_path = output_dir / definition_name
    config_path.write_text("\n".join(config), encoding="utf-8", newline="")
    written.append(config_path)
    return tuple(written)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    parser.add_argument(
        "--outdir",
        type=Path,
        help="Output directory (default: data/enumerations/otava)",
    )
    parser.add_argument(
        "--definition-name",
        help="Override the default <enumid>_gapars.new config filename",
    )
    args = parser.parse_args()

    try:
        output_dir = args.outdir
        if output_dir is None:
            output_dir = PROJECT_ROOT / "data" / "enumerations" / "otava"
        written = convert(args.input_dir, output_dir, args.definition_name)
    except ConversionError as exc:
        parser.error(str(exc))

    for path in written:
        print(path)


if __name__ == "__main__":
    main()
