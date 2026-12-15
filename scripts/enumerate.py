#!/usr/bin/env python3
"""Enumerate products from a GApars-style reaction configuration."""

import argparse
import csv
import itertools
import logging
import math
import time
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
from rdkit.Chem import inchi


LOG = logging.getLogger("enumerate")


def clear_orphan_product_atom_maps(reaction, source):
    """Clear product map numbers that do not identify a reactant atom."""
    reactant_maps = {
        atom.GetAtomMapNum()
        for position in range(reaction.GetNumReactantTemplates())
        for atom in reaction.GetReactantTemplate(position).GetAtoms()
        if atom.GetAtomMapNum()
    }
    cleared = set()
    for position in range(reaction.GetNumProductTemplates()):
        for atom in reaction.GetProductTemplate(position).GetAtoms():
            atom_map = atom.GetAtomMapNum()
            if atom_map and atom_map not in reactant_maps:
                atom.SetAtomMapNum(0)
                cleared.add(atom_map)
    if cleared:
        LOG.info(
            "%s: treating product-only atom maps %s as newly created atoms",
            source,
            ",".join(map(str, sorted(cleared))),
        )
    return cleared


def parse_config(config_path):
    """Read reactant files, fixed reactants and reaction sequences."""
    reactant_files = {}
    fixed_smiles = {}
    sequences = []
    current_sequence = None

    with config_path.open(encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            line = raw_line.strip()
            if not line:
                continue

            if line.startswith("# Reaction Sequence"):
                sequence_number = line.split()[-1]
                current_sequence = {"name": f"RS#{sequence_number}", "steps": []}
                sequences.append(current_sequence)
                continue
            if line.startswith("#"):
                continue

            fields = line.split("\t")
            label = fields[0].rstrip(":")

            if label.startswith("r") and label[1:].isdigit():
                if len(fields) != 2:
                    raise ValueError(f"{config_path}:{line_number}: invalid reactant line")
                reactant_files[label] = (config_path.parent / fields[1]).resolve()
                continue

            if label.startswith("f") and label[1:].isdigit():
                if len(fields) != 2:
                    raise ValueError(f"{config_path}:{line_number}: invalid fixed line")
                fixed_smiles[label] = fields[1]
                continue

            if label.startswith("R") and label[1:].isdigit():
                if current_sequence is None or len(fields) != 4:
                    raise ValueError(f"{config_path}:{line_number}: invalid reaction line")
                reaction_name, reaction_smarts, schema = fields[1:]
                roles_text, product_label = schema.split(":", 1)
                roles = roles_text.split("+")
                reaction = AllChem.ReactionFromSmarts(reaction_smarts)
                if reaction is None:
                    raise ValueError(
                        f"{config_path}:{line_number}: invalid reaction SMARTS"
                    )
                clear_orphan_product_atom_maps(
                    reaction, f"{config_path}:{line_number} {reaction_name!r}"
                )
                if reaction.GetNumReactantTemplates() != len(roles):
                    raise ValueError(
                        f"{config_path}:{line_number}: SMARTS expects "
                        f"{reaction.GetNumReactantTemplates()} reactants but schema has "
                        f"{len(roles)}"
                    )
                current_sequence["steps"].append(
                    (reaction_name, reaction, roles, product_label)
                )
                continue

            raise ValueError(f"{config_path}:{line_number}: unrecognised line")

    if not reactant_files:
        raise ValueError(f"No reactants found in {config_path}")
    if not sequences or any(not sequence["steps"] for sequence in sequences):
        raise ValueError(f"No complete reaction sequences found in {config_path}")

    LOG.info(
        "Parsed %s: %d reactant files, %d fixed reactants, %d sequences",
        config_path,
        len(reactant_files),
        len(fixed_smiles),
        len(sequences),
    )
    return reactant_files, fixed_smiles, sequences


def load_reactants(label, path):
    """Load reactants from the converter's headered TSV format."""
    if not path.is_file():
        raise ValueError(f"Reactant file for {label} was not found: {path}")

    records = []
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"SMILES", "SMILES_synthon", "code"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing columns {', '.join(sorted(missing))}")

        for line_number, row in enumerate(reader, 2):
            synthon = row["SMILES_synthon"].strip()
            molecule = Chem.MolFromSmiles(synthon)
            if molecule is None:
                LOG.warning("Skipping invalid synthon at %s:%d", path, line_number)
                continue
            records.append(
                {
                    "smiles": row["SMILES"].strip(),
                    "synthon": synthon,
                    "code": row["code"].strip(),
                    "mol": molecule,
                }
            )

    if not records:
        raise ValueError(f"No valid reactants found in {path}")
    LOG.info("Loaded %s: %d valid reactants from %s", label, len(records), path)
    return records


def variable_roles(sequence):
    """Return unique r<n> roles in first-appearance order."""
    roles = []
    for _, _, step_roles, _ in sequence["steps"]:
        for role in step_roles:
            if role.startswith("r") and role not in roles:
                roles.append(role)
    return roles


def reactant_role_positions(sequence):
    """Return every r<n> position, including repeated roles."""
    return [
        role
        for _, _, step_roles, _ in sequence["steps"]
        for role in step_roles
        if role.startswith("r")
    ]


def run_sequence(sequence, selected, fixed_molecules):
    """Run one reaction cascade and return its final RDKit molecule."""
    products = {}
    final_product = None

    for reaction_name, reaction, roles, product_label in sequence["steps"]:
        inputs = []
        for role in roles:
            if role.startswith("r"):
                inputs.append(selected[role]["mol"])
            elif role.startswith("f"):
                inputs.append(fixed_molecules[role])
            elif role.startswith("p"):
                inputs.append(products[role])
            else:
                raise ValueError(f"Unknown role {role!r} in {reaction_name}")

        try:
            outcomes = reaction.RunReactants(tuple(inputs))
        except Exception as exc:
            LOG.debug("Reaction %s failed: %s", reaction_name, exc)
            return None
        if not outcomes or not outcomes[0]:
            return None
        final_product = outcomes[0][0]
        try:
            Chem.SanitizeMol(final_product)
        except Exception:
            return None
        products[product_label] = final_product

    return final_product


def property_probability(molecule):
    """Original GApars molecular-property acceptance score."""
    limits = {
        "mw": (Descriptors.MolWt(molecule), 500.0),
        "logp": (Descriptors.MolLogP(molecule), 5.0),
        "hba": (rdMolDescriptors.CalcNumLipinskiHBA(molecule), 10.0),
        "hbd": (rdMolDescriptors.CalcNumLipinskiHBD(molecule), 5.0),
    }
    probability = 1.0
    for value, limit in limits.values():
        threshold = 0.8 * limit
        if value > threshold:
            probability *= threshold / value
    return probability


def enumerate_products(
    config_path,
    output_path,
    max_products=10000,
    sampling_cutoff=0.5,
    log_every=1000,
):
    """Enumerate valid unique products and write them as TSV."""
    config_path = Path(config_path).resolve()
    output_path = Path(output_path).resolve()
    reactant_files, fixed_smiles, sequences = parse_config(config_path)

    reactants = {
        label: load_reactants(label, path) for label, path in reactant_files.items()
    }
    fixed_molecules = {}
    for label, smiles in fixed_smiles.items():
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            raise ValueError(f"Invalid fixed reactant {label}: {smiles!r}")
        fixed_molecules[label] = molecule

    total_combinations = 0
    for sequence in sequences:
        roles = variable_roles(sequence)
        missing = [role for role in roles if role not in reactants]
        if missing:
            raise ValueError(f"Undefined reactants: {', '.join(missing)}")
        count = math.prod(len(reactants[role]) for role in roles)
        total_combinations += count
        LOG.info("%s: %d combinations from roles %s", sequence["name"], count, roles)

    LOG.info("Starting enumeration of %d total combinations", total_combinations)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    attempted = 0
    reaction_failures = 0
    property_rejections = 0
    duplicates = 0
    written = 0
    seen_keys = set()

    with output_path.open("w", encoding="utf-8", newline="") as output:
        output.write("SMILES\tInChIKey\treaction_sequence\treactant_codes\n")

        stop = False
        for sequence in sequences:
            roles = variable_roles(sequence)
            role_positions = reactant_role_positions(sequence)
            pools = [reactants[role] for role in roles]

            for combination in itertools.product(*pools):
                attempted += 1
                if log_every and attempted % log_every == 0:
                    LOG.info("Attempted %d; wrote %d products", attempted, written)
                selected = dict(zip(roles, combination))
                product = run_sequence(sequence, selected, fixed_molecules)
                if product is None:
                    reaction_failures += 1
                    continue
                if property_probability(product) < sampling_cutoff:
                    property_rejections += 1
                    continue

                smiles = Chem.MolToSmiles(product, canonical=True)
                inchi_key = inchi.MolToInchiKey(product)
                if not inchi_key or inchi_key in seen_keys:
                    duplicates += 1
                    continue
                seen_keys.add(inchi_key)

                codes = "+".join(selected[role]["code"] for role in role_positions)
                output.write(
                    f"{smiles}\t{inchi_key}\t{sequence['name']}\t{codes}\n"
                )
                written += 1

                if max_products and written >= max_products:
                    stop = True
                    break
            if stop:
                break

    elapsed = time.monotonic() - started
    LOG.info(
        "Finished in %.2fs: attempted=%d written=%d reaction_failures=%d "
        "property_rejections=%d duplicates=%d",
        elapsed,
        attempted,
        written,
        reaction_failures,
        property_rejections,
        duplicates,
    )
    return {
        "attempted": attempted,
        "written": written,
        "reaction_failures": reaction_failures,
        "property_rejections": property_rejections,
        "duplicates": duplicates,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="GApars .new configuration file")
    parser.add_argument("--out", type=Path, help="Output TSV file")
    parser.add_argument("--max-products", type=int, default=10000)
    parser.add_argument("--sampling-cutoff", type=float, default=0.5)
    parser.add_argument("--log-every", type=int, default=1000)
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
    if args.max_products < 0:
        parser.error("--max-products cannot be negative; use 0 for unlimited")
    if not 0.0 <= args.sampling_cutoff <= 1.0:
        parser.error("--sampling-cutoff must be between 0 and 1")

    output_path = args.out
    if output_path is None:
        output_path = args.config.with_name(f"{args.config.stem}.enumerated.smi")

    try:
        enumerate_products(
            args.config,
            output_path,
            max_products=args.max_products,
            sampling_cutoff=args.sampling_cutoff,
            log_every=args.log_every,
        )
    except (OSError, ValueError) as exc:
        LOG.error("%s", exc)
        raise SystemExit(1) from exc

    print(output_path.resolve())


if __name__ == "__main__":
    main()
