#!/usr/bin/env python3
"""Generate plausible central-core and balanced-coupling decompositions."""

import argparse
import csv
import io
from itertools import combinations
from pathlib import Path

from PIL import Image
from rdkit import Chem, RDLogger
from rdkit.Chem import BRICS, Descriptors, Lipinski, rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D


COLOURS = [
    (0.35, 0.60, 0.92),
    (0.95, 0.62, 0.22),
    (0.64, 0.45, 0.82),
    (0.30, 0.72, 0.64),
    (0.90, 0.45, 0.52),
]
CORE_COLOUR = (0.25, 0.70, 0.43)
CUT_COLOUR = (0.88, 0.18, 0.18)
MAX_CORE_RESULTS = 3
MAX_COUPLING_RESULTS = 3
CORE_SCORE_WINDOW = 0.75
COUPLING_SCORE_WINDOW = 0.50
DEFAULT_REACTANTS = (
    Path(__file__).resolve().parents[2]
    / "data/enumerations/wuxi/reactants.tsv"
)
PROPERTY_NAMES = (
    "heavy_atoms",
    "mol_wt",
    "rings",
    "hetero_atoms",
    "rotatable_bonds",
)


def percentile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def molecule_properties(molecule):
    return {
        "heavy_atoms": float(molecule.GetNumHeavyAtoms()),
        "mol_wt": Descriptors.MolWt(molecule),
        "rings": float(Lipinski.RingCount(molecule)),
        "hetero_atoms": float(Lipinski.NumHeteroatoms(molecule)),
        "rotatable_bonds": float(Lipinski.NumRotatableBonds(molecule)),
    }


def component_properties(molecule, atoms):
    atoms = set(atoms)
    selected = [molecule.GetAtomWithIdx(index) for index in atoms]
    molecular_weight = sum(
        atom.GetMass() + 1.008 * atom.GetTotalNumHs() for atom in selected
    )
    rings = sum(
        set(ring).issubset(atoms) for ring in molecule.GetRingInfo().AtomRings()
    )
    rotatable = sum(
        bond.GetBondType() == Chem.BondType.SINGLE
        and not bond.IsInRing()
        and bond.GetBeginAtomIdx() in atoms
        and bond.GetEndAtomIdx() in atoms
        and bond.GetBeginAtom().GetAtomicNum() > 1
        and bond.GetEndAtom().GetAtomicNum() > 1
        for bond in molecule.GetBonds()
    )
    return {
        "heavy_atoms": float(sum(atom.GetAtomicNum() > 1 for atom in selected)),
        "mol_wt": molecular_weight,
        "rings": float(rings),
        "hetero_atoms": float(
            sum(atom.GetAtomicNum() not in (1, 6) for atom in selected)
        ),
        "rotatable_bonds": float(rotatable),
    }


def load_property_profiles(path):
    """Profile actual fixed cores and building blocks in reactants.tsv."""
    values = {"core": {name: [] for name in PROPERTY_NAMES},
              "building_block": {name: [] for name in PROPERTY_NAMES}}
    seen = set()
    RDLogger.DisableLog("rdApp.warning")
    try:
        with path.open(encoding="utf-8") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            required = {"smiles", "reactant_file"}
            if not reader.fieldnames or not required.issubset(reader.fieldnames):
                raise ValueError(f"{path}: expected columns: smiles, reactant_file")
            for row in reader:
                key = (
                    row["reactant_file"],
                    row.get("reactant_id", ""),
                    row["smiles"],
                )
                if key in seen:
                    continue
                seen.add(key)
                molecule = Chem.MolFromSmiles(row["smiles"])
                if molecule is None:
                    continue
                role = "core" if "_CORE_" in row["reactant_file"] else "building_block"
                properties = molecule_properties(molecule)
                for name, value in properties.items():
                    values[role][name].append(value)
    finally:
        RDLogger.EnableLog("rdApp.warning")

    profiles = {}
    for role, role_values in values.items():
        count = len(role_values["heavy_atoms"])
        if not count:
            raise ValueError(f"{path}: no {role} records found")
        profiles[role] = {"count": count, "properties": {}}
        for name, property_values in role_values.items():
            profiles[role]["properties"][name] = {
                "min": min(property_values),
                "p01": percentile(property_values, 0.01),
                "p05": percentile(property_values, 0.05),
                "median": percentile(property_values, 0.50),
                "p95": percentile(property_values, 0.95),
                "p99": percentile(property_values, 0.99),
                "max": max(property_values),
            }
    return profiles


def properties_fit(properties, profile):
    """Return a [0, 1] likeness score, rejecting unrealistic size extremes."""
    ranges = profile["properties"]
    if not (
        ranges["heavy_atoms"]["p01"] <= properties["heavy_atoms"] <= ranges["heavy_atoms"]["p99"]
        and ranges["mol_wt"]["p01"] <= properties["mol_wt"] <= ranges["mol_wt"]["p99"]
    ):
        return None
    scores = []
    for name, value in properties.items():
        limits = ranges[name]
        span = max(limits["p99"] - limits["p01"], 1.0)
        distance = abs(value - limits["median"]) / span
        scores.append(max(0.0, 1.0 - distance))
    return sum(scores) / len(scores)


def component_fit(molecule, atoms, profile):
    return properties_fit(component_properties(molecule, atoms), profile)


def write_property_profiles(profiles, path):
    with path.open("w", encoding="utf-8", newline="") as handle:
        columns = ("role", "count", "property", "p01", "p05", "median", "p95", "p99")
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for role, profile in profiles.items():
            for name, values in profile["properties"].items():
                writer.writerow({
                    "role": role,
                    "count": profile["count"],
                    "property": name,
                    **{key: f"{values[key]:.2f}" for key in columns[3:]},
                })


def heavy_count(molecule, atoms):
    return sum(molecule.GetAtomWithIdx(index).GetAtomicNum() > 1 for index in atoms)


def components_without_bonds(molecule, cut_bonds):
    ignored = set(cut_bonds)
    unseen = set(range(molecule.GetNumAtoms()))
    components = []
    while unseen:
        start = unseen.pop()
        component = {start}
        stack = [start]
        while stack:
            atom_index = stack.pop()
            atom = molecule.GetAtomWithIdx(atom_index)
            for bond in atom.GetBonds():
                if bond.GetIdx() in ignored:
                    continue
                neighbour = bond.GetOtherAtomIdx(atom_index)
                if neighbour in unseen:
                    unseen.remove(neighbour)
                    component.add(neighbour)
                    stack.append(neighbour)
        components.append(component)
    return components


def ring_systems(molecule):
    systems = [set(ring) for ring in molecule.GetRingInfo().AtomRings()]
    merged = True
    while merged:
        merged = False
        for left in range(len(systems)):
            for right in range(left + 1, len(systems)):
                if systems[left] & systems[right]:
                    systems[left].update(systems.pop(right))
                    merged = True
                    break
            if merged:
                break
    return systems


def brics_bond_ids(molecule):
    result = set()
    for (first, second), _ in BRICS.FindBRICSBonds(molecule):
        bond = molecule.GetBondBetweenAtoms(first, second)
        if bond is not None:
            result.add(bond.GetIdx())
    return result


def is_carbonyl_coupling_bond(bond):
    first, second = bond.GetBeginAtom(), bond.GetEndAtom()
    molecule = first.GetOwningMol()
    for centre, partner in ((first, second), (second, first)):
        if centre.GetAtomicNum() not in (6, 16) or partner.GetAtomicNum() not in (7, 8, 16):
            continue
        if any(
            neighbour.GetAtomicNum() == 8
            and molecule.GetBondBetweenAtoms(
                centre.GetIdx(), neighbour.GetIdx()
            ).GetBondType()
            == Chem.BondType.DOUBLE
            for neighbour in centre.GetNeighbors()
        ):
            return True
    return False


def coupling_cuts(molecule, profiles=None):
    total = heavy_count(molecule, range(molecule.GetNumAtoms()))
    brics = brics_bond_ids(molecule)
    candidates = []
    for bond in molecule.GetBonds():
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        components = components_without_bonds(molecule, [bond.GetIdx()])
        if len(components) != 2:
            continue
        sizes = [heavy_count(molecule, component) for component in components]
        if min(sizes) < 5:
            continue
        balance = 2 * min(sizes) / total
        if balance < 0.45:
            continue
        library_fit = 0.0
        if profiles is not None:
            fits = [
                component_fit(molecule, component, profiles["building_block"])
                for component in components
            ]
            valid_fits = [fit for fit in fits if fit is not None]
            if not valid_fits:
                continue
            library_fit = max(valid_fits)
        score = 3.0 * balance
        score += 1.0 if bond.GetIdx() in brics else 0.0
        score += 1.25 if is_carbonyl_coupling_bond(bond) else 0.0
        score += 0.2 * sum(
            any(molecule.GetAtomWithIdx(index).IsInRing() for index in component)
            for component in components
        )
        score += library_fit
        candidates.append((score, balance, bond.GetIdx(), components))
    candidates.sort(reverse=True, key=lambda item: item[0])
    if not candidates:
        return []
    best_score = candidates[0][0]
    return [
        {
            "mode": "coupling",
            "score": score,
            "balance": balance,
            "cut_bonds": [bond_id],
            "components": components,
            "core_atoms": set(),
        }
        for score, balance, bond_id, components in candidates
        if score >= best_score - COUPLING_SCORE_WINDOW
    ][:MAX_COUPLING_RESULTS]


def central_cores(molecule, profiles=None):
    total = heavy_count(molecule, range(molecule.GetNumAtoms()))
    candidates = []
    for system in ring_systems(molecule):
        attachment_bonds = []
        for atom_index in system:
            atom = molecule.GetAtomWithIdx(atom_index)
            for bond in atom.GetBonds():
                other = bond.GetOtherAtomIdx(atom_index)
                if other in system or bond.GetBondType() != Chem.BondType.SINGLE:
                    continue
                components = components_without_bonds(molecule, [bond.GetIdx()])
                if len(components) != 2:
                    continue
                outside = next(
                    (component for component in components if not component & system), None
                )
                if outside is None:
                    continue
                size = heavy_count(molecule, outside)
                if size < 5:
                    continue
                branch_fit = 0.5
                if profiles is not None:
                    branch_fit = component_fit(
                        molecule, outside, profiles["building_block"]
                    )
                    if branch_fit is None:
                        continue
                attachment_bonds.append((bond.GetIdx(), branch_fit))

        attachment_bonds = sorted(set(attachment_bonds))
        for pair in combinations(attachment_bonds, 2):
            cut_bonds = sorted(item[0] for item in pair)
            components = components_without_bonds(molecule, cut_bonds)
            if len(components) != 3:
                continue
            core_component = max(components, key=lambda component: len(component & system))
            detached = [component for component in components if component is not core_component]
            if len(detached) != 2:
                continue
            core_size = heavy_count(molecule, core_component)
            core_fraction = core_size / total
            core_fit = 0.5
            if profiles is not None:
                core_fit = component_fit(molecule, core_component, profiles["core"])
                if core_fit is None:
                    continue
            branch_fit = sum(item[1] for item in pair) / 2
            score = 2.0 * branch_fit + core_fit
            score += 0.1 * len(system) - abs(core_fraction - 0.45)
            candidates.append(
                (score, system, cut_bonds, components, core_component, core_fraction)
            )
    candidates.sort(reverse=True, key=lambda item: item[0])
    if not candidates:
        return []
    best_score = candidates[0][0]
    return [
        {
            "mode": "core",
            "score": score,
            "balance": core_fraction,
            "cut_bonds": cut_bonds,
            "components": components,
            "core_atoms": core_component,
            "ring_system": system,
        }
        for score, system, cut_bonds, components, core_component, core_fraction in candidates
        if score >= best_score - CORE_SCORE_WINDOW
    ][:MAX_CORE_RESULTS]


def best_coupling_cut(molecule, profiles=None):
    """Return the best coupling cut for callers using the original API."""
    results = coupling_cuts(molecule, profiles)
    return results[0] if results else None


def best_central_core(molecule, profiles=None):
    """Return the best central core for callers using the original API."""
    results = central_cores(molecule, profiles)
    return results[0] if results else None


def classify_all(molecule, profiles=None):
    """Return every strong, distinct core and coupling hypothesis.

    Scores are only comparable within a mode. Core hypotheses are shown first,
    followed by coupling hypotheses, with each group ordered best-first.
    """
    results = central_cores(molecule, profiles) + coupling_cuts(molecule, profiles)
    seen = set()
    distinct = []
    for result in results:
        signature = tuple(sorted(result["cut_bonds"]))
        if signature in seen:
            continue
        seen.add(signature)
        distinct.append(result)
    if distinct:
        return distinct
    return [
        {
            "mode": "none",
            "score": 0.0,
            "balance": 0.0,
            "cut_bonds": [],
            "components": [set(range(molecule.GetNumAtoms()))],
            "core_atoms": set(),
        }
    ]


def classify(molecule, profiles=None):
    """Return the preferred hypothesis for callers using the original API."""
    return classify_all(molecule, profiles)[0]


def fragment_smiles(molecule, cut_bonds):
    if not cut_bonds:
        return [Chem.MolToSmiles(molecule, canonical=True)]
    fragmented = Chem.FragmentOnBonds(molecule, cut_bonds, addDummies=True)
    return sorted(
        Chem.MolToSmiles(fragment, canonical=True)
        for fragment in Chem.GetMolFrags(fragmented, asMols=True, sanitizeFrags=True)
    )


def draw_panel(molecule, legend, result=None, width=520, height=360):
    molecule = Chem.Mol(molecule)
    rdDepictor.Compute2DCoords(molecule)
    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    options = drawer.drawOptions()
    options.padding = 0.08
    options.legendFontSize = 18
    options.fixedFontSize = 16
    highlight_atoms = []
    highlight_bonds = []
    atom_colours = {}
    bond_colours = {}

    if result is not None:
        ordered_components = sorted(
            result["components"], key=lambda atoms: min(atoms),
        )
        for component_number, component in enumerate(ordered_components):
            colour = COLOURS[component_number % len(COLOURS)]
            if result["mode"] == "core" and component == result["core_atoms"]:
                colour = CORE_COLOUR
            for atom_index in component:
                highlight_atoms.append(atom_index)
                atom_colours[atom_index] = colour
        for bond in molecule.GetBonds():
            if bond.GetIdx() in result["cut_bonds"]:
                continue
            first = bond.GetBeginAtomIdx()
            second = bond.GetEndAtomIdx()
            if atom_colours.get(first) == atom_colours.get(second):
                highlight_bonds.append(bond.GetIdx())
                bond_colours[bond.GetIdx()] = atom_colours[first]
        for bond_id in result["cut_bonds"]:
            highlight_bonds.append(bond_id)
            bond_colours[bond_id] = CUT_COLOUR

    drawer.DrawMolecule(
        molecule,
        legend=legend,
        highlightAtoms=highlight_atoms,
        highlightBonds=highlight_bonds,
        highlightAtomColors=atom_colours,
        highlightBondColors=bond_colours,
        highlightAtomRadii={index: 0.28 for index in highlight_atoms},
    )
    drawer.FinishDrawing()
    return Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGB")


def read_smiles(path):
    records = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            fields = line.split()
            if not fields:
                continue
            molecule = Chem.MolFromSmiles(fields[0])
            if molecule is None:
                raise ValueError(f"{path}:{line_number}: invalid SMILES")
            identifier = fields[1] if len(fields) > 1 else f"molecule_{line_number}"
            records.append((identifier, fields[0], molecule))
    if not records:
        raise ValueError(f"No molecules found in {path}")
    return records


def analyse(input_path, output_dir, reactants_path=DEFAULT_REACTANTS):
    records = read_smiles(input_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    profiles = load_property_profiles(reactants_path)
    profile_path = output_dir / "wuxi_property_ranges.tsv"
    write_property_profiles(profiles, profile_path)
    panel_rows = []
    rows = []
    for identifier, smiles, molecule in records:
        results = classify_all(molecule, profiles)
        molecule_panels = [draw_panel(molecule, f"{identifier} | original")]
        mode_ranks = {"core": 0, "coupling": 0, "none": 0}
        for hypothesis, result in enumerate(results, 1):
            mode_ranks[result["mode"]] += 1
            cut_text = ",".join(
                f"{molecule.GetBondWithIdx(index).GetBeginAtomIdx()}-"
                f"{molecule.GetBondWithIdx(index).GetEndAtomIdx()}"
                for index in result["cut_bonds"]
            )
            fragments = fragment_smiles(molecule, result["cut_bonds"])
            rows.append(
                {
                    "id": identifier,
                    "hypothesis": str(hypothesis),
                    "classification": result["mode"],
                    "class_rank": str(mode_ranks[result["mode"]]),
                    "score": f"{result['score']:.3f}",
                    "cut_atom_pairs": cut_text,
                    "component_count": str(len(fragments)),
                    "component_smiles": " | ".join(fragments),
                    "smiles": smiles,
                }
            )
            if result["mode"] == "core":
                legend = f"CORE {mode_ranks['core']} | green=core, red=cuts"
            elif result["mode"] == "coupling":
                legend = f"COUPLING {mode_ranks['coupling']} | red=cut"
            else:
                legend = "NO CUT"
            molecule_panels.append(draw_panel(molecule, legend, result))
        panel_rows.append(molecule_panels)

    panel_width, panel_height = panel_rows[0][0].size
    column_count = max(len(row) for row in panel_rows)
    grid = Image.new(
        "RGB", (panel_width * column_count, panel_height * len(records)), "white"
    )
    for row_index, molecule_panels in enumerate(panel_rows):
        for column_index, panel in enumerate(molecule_panels):
            grid.paste(panel, (column_index * panel_width, row_index * panel_height))
    image_path = output_dir / "fragmentation_grid.png"
    grid.save(image_path)

    table_path = output_dir / "fragmentation_results.tsv"
    columns = (
        "id",
        "hypothesis",
        "classification",
        "class_rank",
        "score",
        "cut_atom_pairs",
        "component_count",
        "component_smiles",
        "smiles",
    )
    with table_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return image_path, table_path, profile_path, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Whitespace-separated SMILES file")
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("dev/reference_fragmentation/outputs/latest"),
    )
    parser.add_argument(
        "--reactants",
        type=Path,
        default=DEFAULT_REACTANTS,
        help="WuXi reactants.tsv used to learn realistic property ranges",
    )
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"Input file was not found: {args.input}")
    if not args.reactants.is_file():
        parser.error(f"Reactants file was not found: {args.reactants}")
    try:
        image_path, table_path, profile_path, rows = analyse(
            args.input.resolve(), args.outdir.resolve(), args.reactants.resolve()
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    for row in rows:
        print(
            f"{row['id']}\t{row['hypothesis']}\t{row['classification']}\t"
            f"{row['cut_atom_pairs']}"
        )
    print(image_path)
    print(table_path)
    print(profile_path)


if __name__ == "__main__":
    main()
