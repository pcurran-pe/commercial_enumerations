from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "enumerate.py"
SPEC = importlib.util.spec_from_file_location("enumerate_script", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
enumerate_script = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = enumerate_script
SPEC.loader.exec_module(enumerate_script)


class EnumerateTest(unittest.TestCase):
    def test_fixed_reactant_enumeration(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            reactants = directory / "acyl_chlorides.smi"
            reactants.write_text(
                "SMILES\tiky\tcode\tSMILES_synthon\n"
                "CC(=O)Cl\tkey1\tA1\tCC(=O)Cl\n"
                "CCC(=O)Cl\tkey2\tA2\tCCC(=O)Cl\n",
                encoding="utf-8",
            )
            config = directory / "TEST_gapars.new"
            config.write_text(
                "# Reactant\n"
                "r1:\tacyl_chlorides.smi\n\n"
                "# Fixed\n"
                "f1:\tN\n\n"
                "# Reaction Sequence 1\n"
                "R1:\tamide\t[C:1](=[O:2])Cl.[N:3]>>[C:1](=[O:2])[N:3]\t"
                "r1+f1:p1\n",
                encoding="utf-8",
            )
            output = directory / "products.smi"

            stats = enumerate_script.enumerate_products(
                config, output, max_products=10, sampling_cutoff=0.0, log_every=0
            )

            self.assertEqual(stats["attempted"], 2)
            self.assertEqual(stats["written"], 2)
            lines = output.read_text(encoding="utf-8").splitlines()
            self.assertEqual(
                lines[0], "SMILES\tInChIKey\treaction_sequence\treactant_codes"
            )
            self.assertTrue(any("\tA1" in line for line in lines[1:]))
            self.assertTrue(any("\tA2" in line for line in lines[1:]))

    def test_repeated_role_is_selected_once(self):
        sequence = {
            "name": "RS#1",
            "steps": [("join", None, ["r1", "r2", "r1", "f1"], "p1")],
        }
        self.assertEqual(enumerate_script.variable_roles(sequence), ["r1", "r2"])
        self.assertEqual(
            enumerate_script.reactant_role_positions(sequence),
            ["r1", "r2", "r1"],
        )

    def test_product_only_atom_map_is_cleared(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            (directory / "reactants.smi").write_text(
                "SMILES\tcode\nC\t1\n", encoding="utf-8"
            )
            config = directory / "mapped_product.new"
            config.write_text(
                "# Reactant\n"
                "r1:\treactants.smi\n\n"
                "# Fixed\n\n"
                "# Reaction Sequence 1\n"
                "R1:\tcreate chlorine\t[C:1]>>[C:1][Cl:6]\tr1:p1\n",
                encoding="utf-8",
            )

            _, _, sequences = enumerate_script.parse_config(config)
            reaction = sequences[0]["steps"][0][1]
            product_maps = [
                atom.GetAtomMapNum()
                for atom in reaction.GetProductTemplate(0).GetAtoms()
            ]

            self.assertEqual(product_maps, [1, 0])


if __name__ == "__main__":
    unittest.main()
