from __future__ import annotations

import sys
import unittest
from pathlib import Path

from rdkit import Chem


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from reference import fragmentation as ref_fragmentation


class ReferenceFragmentationTest(unittest.TestCase):
    @staticmethod
    def wuxi_like_profiles():
        def make_profile(heavy, weight):
            ranges = {
                "heavy_atoms": heavy,
                "mol_wt": weight,
                "rings": (0.0, 3.0, 1.0),
                "hetero_atoms": (1.0, 8.0, 4.0),
                "rotatable_bonds": (0.0, 8.0, 2.0),
            }
            return {
                "properties": {
                    name: {"p01": low, "p99": high, "median": median}
                    for name, (low, high, median) in ranges.items()
                }
            }

        return {
            "core": make_profile((8.0, 22.0, 14.0), (119.0, 342.0, 234.0)),
            "building_block": make_profile(
                (7.0, 21.0, 13.0), (101.0, 297.0, 200.0)
            ),
        }

    def test_central_core_example(self):
        molecule = Chem.MolFromSmiles(
            "COc1nc(C2=C[C@H]3CC[C@@H](C2)N3)cc2c1c(=O)n(c1cncc(Cl)c1)"
            "c(=O)n2Cc1cc(F)c(F)c(F)c1"
        )
        result = ref_fragmentation.classify(molecule)
        self.assertEqual(result["mode"], "core")
        self.assertEqual(len(result["cut_bonds"]), 2)
        self.assertEqual(len(result["components"]), 3)

    def test_balanced_coupling_example(self):
        molecule = Chem.MolFromSmiles(
            "O=C(Cc1nncc2ccccc12)N(Cc1cc(F)cc(Cl)c1)c1ccc(C2CNC2)cc1"
        )
        result = ref_fragmentation.classify(molecule)
        self.assertEqual(result["mode"], "coupling")
        self.assertEqual(len(result["cut_bonds"]), 1)
        bond = molecule.GetBondWithIdx(result["cut_bonds"][0])
        self.assertEqual(
            {bond.GetBeginAtom().GetSymbol(), bond.GetEndAtom().GetSymbol()},
            {"C", "N"},
        )

    def test_core_molecule_can_also_keep_coupling_hypotheses(self):
        molecule = Chem.MolFromSmiles(
            "COc1nc(C2=C[C@H]3CC[C@@H](C2)N3)cc2c1c(=O)n(c1cncc(Cl)c1)"
            "c(=O)n2Cc1cc(F)c(F)c(F)c1"
        )
        results = ref_fragmentation.classify_all(molecule)
        modes = {result["mode"] for result in results}
        self.assertIn("core", modes)
        self.assertIn("coupling", modes)
        signatures = [tuple(result["cut_bonds"]) for result in results]
        self.assertEqual(len(signatures), len(set(signatures)))

    def test_multiple_good_coupling_cuts_are_retained(self):
        molecule = Chem.MolFromSmiles("O=C(Nc1ccccc1)Nc1ccccc1")
        results = ref_fragmentation.classify_all(molecule)
        couplings = [result for result in results if result["mode"] == "coupling"]
        self.assertGreaterEqual(len(couplings), 2)

    def test_library_ranges_reject_methoxy_and_limit_core_to_three_fragments(self):
        molecule = Chem.MolFromSmiles(
            "COc1nc(C2=C[C@H]3CC[C@@H](C2)N3)cc2c1c(=O)n(c1cncc(Cl)c1)"
            "c(=O)n2Cc1cc(F)c(F)c(F)c1"
        )
        results = ref_fragmentation.classify_all(molecule, self.wuxi_like_profiles())
        cores = [result for result in results if result["mode"] == "core"]
        self.assertTrue(cores)
        for result in cores:
            self.assertEqual(len(result["cut_bonds"]), 2)
            self.assertEqual(len(result["components"]), 3)
            detached = [
                component
                for component in result["components"]
                if component != result["core_atoms"]
            ]
            self.assertTrue(all(len(component) >= 7 for component in detached))


if __name__ == "__main__":
    unittest.main()
