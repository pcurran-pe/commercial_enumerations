from __future__ import annotations

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from fragment import arthor


class FragmentArthorTest(unittest.TestCase):
    def test_query_smiles_does_not_shell_escape_mapped_wildcard(self):
        fragment = "[*:1]C1=NCC(=O)N(C)c2ccc(Cl)cc21"
        self.assertEqual(arthor.query_smiles(fragment), fragment)

    def test_query_smiles_removes_legacy_shell_escape(self):
        escaped = r"[\*:1]C1=NCC(=O)N(C)c2ccc(Cl)cc21"
        expected = "[*:1]C1=NCC(=O)N(C)c2ccc(Cl)cc21"
        self.assertEqual(arthor.query_smiles(escaped), expected)


if __name__ == "__main__":
    unittest.main()
