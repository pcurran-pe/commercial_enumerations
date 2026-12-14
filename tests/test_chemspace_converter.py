from __future__ import annotations

import csv
import importlib.util
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONVERTER_PATH = ROOT / "scripts" / "converters" / "chemspace.py"
sys.path.insert(0, str(CONVERTER_PATH.parent))
SPEC = importlib.util.spec_from_file_location("chemspace_convert", CONVERTER_PATH)
assert SPEC is not None and SPEC.loader is not None
chemspace = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = chemspace
SPEC.loader.exec_module(chemspace)


REACTIONS = """reaction_id\tcomponents\tReaction\tProduct\tR1\tR2\tR3\tR4
4aa\t2\t[U]-[*:1].[U]-[*:2]>>[*:1]-[*:2]\t[*:1]-[*:2]\t[U]-[*:1]\t[U]-[*:2]\t-\t-
275592aa\t3\t([U]-[*:2].[Np]-[*:3]).[U]-[*:1].[Np]-[*:4]>>([*:1]-[*:2].[*:3]-[*:4])\t([*:1]-[*:2].[*:3]-[*:4])\t[U][*:2].[Np][*:3]\t[U][*:1]\t[Np][*:4]\t-
"""

SYNTHONS = """SMILES\tsynton_id\tsynton#\treaction_id
CC[U]\tA1\t1\t4aa
C[N+](C)(C)CC[U].[Br-]\tA2\t1\t4aa
N[U]\tB1\t2\t4aa
CN([U])CCN[Np]\tC1\t1\t275592aa
CC[U]\tA1\t2\t275592aa
C[U]\tC2\t2\t275592aa
N[Np]\tC3\t3\t275592aa
"""


def write_fixture(path):
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("fixture_reactions_SMARTS.txt", REACTIONS)
        archive.writestr("fixture_synthons.txt", SYNTHONS)


def read_tsv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


class ChemspaceConverterTest(unittest.TestCase):
    def test_converts_archive_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            archive = root / "Freedom.zip"
            registry = root / "enumerations"
            output = registry / "chemspace"
            write_fixture(archive)

            chemspace.convert(archive, output, workers=1)

            configs = sorted(output.glob("CSE_*_gapars.new"))
            role_files = sorted((output / "reactants").glob("CSF5_*.smi"))
            self.assertEqual(len(configs), 2)
            self.assertEqual(len(role_files), 5)
            self.assertIn(
                "R1:\tCSRXN4aa\t[U]-[*:1].[U]-[*:2]>>[*:1]-[*:2]\tr1+r2:p1",
                (output / "CSE_4aa_gapars.new").read_text(encoding="utf-8"),
            )
            self.assertIn(
                "r1+r2+r3:p1",
                (output / "CSE_275592aa_gapars.new").read_text(encoding="utf-8"),
            )

            first_role = read_tsv(output / "reactants" / "CSF5_4aa_R1.smi")
            self.assertEqual(list(first_role[0]), ["smiles", "inchikey", "synton_id"])
            self.assertEqual(first_role[0]["smiles"], "CC[U]")
            self.assertNotIn("Br", first_role[1]["smiles"])
            self.assertTrue(first_role[1]["inchikey"])

            index = read_tsv(output / "reactants.tsv")
            self.assertEqual(
                list(index[0]),
                [
                    "smiles", "synthon", "feature_index", "reactant_id",
                    "reactant_file", "enumeration", "reaction_id",
                    "reactant_position", "core",
                ],
            )
            self.assertEqual(len(index), 7)
            reused = [row for row in index if row["reactant_id"] == "A1"]
            self.assertEqual(len(reused), 2)
            self.assertEqual(len({row["feature_index"] for row in reused}), 1)
            dual = next(row for row in index if row["reactant_id"] == "C1")
            self.assertIn("[*:1]", dual["synthon"])
            self.assertIn("[*:2]", dual["synthon"])
            self.assertEqual({row["core"] for row in index}, {"False"})

            manifest = read_tsv(registry / "manifest.tsv")
            self.assertEqual(
                [row["enumeration_id"] for row in manifest],
                ["CSE_275592aa", "CSE_4aa"],
            )
            self.assertEqual({row["enumeration_size"] for row in manifest}, {"2.0e+00"})
            self.assertTrue(
                all(len(json.loads(row["reaction_ids"])) == 1 for row in manifest)
            )
            reactions = read_tsv(registry / "reactions.tsv")
            self.assertEqual(
                {row["reaction_id"] for row in reactions},
                {"CSRXN4aa", "CSRXN275592aa"},
            )

            before = {
                path.relative_to(registry): path.read_bytes()
                for path in registry.rglob("*") if path.is_file()
            }
            chemspace.convert(archive, output, workers=1)
            after = {
                path.relative_to(registry): path.read_bytes()
                for path in registry.rglob("*") if path.is_file()
            }
            self.assertEqual(before, after)

    def test_noncontiguous_group_is_rejected(self):
        bad_synthons = SYNTHONS.replace(
            "N[U]\tB1\t2\t4aa\n",
            "N[U]\tB1\t2\t4aa\nCC[U]\tA3\t1\t4aa\n",
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            archive_path = Path(temporary_directory) / "bad.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("bad_reactions_SMARTS.txt", REACTIONS)
                archive.writestr("bad_synthons.txt", bad_synthons)
            reactions = chemspace.read_reactions(archive_path)
            with self.assertRaisesRegex(ValueError, "not contiguous"):
                chemspace.inspect_synthons(archive_path, reactions)


if __name__ == "__main__":
    unittest.main()
