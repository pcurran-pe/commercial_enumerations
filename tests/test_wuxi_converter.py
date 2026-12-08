from __future__ import annotations

import csv
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONVERTER_PATH = ROOT / "scripts" / "converters" / "wuxi.py"
sys.path.insert(0, str(CONVERTER_PATH.parent))
SPEC = importlib.util.spec_from_file_location("wuxi_convert", CONVERTER_PATH)
assert SPEC is not None and SPEC.loader is not None
wuxi_convert = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = wuxi_convert
SPEC.loader.exec_module(wuxi_convert)


RAW_ROOT = ROOT / "data" / "raw" / "wuxi" / "WuXi_Virtual_Library_Raw_Data"


def read_tsv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


class WuxiConverterTest(unittest.TestCase):
    def test_provider_reaction_prefixes(self):
        self.assertEqual(
            wuxi_convert.REACTION_ID_PREFIXES,
            {
                "wuxi": "WXRXN",
                "enamine": "ENRXN",
                "chemspace": "CSRXN",
            },
        )

    def test_standard_form_has_one_decimal_place(self):
        self.assertEqual(wuxi_convert.standard_form(0), "0.0e+00")
        self.assertEqual(wuxi_convert.standard_form(1000), "1.0e+03")
        self.assertEqual(wuxi_convert.standard_form(50252), "5.0e+04")

    def test_part1_end_to_end_and_idempotent(self):
        if not RAW_ROOT.is_dir():
            self.skipTest("Ignored WuXi test data is not present")

        with tempfile.TemporaryDirectory() as temporary_directory:
            registry_dir = Path(temporary_directory) / "enumerations"
            output_dir = registry_dir / "wuxi"

            wuxi_convert.convert_part1(RAW_ROOT, output_dir)

            reactants = sorted((output_dir / "reactants").glob("WXVL_*.smi"))
            configs = sorted(output_dir.glob("WXE*_gapars.new"))
            manifest_path = registry_dir / "manifest.tsv"
            reactions_path = registry_dir / "reactions.tsv"
            manifest = read_tsv(manifest_path)
            reactions = read_tsv(reactions_path)

            self.assertEqual(len(reactants), 18)
            self.assertEqual(len(configs), 9)
            self.assertEqual(len(manifest), 9)
            self.assertEqual(len(reactions), 9)
            self.assertEqual(
                [row["enumeration_id"] for row in manifest],
                [f"WXE{number:04d}" for number in range(1, 10)],
            )
            self.assertEqual(
                [row["reaction_id"] for row in reactions],
                [f"WXRXN{number:03d}" for number in range(1, 10)],
            )
            self.assertEqual(sum(int(row["sequence_count"]) for row in manifest), 47)
            self.assertTrue(
                all(row["enumeration_size"].split("e")[0][-2] == "." for row in manifest)
            )

            af_lines = (output_dir / "reactants" / "WXVL_AF.smi").read_text(
                encoding="utf-8"
            ).splitlines()
            self.assertEqual(af_lines[0], "smiles\tinchikey\twxid\tlnid")
            self.assertEqual(len(af_lines), 1363)

            first_config = (output_dir / "WXE0001_gapars.new").read_text(
                encoding="utf-8"
            )
            self.assertEqual(first_config.count("# Reaction Sequence "), 20)
            self.assertIn("R1:\tWXRXN001\t", first_config)
            self.assertIn("r1:\treactants/WXVL_AK.smi", first_config)

            all_config_text = "\n".join(
                path.read_text(encoding="utf-8") for path in configs
            )
            self.assertIn("r1+r1:p1", all_config_text)
            self.assertNotIn("WXVL_JJ.smi", all_config_text)

            before = {
                path.relative_to(registry_dir): path.read_bytes()
                for path in registry_dir.rglob("*")
                if path.is_file()
            }
            wuxi_convert.convert_part1(RAW_ROOT, output_dir)
            after = {
                path.relative_to(registry_dir): path.read_bytes()
                for path in registry_dir.rglob("*")
                if path.is_file()
            }
            self.assertEqual(before, after)

    def test_parts2_and3_group_ordered_recipes(self):
        if not RAW_ROOT.is_dir():
            self.skipTest("Ignored WuXi test data is not present")

        part3_groups, source_rows, unique_cores = wuxi_convert.read_core_groups(
            RAW_ROOT / "part3" / "part3_CORE.csv"
        )
        self.assertEqual((source_rows, unique_cores, len(part3_groups)), (1228, 1224, 54))
        core_recipes = {
            core["core_id"]: group
            for group in part3_groups
            for core in group["cores"]
        }
        self.assertEqual(core_recipes["LN00126691"]["step2_bbs"], ("AK", "AN"))
        self.assertEqual(core_recipes["LN01868564"]["step2_bbs"], ("AN", "AK"))
        self.assertEqual(core_recipes["LN02154494"]["step1_core"], "Br")
        self.assertEqual(core_recipes["LN02154494"]["step2_core"], "aldehyde")

        with tempfile.TemporaryDirectory() as temporary_directory:
            registry_dir = Path(temporary_directory) / "enumerations"
            output_dir = registry_dir / "wuxi"

            wuxi_convert.convert_part1(RAW_ROOT, output_dir)
            wuxi_convert.convert_part2(RAW_ROOT, output_dir)

            manifest = read_tsv(registry_dir / "manifest.tsv")
            wxcd_rows = [row for row in manifest if row["library"] == "WXCD"]
            self.assertEqual(len(wxcd_rows), 11)
            self.assertEqual(
                [row["enumeration_id"] for row in wxcd_rows],
                [f"WXE{number:04d}" for number in range(10, 21)],
            )
            self.assertEqual(sum(int(row["sequence_count"]) for row in wxcd_rows), 630)
            self.assertTrue(
                all(
                    len(json.loads(row["reaction_ids"]))
                    == len({tuple(item) for item in json.loads(row["reaction_ids"])})
                    for row in wxcd_rows
                )
            )
            self.assertTrue(
                all(
                    len(sequence) == 2
                    for row in wxcd_rows
                    for sequence in json.loads(row["reaction_ids"])
                )
            )

            wxcd_cores = sorted(
                (output_dir / "reactants").glob("WXCD_CORE_*.smi")
            )
            self.assertEqual(len(wxcd_cores), 11)
            self.assertEqual(
                sum(len(path.read_text(encoding="utf-8").splitlines()) - 1 for path in wxcd_cores),
                369,
            )
            self.assertEqual(
                wxcd_cores[0].read_text(encoding="utf-8").splitlines()[0],
                "smiles\tinchikey\twxid",
            )
            self.assertEqual(
                (output_dir / "reactants" / "WXCD_AK_1.smi")
                .read_text(encoding="utf-8")
                .splitlines()[0],
                "smiles\tinchikey\twxid",
            )
            self.assertEqual(
                (output_dir / "reactants" / "WXCD_AK_2.smi")
                .read_text(encoding="utf-8")
                .splitlines()[0],
                "smiles\tinchikey\twxid\tlnid",
            )

            first_part2_config = (output_dir / "WXE0010_gapars.new").read_text(
                encoding="utf-8"
            )
            self.assertIn("r1:\treactants/WXCD_CORE_001.smi", first_part2_config)
            self.assertEqual(first_part2_config.count("# Reaction Sequence "), 16)
            self.assertEqual(first_part2_config.count("R1:\t"), 16)
            self.assertEqual(first_part2_config.count("R2:\t"), 16)
            self.assertIn("+r1:p1", first_part2_config)
            self.assertIn("+p1:p2", first_part2_config)

            wuxi_convert.convert_part3(RAW_ROOT, output_dir)
            manifest = read_tsv(registry_dir / "manifest.tsv")
            wxdl_rows = [row for row in manifest if row["library"] == "WXDL"]
            self.assertEqual(len(wxdl_rows), 54)
            self.assertEqual(
                [row["enumeration_id"] for row in wxdl_rows],
                [f"WXE{number:04d}" for number in range(21, 75)],
            )
            self.assertEqual(sum(int(row["sequence_count"]) for row in wxdl_rows), 1025)

            wxdl_cores = sorted(
                (output_dir / "reactants").glob("WXDL_CORE_*.smi")
            )
            self.assertEqual(len(wxdl_cores), 54)
            core_lines = [
                line
                for path in wxdl_cores
                for line in path.read_text(encoding="utf-8").splitlines()[1:]
            ]
            self.assertEqual(len(core_lines), 1224)
            self.assertEqual(
                sum(line.split("\t")[2] == "LN00126691" for line in core_lines),
                1,
            )

            reactions = read_tsv(registry_dir / "reactions.tsv")
            reaction_ids = [row["reaction_id"] for row in reactions]
            self.assertEqual(len(reaction_ids), len(set(reaction_ids)))
            self.assertTrue(all(identifier.startswith("WXRXN") for identifier in reaction_ids))


if __name__ == "__main__":
    unittest.main()
