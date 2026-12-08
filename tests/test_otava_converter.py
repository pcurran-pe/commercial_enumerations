from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONVERTER_PATH = ROOT / "scripts" / "converters" / "otava.py"
sys.path.insert(0, str(CONVERTER_PATH.parent))
SPEC = importlib.util.spec_from_file_location("otava_convert", CONVERTER_PATH)
assert SPEC is not None and SPEC.loader is not None
otava_convert = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = otava_convert
SPEC.loader.exec_module(otava_convert)


def sdf_record(smiles: str, code: str, synthon: str, suffix: str = "") -> str:
    return (
        "record\n"
        "  test\n\n"
        "  0  0  0  0  0  0  0  0  0  0999 V2000\n"
        "M  END\n"
        f">  <code>{suffix}\n{code}\n\n"
        f">  <SMILES>{suffix}\n{smiles}\n\n"
        f">  <SMILES_synthon>{suffix}\n{synthon}\n\n"
        "$$$$\n"
    )


class OtavaConverterTest(unittest.TestCase):
    def test_repeated_reactant_and_fixed_source(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_dir = root / "input"
            output_dir = root / "output"
            sdf_dir = input_dir / "input_synthon"
            sdf_dir.mkdir(parents=True)

            (input_dir / "reactions.txt").write_text(
                "TEST_R001\t[C:1].[N:2]>>[C:1][N:2]\n", encoding="utf-8"
            )
            (input_dir / "reactants.txt").write_text(
                "TEST_R001;./input_synthon/a.sdf;./input_synthon/fixed.sdf;"
                "./input_synthon/a.sdf\n",
                encoding="utf-8",
            )
            (sdf_dir / "a.sdf").write_text(
                sdf_record("C", "IKY-1", "[C][U]")
                + sdf_record("CC", "IKY-2", "C[C][U]", "  (2) "),
                encoding="utf-8",
            )
            (sdf_dir / "fixed.sdf").write_text(
                sdf_record("N", "IKY-F", "[N][U]"), encoding="utf-8"
            )

            written = otava_convert.convert(input_dir, output_dir)

            self.assertEqual(
                {path.name for path in written},
                {"a.smi", "TEST_R001_gapars.new"},
            )
            self.assertEqual(
                (output_dir / "reactants" / "a.smi").read_text(encoding="utf-8"),
                "SMILES\tiky\tcode\tSMILES_synthon\n"
                "C\tVNWKTOKETHGBQD-UHFFFAOYSA-N\tIKY-1\t[C][U]\n"
                "CC\tOTMSDBZUPAUEDD-UHFFFAOYSA-N\tIKY-2\tC[C][U]\n",
            )
            self.assertEqual(
                (output_dir / "TEST_R001_gapars.new").read_text(encoding="utf-8"),
                "# Reactant\n"
                "r1:\treactants/a.smi\n"
                "\n"
                "# Fixed\n"
                "f1:\tN\n"
                "\n"
                "# Reaction Sequence 1\n"
                "R1:\tTEST_R001\t[C:1].[N:2]>>[C:1][N:2]\t"
                "r1+f1+r1:p1\n",
            )

    def test_supplied_sample_if_present(self) -> None:
        sample_dir = (
            ROOT
            / "data"
            / "raw"
            / "otava"
            / "application_ready_reaction_YAT_R010"
        )
        if not sample_dir.is_dir():
            self.skipTest("Ignored OTAVA sample data is not present")

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            otava_convert.convert(sample_dir, output_dir)
            definition = (output_dir / "YAT_R010_gapars.new").read_text(
                encoding="utf-8"
            )
            self.assertIn("r1+r2+r1+r3:p1", definition)
            first_smi_line = (
                output_dir / "reactants" / "Alk_ABC_code_2025_12_08.smi"
            ).read_text().splitlines()[1]
            self.assertEqual(len(first_smi_line.split("\t")), 4)
            self.assertRegex(first_smi_line.split("\t")[1], r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$")
            self.assertEqual(
                len(
                    (
                        output_dir
                        / "reactants"
                        / "Alk_ABC_code_2025_12_08.smi"
                    ).read_text().splitlines()
                ),
                740,
            )


if __name__ == "__main__":
    unittest.main()
