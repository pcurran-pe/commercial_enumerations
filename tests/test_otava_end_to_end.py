from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RAW_OTAVA_DIR = (
    ROOT
    / "data"
    / "raw"
    / "otava"
    / "application_ready_reaction_YAT_R010"
)
CONVERTER = ROOT / "scripts" / "converters" / "otava.py"
ENUMERATOR = ROOT / "scripts" / "enumerate.py"


class OtavaEndToEndTest(unittest.TestCase):
    def test_convert_then_enumerate_100_products(self):
        if not RAW_OTAVA_DIR.is_dir():
            self.skipTest("Ignored OTAVA test data is not present")

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "converted"
            enumerated_file = output_dir / "YAT_R010.enumerated.smi"

            subprocess.run(
                [
                    sys.executable,
                    str(CONVERTER),
                    str(RAW_OTAVA_DIR),
                    "--outdir",
                    str(output_dir),
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            config_file = output_dir / "YAT_R010_gapars.new"
            self.assertTrue(config_file.is_file())

            subprocess.run(
                [
                    sys.executable,
                    str(ENUMERATOR),
                    str(config_file),
                    "--out",
                    str(enumerated_file),
                    "--max-products",
                    "100",
                    "--log-level",
                    "INFO",
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            lines = enumerated_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual(
                lines[0],
                "SMILES\tInChIKey\treaction_sequence\treactant_codes",
            )
            self.assertEqual(len(lines), 101)
            for line in lines[1:]:
                codes = line.split("\t")[3].split("+")
                self.assertEqual(len(codes), 4)
                self.assertEqual(codes[0], codes[2])


if __name__ == "__main__":
    unittest.main()
