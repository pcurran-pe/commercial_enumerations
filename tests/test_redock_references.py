from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "dev" / "redocking" / "redock_references.py"
SPEC = importlib.util.spec_from_file_location("redock_references", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
redock = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = redock
SPEC.loader.exec_module(redock)


class RedockReferencesTest(unittest.TestCase):
    def test_build_command_uses_lig_as_molfile(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            inputs = directory / "inputs"
            dockruns = directory / "dockruns"
            inputs.mkdir()
            dockruns.mkdir()
            for name in ("protein.mol2", "reference.sdf", "constraint.ph4s"):
                (inputs / name).write_text(name, encoding="utf-8")
            pars = dockruns / "test.gold_docking.pars"
            pars.write_text(
                "> protein:\t../inputs/protein.mol2\n"
                "> lig:\t../inputs/reference.sdf\n"
                "> molfile:\t__INPUT_MOLFILE__\n"
                "> center:\t1.0,2.0,3.0\n"
                "> ph4:\t../inputs/constraint.ph4s\n"
                "> runs:\t5\n"
                "> minimize:\tTrue\n",
                encoding="utf-8",
            )

            command = redock.build_command(pars, cores=8)
            ligand = str((inputs / "reference.sdf").resolve())

            self.assertEqual(command[0], "vsGOLD.py")
            self.assertEqual(command[command.index("-l") + 1], ligand)
            self.assertEqual(command[command.index("-M") + 1], ligand)
            self.assertEqual(command[command.index("-P") + 1], str((inputs / "protein.mol2").resolve()))
            self.assertEqual(command[command.index("-n") + 1], "8")
            self.assertIn("-m", command)
            self.assertNotIn("__INPUT_MOLFILE__", command)

    def test_command_option_can_be_replaced_with_staged_ligand(self):
        command = ["vsGOLD.py", "-l", "/inputs/ref.sdf", "-M", "/inputs/ref.sdf"]

        redock.set_option(command, "-M", "/output/run.3D.sdf")

        self.assertEqual(redock.option_value(command, "-l"), "/inputs/ref.sdf")
        self.assertEqual(redock.option_value(command, "-M"), "/output/run.3D.sdf")


if __name__ == "__main__":
    unittest.main()
