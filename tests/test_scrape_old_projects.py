from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "dev" / "redocking" / "scrape_old_projects.py"
SPEC = importlib.util.spec_from_file_location("scrape_old_projects", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
scraper = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = scraper
SPEC.loader.exec_module(scraper)


class ScrapeOldProjectsTest(unittest.TestCase):
    def make_project(self, root):
        project = root / "PROJECT_1"
        source = project / "4_LigDesign" / "ScaffoldReplacement"
        run = source / "old_run"
        run.mkdir(parents=True)
        (run / "protein.mol2").write_text("protein\n", encoding="utf-8")
        reference = project / "reference.sdf"
        reference.write_text("reference\n", encoding="utf-8")
        settings = run / "settings.dat"
        settings.write_text("settings\n", encoding="utf-8")
        pars = run / "target.gold_docking.pars"
        pars.write_text(
            "> molfile:\t../inputs/HQZQYNGTDKIZNR-UHFFFAOYSA-N.scafrep.3D.sdf\n"
            "old_ligand: ../inputs/HQZQYNGTDKIZNR-UHFFFAOYSA-N.scafrep.3D.sdf\n"
            "protein: protein.mol2\n"
            f"reference: {reference}\n"
            "settings: settings.dat\n"
            "runs: 10\n",
            encoding="utf-8",
        )
        return source, pars

    def test_dry_run_only_reports(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            projects = directory / "Projects"
            projects.mkdir()
            source, _ = self.make_project(projects)
            output = directory / "validation_set"
            messages = StringIO()

            with redirect_stdout(messages):
                result = scraper.scrape(source, output, dry_run=True)

            self.assertEqual(result, {"found": 1, "copied": 0, "skipped": 0})
            self.assertIn("FOUND\tPROJECT_1", messages.getvalue())
            self.assertFalse(output.exists())

    def test_copies_inputs_and_rewrites_paths(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            projects = directory / "Projects"
            projects.mkdir()
            source, _ = self.make_project(projects)
            output = directory / "validation_set"

            result = scraper.scrape(source, output)

            self.assertEqual(result, {"found": 1, "copied": 1, "skipped": 0})
            copied_pars = output / "PROJECT_1" / "dockruns" / "target.gold_docking.pars"
            copied_text = copied_pars.read_text(encoding="utf-8")
            self.assertIn("> molfile:\t__INPUT_MOLFILE__", copied_text)
            self.assertIn("protein: ../inputs/protein.mol2", copied_text)
            self.assertIn("reference: ../inputs/reference.sdf", copied_text)
            self.assertIn("settings: ../inputs/settings.dat", copied_text)
            self.assertTrue((output / "PROJECT_1" / "inputs" / "protein.mol2").is_file())
            self.assertTrue((output / "PROJECT_1" / "inputs" / "reference.sdf").is_file())
            self.assertTrue((output / "PROJECT_1" / "inputs" / "settings.dat").is_file())
            self.assertFalse(
                (
                    output
                    / "PROJECT_1"
                    / "inputs"
                    / "HQZQYNGTDKIZNR-UHFFFAOYSA-N.scafrep.3D.sdf"
                ).exists()
            )

    def test_missing_input_skips_whole_pars(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            projects = directory / "Projects"
            projects.mkdir()
            source, pars = self.make_project(projects)
            with pars.open("a", encoding="utf-8") as handle:
                handle.write("constraint: missing.ph4s\n")
            output = directory / "validation_set"

            result = scraper.scrape(source, output)

            self.assertEqual(result, {"found": 1, "copied": 0, "skipped": 1})
            self.assertFalse((output / "PROJECT_1").exists())


if __name__ == "__main__":
    unittest.main()
