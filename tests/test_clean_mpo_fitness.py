from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "helpers" / "clean_mpo_fitness.py"
SPEC = importlib.util.spec_from_file_location("clean_mpo_fitness", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
clean_mpo_fitness = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = clean_mpo_fitness
SPEC.loader.exec_module(clean_mpo_fitness)


class CleanMpoFitnessTest(unittest.TestCase):
    def test_removes_unused_mpo_configuration(self):
        yaml_path = ROOT / "inspiration" / "mpo_fitness_test.yaml"
        if not yaml_path.is_file():
            self.skipTest("Ignored MPO example is not present")

        import yaml

        original = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        cleaned = clean_mpo_fitness.clean_config(original)

        self.assertEqual(
            cleaned["variables"],
            {
                "adme": ["logP"],
                "descriptors": ["nHBD", "nNEG", "nPOS", "TPSA"],
                "other": ["sim2d", "confscr"],
            },
        )
        self.assertEqual(set(cleaned["parameters"]), {"sim2d", "confscr"})
        self.assertEqual(set(cleaned["adhoc"]), {"hbscr", "ER_func"})
        self.assertEqual(
            set(cleaned["adhoc"]["hbscr"]["variables"]),
            {"x", "y", "z", "X", "Y", "Z"},
        )
        self.assertEqual(cleaned["fitness"]["components"], {})
        self.assertEqual(cleaned["output"], original["output"])

        report = clean_mpo_fitness.execution_report(
            cleaned,
            Path("clean.yaml"),
            Path("input.smi"),
            Path("results"),
            8,
        )
        self.assertIn(
            "mpo2eval.py -s input.smi -p clean.yaml -o results -n 8",
            report,
        )
        self.assertIn("read_fitness_yaml(clean.yaml)", report)
        self.assertIn("FuncDefinition(input.smi, 8)", report)
        self.assertIn("adme(<arguments assembled by FuncDefinition>) -> logP", report)
        self.assertIn(
            "descriptors(<arguments assembled by FuncDefinition>)"
            " -> nHBD, nNEG, nPOS, TPSA",
            report,
        )
        self.assertIn("sim2d(<arguments assembled by FuncDefinition>)", report)
        self.assertIn("confscr(<arguments assembled by FuncDefinition>)", report)
        self.assertIn("parser.expr(<overall function>).compile()", report)
        self.assertNotIn("vsCS", report)


if __name__ == "__main__":
    unittest.main()
