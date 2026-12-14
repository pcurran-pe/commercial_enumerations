from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "dev" / "fragment_selection" / "benchmark_fragment_selection.py"
SPEC = importlib.util.spec_from_file_location("benchmark_fragment_selection", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
benchmark = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(benchmark)


class FragmentSelectionBenchmarkTest(unittest.TestCase):
    def test_deterministic_subset(self):
        rows = list(range(100))
        first = benchmark.deterministic_subset(rows, 10, seed=2026)
        second = benchmark.deterministic_subset(rows, 10, seed=2026)
        self.assertEqual(first, second)
        self.assertEqual(first, sorted(first))

    def test_threshold_statistics_reports_top_recall(self):
        full = np.array([1.0, 0.9, 0.8, 0.7, 0.6])
        fragments = np.array([0.5, 0.1, 0.6, 0.2, 0.7])
        rows = benchmark.threshold_statistics(full, fragments, threshold=0.4)
        top = next(row for row in rows if row["group"] == "top_1_percent")
        self.assertEqual(top["top_molecules"], 1)
        self.assertEqual(top["selected_top_molecules"], 1)
        self.assertEqual(top["top_recall_percent"], 100.0)

    def test_correlations_identify_perfect_monotonic_relationship(self):
        first = np.array([1.0, 2.0, 2.0, 4.0])
        second = np.array([10.0, 20.0, 20.0, 40.0])
        pearson, spearman = benchmark.correlations(first, second)
        self.assertAlmostEqual(pearson, 1.0)
        self.assertAlmostEqual(spearman, 1.0)

    def test_fragment_score_uses_best_assignment_sum(self):
        scores = {
            "core": {"core": {1: {"score": 0.8}}},
            "first": {
                "a": {2: {"score": 0.7}},
                "b": {2: {"score": 0.2}},
            },
            "second": {
                "a": {3: {"score": 0.6}},
                "b": {3: {"score": 0.4}},
            },
        }
        score, orientation = benchmark.best_fragment_score(
            {"index": 1}, {"index": 2}, {"index": 3},
            scores, "core", "first", "second",
        )
        self.assertAlmostEqual(score, 1.9)
        self.assertEqual(orientation, "a-b")


if __name__ == "__main__":
    unittest.main()
