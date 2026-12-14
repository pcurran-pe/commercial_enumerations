from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "select_enumerations.py"
SPEC = importlib.util.spec_from_file_location("select_enumerations", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
selection = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(selection)


def hits(*values):
    return [{"index": value,
             "reactant_id": "ID%d" % value,
             "feature_index": value,
             "synthon": "C[*:1]",
             "component_scores": {"wecfp4": 0.8, "chemsailor": 0.2},
             "component_passes": {"wecfp4": True, "chemsailor": False},
             "combined_score": 1.1}
            for value in values]


class SelectEnumerationsTest(unittest.TestCase):
    def test_intersection_requires_same_reactant_to_match_both_fragments(self):
        result = selection.intersect_hits(hits(1, 2), hits(2, 3))
        self.assertEqual([row["index"] for row in result], [2])

    def test_select_hits_attaches_all_component_scores(self):
        rows = [{"index": value} for value in range(4)]
        components = {
            "ecfp4": np.asarray([0.4, 0.1, 0.4, 0.1]),
            "chemsailor": np.asarray([0.2, 0.9, 0.9, 0.2]),
        }
        decision = {
            "keep": np.asarray([True, True, True, False]),
            "combined_score": np.asarray([1.1, 1.2, 1.3, 0.5]),
            "component_passes": {
                "ecfp4": np.asarray([True, False, True, False]),
                "chemsailor": np.asarray([False, True, True, False]),
            },
        }
        result = selection.select_hits(
            rows,
            components,
            decision,
        )
        self.assertEqual([row["index"] for row in result], [0, 1, 2])
        self.assertEqual(result[2]["component_scores"]["chemsailor"], 0.9)
        self.assertTrue(result[2]["component_passes"]["ecfp4"])

    def test_factorized_sets_count_union_without_double_counting(self):
        roles = ["r1", "r2"]
        assignments = [
            {"r1": hits(1, 2), "r2": hits(10, 11)},
            {"r1": hits(2, 3), "r2": hits(11, 12)},
        ]
        self.assertEqual(selection.combination_count(assignments, roles), 7)

    def test_small_factorized_union_is_enumerated_exactly(self):
        roles = ["r1", "r2"]
        assignments = [
            {"r1": hits(1, 2), "r2": hits(10, 11)},
            {"r1": hits(2, 3), "r2": hits(11, 12)},
        ]
        combinations, exhaustive, total = selection.proxy_combinations(
            assignments, roles, limit=10, seed=7
        )
        self.assertTrue(exhaustive)
        self.assertEqual(total, 7)
        self.assertEqual(len(combinations), 7)

    def test_large_factorized_union_sampling_is_deterministic(self):
        roles = ["r1", "r2"]
        assignments = [{"r1": hits(*range(10)), "r2": hits(*range(20, 30))}]
        first, exhaustive, total = selection.proxy_combinations(
            assignments, roles, limit=15, seed=123
        )
        second, _, _ = selection.proxy_combinations(
            assignments, roles, limit=15, seed=123
        )
        self.assertFalse(exhaustive)
        self.assertEqual(total, 100)
        self.assertEqual(
            [[row["index"] for row in combination] for combination in first],
            [[row["index"] for row in combination] for combination in second],
        )


if __name__ == "__main__":
    unittest.main()
