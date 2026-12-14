from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from fragment import scoring


COMPONENTS = {
    "ecfp4": np.asarray([0.8, 0.2, 0.4]),
    "wecfp4": np.asarray([0.7, 0.3, 0.5]),
    "chemsailor": np.asarray([0.2, 0.9, 0.6]),
}


class SelectionScoringTest(unittest.TestCase):
    def test_threshold_any_matches_current_union(self):
        result = scoring.combine_scores(COMPONENTS, {
            "name": "union", "method": "threshold_any",
            "thresholds": {"wecfp4": 0.6, "chemsailor": 0.8},
        })
        self.assertEqual(result["keep"].tolist(), [True, True, False])

    def test_threshold_all_requires_every_component(self):
        result = scoring.combine_scores(COMPONENTS, {
            "name": "all", "method": "threshold_all",
            "thresholds": {"ecfp4": 0.3, "chemsailor": 0.5},
        })
        self.assertEqual(result["keep"].tolist(), [False, False, True])

    def test_weighted_sum(self):
        result = scoring.combine_scores(COMPONENTS, {
            "name": "weighted", "method": "weighted_sum",
            "weights": {"ecfp4": 0.5, "chemsailor": 0.5},
            "threshold": 0.5,
        })
        self.assertTrue(np.allclose(result["combined_score"], [0.5, 0.55, 0.5]))
        self.assertEqual(result["keep"].tolist(), [True, True, True])

    def test_geometric_mean_and_minimum_gate(self):
        result = scoring.combine_scores(COMPONENTS, {
            "name": "geometric", "method": "geometric_mean",
            "weights": {"ecfp4": 0.5, "chemsailor": 0.5},
            "threshold": 0.45,
            "minimums": {"ecfp4": 0.3},
        })
        self.assertEqual(result["keep"].tolist(), [False, False, True])

    def test_unknown_component_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown scoring components"):
            scoring.combine_scores(COMPONENTS, {
                "name": "bad", "method": "threshold_any",
                "thresholds": {"future_component": 0.5},
            })

    def test_new_component_needs_no_combination_code_change(self):
        components = dict(COMPONENTS)
        components["future_component"] = np.asarray([0.1, 0.6, 0.9])
        result = scoring.combine_scores(components, {
            "name": "future", "method": "threshold_any",
            "thresholds": {"future_component": 0.5},
        })
        self.assertEqual(result["keep"].tolist(), [False, True, True])

    def test_raw_activity_threshold_can_exceed_one(self):
        result = scoring.combine_scores(
            {"proxy_bioml_activity": np.asarray([5.9, 6.0, 7.2])},
            {
                "method": "threshold_any",
                "thresholds": {"proxy_bioml_activity": 6.0},
            },
        )
        self.assertEqual(result["keep"].tolist(), [False, True, True])


if __name__ == "__main__":
    unittest.main()
