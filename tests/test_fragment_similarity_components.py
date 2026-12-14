from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = ROOT / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))
from fragment import similarity


class FragmentSimilarityComponentsTest(unittest.TestCase):
    def test_registry_calculates_raw_and_derived_components(self):
        candidate_sybyl = np.asarray([[1, 2, 0, 0], [1, 3, 0, 0]])
        sybyl_counts = np.asarray([
            np.bincount(row, minlength=len(similarity.SYBYL_ORDER))
            for row in candidate_sybyl
        ])
        context = {
            "indices": np.asarray([0, 1]),
            "query_sybyl": np.asarray([1, 2, 0, 0]),
            "query_embedding": np.asarray([1.0, 0.0]),
            "arthor_scores": np.asarray([1.0, 0.25]),
            "sybyl_counts": sybyl_counts,
            "sybyl_weights": np.sum(
                sybyl_counts * similarity.SYBYL_WEIGHTS, axis=1
            ),
            "embeddings": np.asarray([[1.0, 0.0], [0.6, 0.8]]),
        }
        scores = {}
        for name, definition in similarity.COMPONENTS.items():
            scores[name] = definition["calculate"](context, scores)

        self.assertEqual(set(scores), {"ecfp4", "sybyl", "wecfp4", "chemsailor"})
        self.assertAlmostEqual(scores["ecfp4"][0], 1.0)
        self.assertAlmostEqual(scores["sybyl"][0], 1.0)
        self.assertAlmostEqual(scores["wecfp4"][1], np.sqrt(
            scores["ecfp4"][1] * scores["sybyl"][1]
        ))
        self.assertTrue(np.allclose(scores["chemsailor"], [1.0, 0.36]))


if __name__ == "__main__":
    unittest.main()
