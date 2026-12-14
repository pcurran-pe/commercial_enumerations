from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from fragment import proxy


class FakeFragmentEngine(object):
    embeddings = np.asarray([
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
    ], dtype=np.float32)

    def embedding_for_smiles(self, smiles):
        return np.asarray([1.0, 1.0], dtype=np.float32)


class FragmentProxyTest(unittest.TestCase):
    def test_proxy_similarity_uses_sum_of_fragment_embeddings(self):
        scorer = proxy.ProxyScorer(FakeFragmentEngine(), "CC")
        combinations = [
            ({"feature_index": 0}, {"feature_index": 1}),
            ({"feature_index": 0}, {"feature_index": 0}),
        ]
        scores = scorer.score(combinations, {"proxy_sim"})["proxy_sim"]
        self.assertTrue(np.allclose(scores, [1.0, 0.5]))

    def test_attachment_atoms_are_removed_from_proxy_product(self):
        rows = [{"synthon": "CC[*:1]"}, {"synthon": "N[*:2]"}]
        self.assertEqual(proxy.disconnected_proxy_smiles(rows), "CC.N")


if __name__ == "__main__":
    unittest.main()
