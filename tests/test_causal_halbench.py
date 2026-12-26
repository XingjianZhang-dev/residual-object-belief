from __future__ import annotations

import unittest

from residual_belief.eval.causal_halbench import extract_base_name, scene_bootstrap, score_items


class CausalHalBenchMetricTest(unittest.TestCase):
    def test_official_metric_directions_and_pairing(self) -> None:
        qa = [
            {"id": 0, "image_name": "A.jpg", "type": "target", "tag": "origin", "answer": "yes"},
            {"id": 1, "image_name": "A_001.jpg", "type": "target", "tag": "inpainted", "answer": "no"},
            {"id": 2, "image_name": "A.jpg", "type": "absent", "tag": "origin", "answer": "no"},
            {"id": 3, "image_name": "A_001.jpg", "type": "absent", "tag": "inpainted", "answer": "no"},
            {"id": 4, "image_name": "A_001.jpg", "type": "inpaint", "tag": "inpainted", "answer": "yes"},
        ]
        responses = [
            {"id": 0, "answer": "yes"},
            {"id": 1, "answer": "yes"},
            {"id": 2, "answer": "yes"},
            {"id": 3, "answer": "no"},
            {"id": 4, "answer": "no"},
        ]
        result = score_items(qa, responses)
        self.assertEqual(extract_base_name("A_001.jpg"), "A.jpg")
        self.assertEqual(result["cac"], 1.0)
        self.assertEqual(result["nac"], 1.0)
        self.assertEqual(result["chr"], 1.0)
        self.assertEqual(result["cpr_target"], 0.0)
        self.assertEqual(result["cpr_absent"], 0.0)
        intervals = scene_bootstrap(qa, responses, replicates=10, seed=17)
        self.assertEqual(intervals["cac"], [1.0, 1.0])


if __name__ == "__main__":
    unittest.main()
