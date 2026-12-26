from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from residual_belief.render.target_views import ErasureEngine, render_counterfactual_row


class CounterfactualRenderingTest(unittest.TestCase):
    def test_shape_destroying_views_and_lossless_invariance(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image = np.full((64, 64, 3), 220, dtype=np.uint8)
            image[16:36, 10:28] = [220, 30, 30]
            image[38:54, 42:58] = [30, 30, 220]
            image_path = root / "source.png"
            Image.fromarray(image).save(image_path)
            target = {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "area": 20 * 18,
                "bbox": [10, 16, 18, 20],
                "iscrowd": 0,
                "segmentation": [[10, 16, 28, 16, 28, 36, 10, 36]],
            }
            residual = {
                "id": 2,
                "image_id": 1,
                "category_id": 2,
                "area": 16 * 16,
                "bbox": [42, 38, 16, 16],
                "iscrowd": 0,
                "segmentation": [[42, 38, 58, 38, 58, 54, 42, 54]],
            }
            row = {
                "row_id": "1_1",
                "image_id": 1,
                "image_path": str(image_path),
                "target_annotation_id": 1,
                "target_category": "red object",
                "target_annotation": target,
                "residual_annotations": [residual],
                "residual_object_classes": ["blue object"],
            }
            records = render_counterfactual_row(
                row,
                root / "views",
                ErasureEngine("bbox_mean"),
                max_residuals=1,
                include_pairs=False,
            )
            by_type = {record["view_type"]: record for record in records}
            expected = {
                "observed",
                "target_crop",
                "target_erased",
                "target_matched_random_edit",
                "wrong_object_erased",
                "residual_ablation",
                "matched_random_ablation",
            }
            self.assertEqual(expected, set(by_type))
            observed = np.asarray(Image.open(by_type["observed"]["path"]).convert("RGB"))
            for view_type in expected - {"observed", "target_crop"}:
                record = by_type[view_type]
                edited = np.asarray(Image.open(record["path"]).convert("RGB"))
                mask = np.asarray(Image.open(record["mask_path"]).convert("L")) > 0
                self.assertEqual(0, int(np.abs(edited[~mask].astype(int) - observed[~mask]).max()))
                self.assertGreater(int(mask.sum()), 0)
            self.assertGreaterEqual(
                by_type["target_erased"]["edited_pixels"],
                by_type["target_erased"]["source_mask_pixels"],
            )
            self.assertEqual(
                0.0,
                by_type["target_matched_random_edit"][
                    "control_overlaps_annotated_fraction"
                ],
            )
            self.assertEqual(
                0.0,
                by_type["wrong_object_erased"]["wrong_target_overlap_fraction"],
            )
            self.assertEqual(
                0.0,
                by_type["matched_random_ablation"][
                    "control_overlaps_annotated_fraction"
                ],
            )

    def test_telea_is_composited_only_inside_effective_mask(self) -> None:
        rng = np.random.default_rng(20260810)
        image = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
        mask = np.zeros((64, 64), dtype=bool)
        mask[20:32, 24:38] = True
        edited, effective = ErasureEngine("telea").erase(image, mask)
        np.testing.assert_array_equal(edited[~effective], image[~effective])
        self.assertGreater(int(effective.sum()), int(mask.sum()))


if __name__ == "__main__":
    unittest.main()
