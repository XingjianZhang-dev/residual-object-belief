"""Removal verification by detectors and a segmenter.

Rules:

* DAMO-YOLO (``damo/cv_tinynas_object-detection_damoyolo``, ModelScope):
  the reference rule of ``check_removal_with_detector.py`` - the target is
  detected when any detection with the target's COCO label (reference alias
  table) scores at least 0.30 anywhere in the image.
* OWLv2 (``google/owlv2-base-patch16-ensemble``, open vocabulary): query
  ``"a photo of a {category}"``; detected when a box for the query scores at
  least 0.30 anywhere in the image.
* Mask2Former COCO panoptic (``facebook/mask2former-swin-large-coco-panoptic``):
  detected when a segment of the target's category covers at least 10% of the
  target's original (dilated) region or has at least 20% of its own area
  inside that region.

A view is a verified removal when no verifier detects the target in it.
Thresholds were fixed before any data; DAMO-YOLO's is the reference one.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from residual_belief import configs

SCORE_THRESHOLD = 0.30
SEG_COVER_TARGET = 0.10
SEG_INSIDE_SHARE = 0.20

ALIASES = {
    "motorcycle": {"motorcycle", "motorbike"},
    "airplane": {"airplane", "aeroplane"},
    "couch": {"couch", "sofa"},
    "tv": {"tv", "television", "tv monitor"},
    "cell phone": {"cell phone", "mobile phone", "phone"},
    "dining table": {"dining table", "table"},
    "potted plant": {"potted plant", "plant"},
}


def normalize_label(value: Any) -> str:
    return str(value).strip().lower().replace("_", " ")


def matches_target(label: Any, target: str) -> bool:
    return normalize_label(label) in ALIASES.get(target.lower(), {target.lower()})


class DamoYolo:
    name = "damoyolo"

    def __init__(self, model_dir: str):
        from modelscope.pipelines import pipeline
        from modelscope.utils.constant import Tasks

        self.pipe = pipeline(Tasks.image_object_detection, model=model_dir, trust_remote_code=True)

    def detect(self, path: str, target: str, region: np.ndarray | None = None) -> dict[str, Any]:
        from modelscope.outputs import OutputKeys

        result = self.pipe(path)
        labels = list(result.get(OutputKeys.LABELS, []))
        scores = [float(s) for s in result.get(OutputKeys.SCORES, [])]
        best = max((s for l, s in zip(labels, scores) if matches_target(l, target)), default=0.0)
        return {"score": best, "detected": best >= SCORE_THRESHOLD}


class OwlV2:
    name = "owlv2"

    def __init__(self, model_id: str = "google/owlv2-base-patch16-ensemble", revision: str | None = None, device: str = "cuda"):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        self.torch = torch
        self.device = device
        model_id = configs.resolve_model(model_id)
        self.processor = Owlv2Processor.from_pretrained(model_id, revision=revision)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_id, revision=revision).to(device).eval()

    def detect(self, path: str, target: str, region: np.ndarray | None = None) -> dict[str, Any]:
        from PIL import Image

        image = Image.open(path).convert("RGB")
        inputs = self.processor(text=[[f"a photo of a {target}"]], images=image, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            outputs = self.model(**inputs)
        size = max(image.size)  # OWLv2 pads to a square; boxes refer to the padded square
        sizes = self.torch.tensor([[size, size]], device=self.device)
        result = self.processor.post_process_object_detection(outputs=outputs, threshold=0.0, target_sizes=sizes)[0]
        scores = result["scores"].float().cpu().numpy()
        best = float(scores.max()) if scores.size else 0.0
        return {"score": best, "detected": best >= SCORE_THRESHOLD}


class Mask2FormerPanoptic:
    name = "mask2former"

    def __init__(self, model_id: str = "facebook/mask2former-swin-large-coco-panoptic", revision: str | None = None, device: str = "cuda"):
        import torch
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

        self.torch = torch
        self.device = device
        model_id = configs.resolve_model(model_id)
        self.processor = AutoImageProcessor.from_pretrained(model_id, revision=revision)
        self.model = Mask2FormerForUniversalSegmentation.from_pretrained(model_id, revision=revision).to(device).eval()
        self.id2label = {int(k): normalize_label(v) for k, v in self.model.config.id2label.items()}

    def detect(self, path: str, target: str, region: np.ndarray | None = None) -> dict[str, Any]:
        from PIL import Image

        if region is None:
            raise ValueError("Mask2Former verification needs the target region")
        image = Image.open(path).convert("RGB")
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            outputs = self.model(**inputs)
        result = self.processor.post_process_panoptic_segmentation(outputs, target_sizes=[image.size[::-1]])[0]
        segmentation = result["segmentation"].cpu().numpy()
        best_cover, best_inside = 0.0, 0.0
        region_area = max(1, int(region.sum()))
        for info in result["segments_info"]:
            if not matches_target(self.id2label.get(int(info["label_id"]), ""), target):
                continue
            segment = segmentation == info["id"]
            overlap = int((segment & region).sum())
            best_cover = max(best_cover, overlap / region_area)
            best_inside = max(best_inside, overlap / max(1, int(segment.sum())))
        detected = best_cover >= SEG_COVER_TARGET or best_inside >= SEG_INSIDE_SHARE
        return {"score": max(best_cover, best_inside), "cover": best_cover, "inside": best_inside, "detected": detected}
