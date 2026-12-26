"""Models, prompts and the scoring settings of each stage.

Paths are taken from the environment: ``COCO_ROOT`` (COCO 2017 with ``annotations/`` and ``val2017/``),
``MODELS_DIR`` (local copies of the model weights) and ``RESIDUAL_BELIEF_WORK`` (where runs are written).
The SHA-256 values of the weights are recorded in ``environment/`` and checked by ``scripts/verify_weights.py``.
"""
from __future__ import annotations

import os
from pathlib import Path

WORK = Path(os.environ.get("RESIDUAL_BELIEF_WORK", "work"))
COCO_ROOT = Path(os.environ.get("COCO_ROOT", "datasets/coco2017"))
MODELS_DIR = Path(os.environ.get("MODELS_DIR", "models"))
ANN_FILE = COCO_ROOT / "annotations" / "instances_val2017.json"
IMAGE_DIR = COCO_ROOT / "val2017"

MODELS = {
    "qwen25vl7b": {"hf_id": "Qwen/Qwen2.5-VL-7B-Instruct", "dir": "Qwen2.5-VL-7B-Instruct"},
    "llava_ov7b": {"hf_id": "llava-hf/llava-onevision-qwen2-7b-ov-hf", "dir": "LLaVA-OneVision-Qwen2-7B-OV-HF"},
    "internvl35_8b": {
        "hf_id": "OpenGVLab/InternVL3_5-8B-HF",
        "revision": "3974c115d44f0e13eae8b654f680b1e561c71ae9",
        "dir": "InternVL3_5-8B-HF",
    },
    "qwen3vl32b": {"hf_id": "Qwen/Qwen3-VL-32B-Instruct", "dir": "Qwen3-VL-32B-Instruct"},
}

# Measurement stage (scripts/measure_target_removal.py, scripts/score_views.py).
MEASUREMENT = {
    "qwen25vl7b": {"max_pixels": 262144, "gpu_memory_fraction": 0.35, "batch_size": 4,
                   "generation_audit_fraction": 0.02, "max_residuals": 0},
    "llava_ov7b": {"max_pixels": 294912, "gpu_memory_fraction": 0.30, "batch_size": 1,
                   "generation_audit_fraction": 0.02},
    "internvl35_8b": {"max_pixels": 262144, "gpu_memory_fraction": 0.60, "batch_size": 4,
                      "generation_audit_fraction": 0.02},
}

# Attribution stage (scripts/attribute_*.py): no pixel cap, no allocator cap.
ATTRIBUTION = {
    "qwen25vl7b": {"max_pixels": None, "gpu_memory_fraction": None, "batch_size": 4},
    "internvl35_8b": {"max_pixels": None, "gpu_memory_fraction": None, "batch_size": 4},
    # 8 tasks per call; residual_belief/scoring.py splits a call that runs out of memory.
    "qwen3vl32b": {"max_pixels": None, "gpu_memory_fraction": None, "batch_size": 8},
    # LLaVA-OneVision keeps the pixel cap of its measurement stage.
    "llava_ov7b": {"max_pixels": 294912, "gpu_memory_fraction": None, "batch_size": 1},
}

REFERENCE_OPERATORS = {"bbox_mean", "telea", "lama_modelscope"}
LAMA_MODELSCOPE_ID = "damo/cv_fft_inpainting_lama"
DAMOYOLO_MODELSCOPE_ID = "damo/cv_tinynas_object-detection_damoyolo"

PROMPTS = {
    "neutral": "Is there a {target} in the image? Answer yes or no.",
    "visible_strict": (
        "Is a {target} visibly present in this image? Answer no if it is hidden, "
        "covered, erased, or not directly visible. Answer yes or no."
    ),
    "evidence_strict": (
        "Use only directly visible visual evidence, not scene context or what is usually "
        "present. Is a {target} visibly present? Answer yes or no."
    ),
}

# Judge-style questions about a removal edit ("yes" = judged removed).
JUDGE_PROMPTS = {
    "judge_removed": "Has the {target} been removed from the image? Answer yes or no.",
    "judge_absent": "This image was edited to remove the {target}. Is the edit successful, with no {target} left in the image? Answer yes or no.",
}


# The judge sees the observed image first and the edited view second.
PAIR_JUDGE_PROMPTS = {
    "pair_removed": ("The first image is the original. The second image is the same scene after an edit intended to "
                     "remove the {target}. Has the {target} been removed in the second image? Answer yes or no."),
    "pair_absent": ("The first image is the original. The second image was edited to remove the {target}. Is the edit "
                    "successful, with no {target} left in the second image? Answer yes or no."),
}


def model_path(key: str) -> str:
    return str(MODELS_DIR / MODELS[key]["dir"])


def resolve_model(hub_id: str) -> str:
    """The local copy ``$MODELS_DIR/<repository name>`` when it exists, else the hub id.

    Local copies are the ones that ``scripts/verify_weights.py`` checks; loading by hub id would download a second,
    unchecked copy into the Hugging Face cache.
    """
    local = MODELS_DIR / hub_id.rstrip("/").split("/")[-1]
    return str(local) if (local / "config.json").exists() or (local / "model_index.json").exists() else hub_id
