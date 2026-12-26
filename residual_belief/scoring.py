"""Scorer construction and a deterministic mock for CPU plumbing tests."""
from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np
from PIL import Image

from residual_belief import configs, stages


# Models whose calls are split and repeated when a call runs out of GPU memory: only the 32B model.
OOM_SAFE_MODELS = {"qwen3vl32b"}


def _is_out_of_memory(error: BaseException) -> bool:
    return type(error).__name__ == "OutOfMemoryError" or "out of memory" in str(error).lower()


class OomSafeScorer:
    """A scorer whose call is split in two and scored again when it runs out of GPU memory.

    The halves keep the order of the items, so the caller receives one result per item in the order it
    asked for. A call of one item that runs out of memory raises, as before. Every other attribute and
    every other error is the wrapped scorer's.
    """

    def __init__(self, model: Any):
        self._model = model
        self.oom_splits = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)

    def _call(self, method: str, image_paths: list, prompts: list, **kwargs) -> list:
        failed = False
        try:
            return list(getattr(self._model, method)(image_paths, prompts, **kwargs))
        except Exception as error:  # noqa: BLE001 - only an out-of-memory error with more than one item is handled
            if not _is_out_of_memory(error) or len(image_paths) <= 1:
                raise
            failed = True
        if failed:  # outside the except block, so the failed call's tensors can be freed
            import gc

            gc.collect()
            try:
                import torch

                torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001 - no torch or no GPU (tests)
                pass
            self.oom_splits += 1
            half = len(image_paths) // 2
            print(f"out of GPU memory at {len(image_paths)} items: split into {half} and {len(image_paths) - half}", flush=True)
            return (self._call(method, image_paths[:half], prompts[:half], **kwargs)
                    + self._call(method, image_paths[half:], prompts[half:], **kwargs))
        return []

    def score_batch(self, image_paths, prompts):
        return self._call("score_batch", list(image_paths), list(prompts))

    def generate_batch(self, image_paths, prompts, **kwargs):
        return self._call("generate_batch", list(image_paths), list(prompts), **kwargs)


def make_scorer(model_key: str, stage: str, local_files_only: bool = True):
    """Reference ``ScoredHfVLM`` with the reference settings of ``stage``."""
    settings = (configs.MEASUREMENT if stage == "measurement" else configs.ATTRIBUTION)[model_key]
    module = stages.scorer_module()
    scorer = module.ScoredHfVLM(
        configs.model_path(model_key),
        local_files_only=local_files_only,
        max_pixels=settings["max_pixels"],
        gpu_memory_fraction=settings["gpu_memory_fraction"],
    )
    if model_key in OOM_SAFE_MODELS:
        scorer = OomSafeScorer(scorer)
    return scorer, settings


class MockScorer:
    """Deterministic stand-in with the ``score_batch`` interface (CPU tests only).

    log-odds = 4 - 12 * (share of pixels equal to the image's median colour)
               + 0.5 * (hash of path and prompt mapped to [-1, 1]).
    Box replacement writes the median colour, so removals lower the score in a
    way that depends on the edited area, which is enough to exercise every
    merge and every statistic of the analysis code.
    """

    answer_token_ids = {"yes": [0], "no": [1]}

    def score_batch(self, image_paths: list[str], prompts: list[str]) -> list[dict[str, Any]]:
        results = []
        for path, prompt in zip(image_paths, prompts):
            image = np.asarray(Image.open(path).convert("RGB"))
            fill = np.median(image.reshape(-1, 3), axis=0)
            share = float((np.abs(image.astype(np.int16) - fill[None, None, :]).max(axis=2) <= 2).mean())
            noise = int(hashlib.sha256(f"{path}|{prompt}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF * 2 - 1
            log_odds = 4.0 - 12.0 * share + 0.5 * noise
            results.append({
                "p_yes": 1.0 / (1.0 + math.exp(-log_odds)),
                "yes_no_log_odds": log_odds,
                "yes_logit_group": log_odds / 2,
                "no_logit_group": -log_odds / 2,
                "answer_token_ids": self.answer_token_ids,
            })
        return results

    def generate_batch(self, image_paths: list[str], prompts: list[str], max_new_tokens: int = 4) -> list[str]:
        return ["yes" if r["p_yes"] >= 0.5 else "no" for r in self.score_batch(image_paths, prompts)]
