"""The fourth, photorealistic removal operator.

``PhotorealEngine`` has the interface the reference measurement-stage renderer expects of
``ErasureEngine`` (``effective_mask(mask)`` and ``erase(image, mask)`` returning
``(image, declared_edit_mask)``), so ``render_counterfactual_row`` renders the
target-removed view, the matched-area edit and the wrong-object removal with
it exactly as it does for box replacement, Telea and LaMa.

The object mask handed to the remover is the reference dilated mask
(``dilate_mask``, fraction 0.04, radius >= 3), the same footprint Telea and
LaMa fill.  Two compositing rules are available:

* ``dilated_mask`` (RORem): generated pixels are copied into the dilated mask
  only, as the reference Telea and LaMa operators do.
* ``effect`` (ObjectClear): generated pixels are also copied into the
  connected regions that the remover itself changed by at least
  ``EFFECT_TAU`` grey levels and that touch the dilated mask, inside the
  mask's box grown by 100% of its size per side.  This keeps the removal of shadows and
  reflections, which lie outside the object mask, while every pixel outside
  the declared edit stays bit-identical to the input.

Backends are loaded lazily and only on the machine.  ``FakeBackend`` exists
for CPU tests of the plumbing; it is never a valid operator for results.
"""
from __future__ import annotations

import hashlib
from typing import Any, Protocol

import numpy as np
from scipy import ndimage

from residual_belief import stages

EFFECT_TAU = 16
EFFECT_OPEN_ITERATIONS = 1
EFFECT_WINDOW_GROW = 1.0


class RemovalBackend(Protocol):
    name: str

    def remove(self, image: np.ndarray, mask: np.ndarray, seed: int) -> np.ndarray:
        """Return an HxWx3 uint8 image of the input's size with the mask region removed."""


def call_seed(image: np.ndarray, mask: np.ndarray) -> int:
    """Deterministic per-call seed from the inputs (no hidden global state)."""
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(mask.astype(np.uint8)).tobytes())
    digest.update(str(image.shape).encode())
    digest.update(np.ascontiguousarray(image[::7, ::7]).tobytes())
    return int(digest.hexdigest()[:8], 16)


def effect_region(image: np.ndarray, generated: np.ndarray, dilated: np.ndarray) -> np.ndarray:
    """Dilated mask plus the remover's own nearby changes (shadows, reflections)."""
    change = np.abs(generated.astype(np.int16) - image.astype(np.int16)).max(axis=2) >= EFFECT_TAU
    if EFFECT_OPEN_ITERATIONS:
        change = ndimage.binary_opening(change, iterations=EFFECT_OPEN_ITERATIONS)
    ys, xs = np.where(dilated)
    height, width = dilated.shape
    grow_y = int(round((ys.max() - ys.min() + 1) * EFFECT_WINDOW_GROW))
    grow_x = int(round((xs.max() - xs.min() + 1) * EFFECT_WINDOW_GROW))
    window = np.zeros_like(dilated)
    window[
        max(0, ys.min() - grow_y) : min(height, ys.max() + 1 + grow_y),
        max(0, xs.min() - grow_x) : min(width, xs.max() + 1 + grow_x),
    ] = True
    candidate = (change & window) | dilated
    labels, _ = ndimage.label(candidate)
    keep = np.unique(labels[dilated])
    keep = keep[keep > 0]
    return np.isin(labels, keep)


class PhotorealEngine:
    """Duck-typed replacement for the reference ``ErasureEngine``."""

    def __init__(self, backend: RemovalBackend, region: str, dilation_fraction: float = 0.04):
        if region not in {"dilated_mask", "effect"}:
            raise ValueError(region)
        self.backend = backend
        self.region = region
        self.dilation_fraction = dilation_fraction
        self.mode = f"photoreal_{backend.name}"
        self._renderer = stages.target_renderer()
        self.last_call: dict[str, Any] = {}

    def effective_mask(self, mask: np.ndarray) -> np.ndarray:
        return self._renderer.dilate_mask(mask, self.dilation_fraction)

    def erase(self, image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dilated = self.effective_mask(mask)
        if not dilated.any():
            return image.copy(), dilated
        seed = call_seed(image, dilated)
        generated = self.backend.remove(image, dilated, seed)
        if generated.shape != image.shape or generated.dtype != np.uint8:
            raise ValueError(f"backend returned {generated.shape} {generated.dtype}, expected {image.shape} uint8")
        declared = dilated if self.region == "dilated_mask" else effect_region(image, generated, dilated)
        out = image.copy()
        out[declared] = generated[declared]
        self.last_call = {
            "seed": seed,
            "dilated_pixels": int(dilated.sum()),
            "declared_pixels": int(declared.sum()),
            "effect_pixels_outside_dilated": int((declared & ~dilated).sum()),
        }
        return out, declared


class FakeBackend:
    """CPU stand-in (OpenCV Navier-Stokes inpainting) for plumbing tests only."""

    name = "fake_ns"

    def remove(self, image: np.ndarray, mask: np.ndarray, seed: int) -> np.ndarray:
        import cv2

        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        result = cv2.inpaint(bgr, mask.astype(np.uint8) * 255, 3, cv2.INPAINT_NS)
        return cv2.cvtColor(result, cv2.COLOR_BGR2RGB)


class RORemBackend:
    """RORem (Li et al., CVPR 2025; Apache-2.0), diffusers SDXL inpainting.

    Settings follow the repository's diffusers example: 512x512 input, empty
    prompt, guidance 1.0, 50 steps, strength 0.99.  The repository's own mask
    dilation (``dilate_size``) is not applied: the reference dilated mask is
    passed instead, so the footprint equals Telea's and LaMa's.
    """

    name = "rorem"

    def __init__(self, model_id: str = "LetsThink/RORem", revision: str | None = None,
                 steps: int = 50, guidance: float = 1.0, strength: float = 0.99,
                 resolution: int = 512, device: str = "cuda"):
        import torch
        from diffusers import AutoPipelineForInpainting

        self.torch = torch
        self.device = device
        self.settings = {"model_id": model_id, "revision": revision, "steps": steps,
                         "guidance": guidance, "strength": strength, "resolution": resolution}
        from residual_belief import configs

        model_id = configs.resolve_model(model_id)
        self.settings["model_path"] = model_id
        # The RORem repository ships plain fp16 safetensors (no ".fp16" variant files), so no
        # variant is requested; torch_dtype keeps the pipeline in fp16.
        self.pipe = AutoPipelineForInpainting.from_pretrained(
            model_id, revision=revision, torch_dtype=torch.float16
        ).to(device)
        self.pipe.set_progress_bar_config(disable=True)

    def remove(self, image: np.ndarray, mask: np.ndarray, seed: int) -> np.ndarray:
        from PIL import Image

        s = self.settings
        height, width = image.shape[:2]
        size = (s["resolution"], s["resolution"])
        source = Image.fromarray(image).resize(size, Image.BICUBIC)
        mask_image = Image.fromarray(mask.astype(np.uint8) * 255).resize(size, Image.NEAREST)
        generator = self.torch.Generator(device=self.device).manual_seed(seed)
        result = self.pipe(
            prompt="", image=source, mask_image=mask_image, height=size[1], width=size[0],
            guidance_scale=s["guidance"], num_inference_steps=s["steps"], strength=s["strength"],
            generator=generator,
        ).images[0]
        return np.asarray(result.convert("RGB").resize((width, height), Image.BICUBIC), dtype=np.uint8)


class ObjectClearBackend:
    """ObjectClear (Zhao et al., CVPR 2026; NTU S-Lab License 1.0, non-commercial).

    Mirrors the repository's ``inference_objectclear.py`` (commit c052d91): weights ``jixin0101/ObjectClear`` loaded with
    ``ObjectClearPipeline.from_pretrained_with_custom_modules`` in fp16, the
    repository's ``resize_by_short_side`` (short side to 512 only when it is
    larger; sides rounded up to multiples of 16; bicubic image, nearest mask),
    prompt ``"remove the instance of object"``, 20 steps, guidance 2.5,
    attention-guided fusion on, output resized back with PIL's default filter.
    """

    name = "objectclear"

    def __init__(self, repo_dir: str, model_id: str = "jixin0101/ObjectClear", revision: str | None = None,
                 steps: int = 20, guidance: float = 2.5, short_side: int = 512, fp16: bool = True,
                 device: str = "cuda", cache_dir: str | None = None):
        import sys

        import torch

        if repo_dir not in sys.path:
            sys.path.insert(0, repo_dir)
        from objectclear.pipelines import ObjectClearPipeline  # repository code
        from objectclear.utils import resize_by_short_side  # repository's own resizing

        self.torch = torch
        self.device = device
        self.resize_by_short_side = resize_by_short_side
        self.settings = {"model_id": model_id, "revision": revision, "steps": steps,
                         "guidance": guidance, "short_side": short_side, "fp16": fp16}
        kwargs: dict[str, Any] = {
            "torch_dtype": torch.float16 if fp16 else torch.float32,
            "variant": "fp16" if fp16 else None,
            "apply_attention_guided_fusion": True,
            "cache_dir": cache_dir,
        }
        if revision:
            kwargs["revision"] = revision
        self.pipe = ObjectClearPipeline.from_pretrained_with_custom_modules(model_id, **kwargs).to(device)

    def remove(self, image: np.ndarray, mask: np.ndarray, seed: int) -> np.ndarray:
        from PIL import Image

        s = self.settings
        height, width = image.shape[:2]
        # As in inference_objectclear.py: images whose short side is below 512 (most of COCO) are
        # not upscaled; both sides are rounded up to multiples of 16.
        source = self.resize_by_short_side(Image.fromarray(image), s["short_side"], resample=Image.BICUBIC)
        mask_image = self.resize_by_short_side(Image.fromarray(mask.astype(np.uint8) * 255).convert("L"),
                                               s["short_side"], resample=Image.NEAREST)
        w, h = source.size
        generator = self.torch.Generator(device=self.device).manual_seed(seed)
        result = self.pipe(
            prompt="remove the instance of object", image=source, mask_image=mask_image,
            generator=generator, num_inference_steps=s["steps"], guidance_scale=s["guidance"],
            height=h, width=w, return_attn_map=False,
        )
        images = getattr(result, "images", None)
        if images is None:
            images = result[0]
        # The script resizes back with PIL's default filter; so does this wrapper.
        return np.asarray(images[0].resize((width, height)).convert("RGB"), dtype=np.uint8)


def make_engine(name: str, **kwargs: Any) -> PhotorealEngine:
    if name == "rorem":
        return PhotorealEngine(RORemBackend(**kwargs), region="dilated_mask")
    if name == "objectclear":
        return PhotorealEngine(ObjectClearBackend(**kwargs), region="effect")
    if name == "fake_ns":
        return PhotorealEngine(FakeBackend(), region="dilated_mask")
    raise ValueError(f"unknown photoreal operator {name}")
