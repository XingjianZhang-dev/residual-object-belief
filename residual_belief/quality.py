"""Edit-quality measures for removal views and their controls (attribution, measurement audit).

CPU measures (numpy/scipy), computed on the decoded image files the VLM sees:

* ``mean_change_in_edit``  mean RGB distance between edited and base image
  inside the declared edit region.
* ``seam_added_gradient``  mean luminance gradient (unit-step normalised
  Sobel) on a 3-pixel band straddling the edit boundary, edited minus base:
  the edge energy the edit adds at its seam.
* ``ring_ssim``            mean SSIM (Gaussian window, sigma 1.5, on
  luminance) over a ring around the edit of width
  ``max(3, round(0.1 * sqrt(edit area)))`` pixels.
* ``inner_ssim``           mean SSIM inside the edit.
* ``changed_outside_frac`` share of pixels outside the edit that changed
  (non-zero only through re-encoding or a non-local operator).

GPU measures (computed in a separate pass by ``scripts/measure_edit_quality.py``):

* ``ring_lpips``           LPIPS (AlexNet) between base and edited crops
  around the edit (the edit's box grown by the ring width).
* ``feature_drift``        1 - cosine similarity of DINOv2 image embeddings
  of base and edited image (an encoder independent of the VLM).
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage


def _luminance(image: np.ndarray) -> np.ndarray:
    rgb = image.astype(np.float64)
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def _gradient(luminance: np.ndarray) -> np.ndarray:
    return np.hypot(ndimage.sobel(luminance, axis=1), ndimage.sobel(luminance, axis=0)) / 4.0


def ssim_map(a: np.ndarray, b: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    """Standard SSIM map (Wang et al. 2004) on 8-bit luminance."""
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    mu_a = ndimage.gaussian_filter(a, sigma)
    mu_b = ndimage.gaussian_filter(b, sigma)
    var_a = ndimage.gaussian_filter(a * a, sigma) - mu_a**2
    var_b = ndimage.gaussian_filter(b * b, sigma) - mu_b**2
    cov = ndimage.gaussian_filter(a * b, sigma) - mu_a * mu_b
    return ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2))


def ring_width(edit_mask: np.ndarray) -> int:
    return max(3, int(round(0.1 * float(np.sqrt(max(1, int(edit_mask.sum())))))))


def ring_mask(edit_mask: np.ndarray, width: int | None = None) -> np.ndarray:
    width = ring_width(edit_mask) if width is None else width
    distance = ndimage.distance_transform_edt(~edit_mask)
    return (distance > 0) & (distance <= width)


def seam_band(edit_mask: np.ndarray) -> np.ndarray:
    grown = ndimage.binary_dilation(edit_mask, iterations=1)
    shrunk = ndimage.binary_erosion(edit_mask, iterations=1, border_value=0)
    return grown & ~shrunk


def edit_quality(base: np.ndarray, edited: np.ndarray, edit_mask: np.ndarray) -> dict[str, Any]:
    """CPU edit-quality measures; ``base`` and ``edited`` are uint8 RGB arrays."""
    if base.shape != edited.shape:
        raise ValueError(f"shape mismatch {base.shape} vs {edited.shape}")
    edit_mask = edit_mask.astype(bool)
    area = int(edit_mask.sum())
    if area == 0:
        return {"edit_area": 0}
    diff = edited.astype(np.int32) - base.astype(np.int32)
    distance = np.sqrt((diff.astype(np.float64) ** 2).sum(axis=2))
    changed = (diff != 0).any(axis=2)
    lum_base, lum_edit = _luminance(base), _luminance(edited)
    band = seam_band(edit_mask)
    ring = ring_mask(edit_mask)
    ssim = ssim_map(lum_base, lum_edit)
    outside = ~edit_mask
    ys, xs = np.where(edit_mask)
    return {
        "edit_area": area,
        "edit_bbox": [int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1],
        "mean_change_in_edit": float(distance[edit_mask].mean()),
        "seam_added_gradient": float(_gradient(lum_edit)[band].mean() - _gradient(lum_base)[band].mean()),
        "ring_ssim": float(ssim[ring].mean()) if ring.any() else float("nan"),
        "inner_ssim": float(ssim[edit_mask].mean()),
        "changed_outside_frac": float(changed[outside].mean()) if outside.any() else 0.0,
        "ring_width": ring_width(edit_mask),
    }


def crop_box(edit_mask: np.ndarray, grow: int) -> tuple[int, int, int, int]:
    ys, xs = np.where(edit_mask)
    height, width = edit_mask.shape
    return (
        max(0, int(ys.min()) - grow),
        min(height, int(ys.max()) + 1 + grow),
        max(0, int(xs.min()) - grow),
        min(width, int(xs.max()) + 1 + grow),
    )


class GpuQuality:
    """LPIPS and DINOv2 drift; models are loaded lazily on the machine."""

    def __init__(self, device: str = "cuda", dino_id: str = "facebook/dinov2-base", dino_revision: str | None = None):
        import lpips  # noqa: WPS433 (runtime dependency of the machine only)
        import torch
        from transformers import AutoImageProcessor, AutoModel

        self.torch = torch
        self.device = device
        self.lpips = lpips.LPIPS(net="alex").to(device).eval()
        from residual_belief import configs

        dino_id = configs.resolve_model(dino_id)
        self.processor = AutoImageProcessor.from_pretrained(dino_id, revision=dino_revision)
        self.dino = AutoModel.from_pretrained(dino_id, revision=dino_revision).to(device).eval()
        self.dino_id = dino_id

    def ring_lpips(self, base: np.ndarray, edited: np.ndarray, edit_bbox: list[int], width: int) -> float:
        """LPIPS on the edit's box grown by the ring width (same ring as ``ring_ssim``)."""
        torch = self.torch
        height, w_img = base.shape[:2]
        y1, y2, x1, x2 = edit_bbox
        y1, y2 = max(0, y1 - width), min(height, y2 + width)
        x1, x2 = max(0, x1 - width), min(w_img, x2 + width)
        a, b = base[y1:y2, x1:x2], edited[y1:y2, x1:x2]
        pad_y, pad_x = max(0, 32 - a.shape[0]), max(0, 32 - a.shape[1])
        if pad_y or pad_x:
            pads = ((0, pad_y), (0, pad_x), (0, 0))
            a, b = np.pad(a, pads, mode="edge"), np.pad(b, pads, mode="edge")

        def to_tensor(x: np.ndarray):
            t = torch.from_numpy(x.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1)[None]
            return t.to(self.device)

        with torch.inference_mode():
            return float(self.lpips(to_tensor(a), to_tensor(b)).item())

    def embeddings(self, images: list[np.ndarray]) -> np.ndarray:
        torch = self.torch
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            output = self.dino(**inputs)
        pooled = output.pooler_output if getattr(output, "pooler_output", None) is not None else output.last_hidden_state[:, 0]
        pooled = torch.nn.functional.normalize(pooled.float(), dim=-1)
        return pooled.cpu().numpy()

    def feature_drift(self, base: np.ndarray, edited: np.ndarray) -> float:
        emb = self.embeddings([base, edited])
        return float(1.0 - (emb[0] * emb[1]).sum())
