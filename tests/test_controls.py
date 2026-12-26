"""Unit tests of the control placement and of the photorealistic compositing rule, on synthetic inputs."""
from __future__ import annotations

import math

import numpy as np

from residual_belief import analysis, localstats, stages


def test_effect_region():
    from residual_belief import photoreal

    image = np.full((80, 80, 3), 120, dtype=np.uint8)
    dilated = np.zeros((80, 80), dtype=bool)
    dilated[30:40, 30:40] = True
    generated = image.copy()
    generated[30:40, 30:40] = 10          # removal inside the mask
    generated[40:52, 30:40] = 200         # adjacent "shadow" change, touches the mask, inside the window
    generated[52:58, 30:40] = 200         # its continuation beyond the window (box + 100% per side)
    generated[22:26, 44:48] = 200         # disconnected change inside the window
    generated[2:6, 70:76] = 200           # far change, outside the window
    region = photoreal.effect_region(image, generated, dilated)
    assert region[30:40, 30:40].all() and region[40:50, 30:40].all()
    assert not region[50:58, 30:40].any() and not region[22:26, 44:48].any() and not region[2:6, 70:76].any()


def test_localstats_rect_matches_bbox_mask():
    renderer = stages.object_renderer()
    rng = np.random.default_rng(7)
    for _ in range(2000):
        h, w = int(rng.integers(20, 120)), int(rng.integers(20, 120))
        mask = np.zeros((h, w), dtype=bool)
        y1, x1 = int(rng.integers(0, h)), int(rng.integers(0, w))
        y2, x2 = int(rng.integers(y1, h)) + 1, int(rng.integers(x1, w)) + 1
        mask[y1:y2, x1:x2] = rng.random((y2 - y1, x2 - x1)) < 0.7
        mask[y1, x1] = mask[y2 - 1, x2 - 1] = True
        ours = localstats.rect_mask((h, w), localstats.effective_rect(mask))
        assert np.array_equal(ours, renderer.bbox_mask(mask))


def test_localstats_features_and_choice_bruteforce():
    rng = np.random.default_rng(11)
    image = rng.integers(0, 256, size=(40, 52, 3), dtype=np.uint8)
    image[:, 26:] = (image[:, 26:] * 0.3).astype(np.uint8)
    maps = localstats.feature_maps(image)
    rgb = image.astype(np.float64)
    from scipy import ndimage

    y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    grad = np.hypot(ndimage.sobel(y, axis=1), ndimage.sobel(y, axis=0)) / 4.0
    lap = ndimage.laplace(y)
    fill = localstats.median_fill(image).astype(float)
    for (y1, y2, x1, x2) in [(0, 10, 0, 12), (5, 30, 7, 50), (39, 40, 51, 52)]:
        f = localstats.rect_features(maps, y1, y2, x1, x2)
        sl = (slice(y1, y2), slice(x1, x2))
        var = sum(rgb[sl][..., c].var() for c in range(3))
        expect = {"mean_r": rgb[sl][..., 0].mean(), "mean_g": rgb[sl][..., 1].mean(), "mean_b": rgb[sl][..., 2].mean(),
                  "log_colour_variance": math.log1p(var), "edge_density": (grad[sl] >= 20).mean(),
                  "log_texture_energy": math.log1p((lap[sl] ** 2).mean()), "rms_contrast": y[sl].std(),
                  "edit_magnitude": np.sqrt(((rgb[sl] - fill) ** 2).sum(axis=2)).mean()}
        for k, v in expect.items():
            # sqrt of a variance near zero amplifies rounding: 1e-4 grey levels is far below any scale used
            tolerance = 1e-4 if k == "rms_contrast" else 1e-6 * max(1.0, abs(v))
            assert abs(float(f[k]) - float(v)) < tolerance, (k, float(f[k]), v)
    forbidden = np.zeros((40, 52), dtype=bool)
    forbidden[10:22, 18:30] = True
    source = np.zeros((40, 52), dtype=bool)
    source[12:18, 20:27] = True
    scales = {k: 1.0 + i for i, k in enumerate(localstats.FEATURES)}
    choice = localstats.choose_localstat_control(maps, forbidden, source, scales, "r", 1)
    src = localstats.rect_features(maps, *choice["source_rect"])
    best, best_pos = np.inf, None
    for top in range(0, 40 - 6 + 1):
        for left in range(0, 52 - 7 + 1):
            rect = localstats.padded_rect(top, top + 6, left, left + 7, 40, 52)
            if forbidden[rect[0]:rect[1], rect[2]:rect[3]].any():
                continue
            f = localstats.rect_features(maps, *rect)
            d = sum(((float(f[k]) - float(src[k])) / scales[k]) ** 2 for k in localstats.FEATURES)
            if d < best - 1e-12:
                best, best_pos = d, (top, left)
    assert choice["valid"] and (choice["top"], choice["left"]) == best_pos, (choice, best_pos)
    assert abs(choice["standardized_distance"] - math.sqrt(best)) < 1e-9
