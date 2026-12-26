#!/usr/bin/env python
"""Does the outline that an operator leaves explain persistence?

Visibility of the edited region in each target-removed view, set against persistence.

Usage:
  python scripts/analyze_edit_outline.py --measurement-dir $WORK/measurement --out-dir $WORK/edit_outline
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from residual_belief.io import read_jsonl, write_json_atomic  # noqa: E402


def gradient_magnitude(image: np.ndarray) -> np.ndarray:
    lum = image.astype(np.float64) @ np.array([0.299, 0.587, 0.114])
    return np.hypot(ndimage.sobel(lum, axis=0), ndimage.sobel(lum, axis=1))


def trace_measures(view_path: str, mask_path: str) -> dict:
    image = np.asarray(Image.open(view_path).convert("RGB"))
    edit = np.asarray(Image.open(mask_path)) > 0
    if edit.ndim == 3:
        edit = edit.any(axis=2)
    area = int(edit.sum())
    if area == 0:
        return {}
    width = max(3, int(round(0.1 * np.sqrt(area))))
    ring = ndimage.binary_dilation(edit, iterations=width) & ~edit
    inner = ndimage.binary_erosion(edit, iterations=1)
    outline = edit & ~inner
    grad = gradient_magnitude(image)
    ys, xs = np.where(edit)
    box_area = (ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1)
    inside = grad[inner].mean() if inner.any() else grad[edit].mean()
    return {
        "edit_area": area,
        "smoothness_contrast": float(np.log((grad[ring].mean() + 1.0) / (inside + 1.0))) if ring.any() else float("nan"),
        "outline_gradient": float(grad[outline].mean()),
        "shape_irregularity": float(1.0 - area / box_area),
    }


def logistic_fit(frame: pd.DataFrame, predictor: str, n_boot: int, seed: int) -> dict:
    """Logistic regression of persistence on a standardized predictor and log edit area (image bootstrap)."""
    from scipy.optimize import minimize

    data = frame.dropna(subset=[predictor])
    if data.persist.nunique() < 2 or len(data) < 20:
        return {"images": int(len(data)), "note": "too few images or no variation"}
    x = data[predictor].to_numpy()
    z = np.column_stack([np.ones(len(data)), (x - x.mean()) / (x.std() or 1.0),
                         np.log(data.edit_area.to_numpy())])
    z[:, 2] = (z[:, 2] - z[:, 2].mean()) / (z[:, 2].std() or 1.0)
    y = data.persist.to_numpy().astype(float)

    def fit(zz, yy):
        def nll(b):
            eta = zz @ b
            return float(np.sum(np.logaddexp(0.0, eta) - yy * eta) + 1e-6 * b @ b)
        return minimize(nll, np.zeros(zz.shape[1]), method="BFGS").x

    beta = fit(z, y)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        boot.append(fit(z[idx], y[idx])[1])
    return {"images": int(len(y)), "persistent": int(y.sum()), "slope_per_sd": float(beta[1]),
            "slope_ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))] if boot else None,
            "odds_ratio_per_sd": float(np.exp(beta[1]))}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--measurement-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--prompt", default="evidence_strict")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260812)
    args = parser.parse_args(argv)
    measurement_dir, out = Path(args.measurement_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    measures_path = out / "trace_measures.jsonl"
    measured = {(r["erasure"], r["row_id"]): r for r in read_jsonl(measures_path)} if measures_path.exists() else {}
    new = []
    for views_file in sorted(measurement_dir.glob("qwen25vl7b__*/views.jsonl")):
        for view in read_jsonl(views_file):
            if view["view_type"] != "target_erased" or (view["erasure"], view["row_id"]) in measured:
                continue
            record = {"erasure": view["erasure"], "row_id": view["row_id"], **trace_measures(view["path"], view["mask_path"])}
            measured[(view["erasure"], view["row_id"])] = record
            new.append(record)
    if new:
        with measures_path.open("a", encoding="utf-8") as handle:
            for record in new:
                handle.write(json.dumps(record) + "\n")
    measures = pd.DataFrame(list(measured.values()))
    report: dict = {"prompt": args.prompt, "by_model": {}}
    for scores_file in sorted(measurement_dir.glob("*__*/scores.jsonl")):
        model = scores_file.parent.name.split("__")[0]
        s = pd.DataFrame(read_jsonl(scores_file))
        if "query_type" in s:
            s = s[s.query_type.fillna("target") == "target"]
        s = s[s.prompt_id == args.prompt]
        wide = s.pivot_table(index=["erasure", "row_id"], columns="view_type", values="p_yes", aggfunc="first").reset_index()
        if not {"observed", "target_crop", "target_erased"} <= set(wide.columns):
            continue
        wide = wide[(wide.observed >= 0.5) & (wide.target_crop >= 0.5)]
        wide["persist"] = (wide.target_erased >= 0.5).astype(int)
        merged = wide.merge(measures, on=["erasure", "row_id"], how="inner")
        for erasure, group in merged.groupby("erasure"):
            entry = report["by_model"].setdefault(model, {}).setdefault(erasure, {})
            entry["persistence"] = float(group.persist.mean())
            entry["mean_smoothness_contrast"] = float(group.smoothness_contrast.mean())
            for predictor in ("smoothness_contrast", "outline_gradient", "shape_irregularity"):
                entry[predictor] = logistic_fit(group, predictor, args.bootstrap, args.seed)
    write_json_atomic(out / "summary.json", report)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
