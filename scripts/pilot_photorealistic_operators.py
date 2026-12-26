#!/usr/bin/env python
r"""Pilot of the photorealistic removal operators on 50 images outside the verified cohort.

The operators are fixed here, before any model is scored.

Usage:
  python scripts/pilot_photorealistic_operators.py --out-dir $WORK/pilot --objectclear-repo third_party/ObjectClear \
      --damoyolo-dir $MODELS_DIR/cv_tinynas_object-detection_damoyolo --lama-model $MODELS_DIR/cv_fft_inpainting_lama
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from residual_belief import configs, quality  # noqa: E402
from residual_belief.io import read_jsonl, write_json_atomic  # noqa: E402

CANDIDATES = ["photoreal_objectclear", "photoreal_rorem"]
REFERENCE = "lama_modelscope"
TIE = 0.02


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--objectclear-repo", required=True)
    parser.add_argument("--damoyolo-dir", required=True)
    parser.add_argument("--lama-model", required=True)
    parser.add_argument("--rows-file", default=str(ROOT / "data" / "cohorts" / "coco_pilot_50.jsonl"))
    parser.add_argument("--ann-file", default=str(configs.ANN_FILE))
    parser.add_argument("--image-dir", default=str(configs.IMAGE_DIR))
    parser.add_argument("--skip-render", action="store_true")
    parser.add_argument("--candidates", default=",".join(CANDIDATES),
                        help="drop photoreal_objectclear here when it is not installed")
    args = parser.parse_args(argv)
    out = Path(args.out_dir)
    expected_rows = {r["row_id"] for r in read_jsonl(args.rows_file)}
    candidates = [c for c in args.candidates.split(",") if c in CANDIDATES]
    if not candidates:
        raise SystemExit(f"no known candidate in {args.candidates!r}")
    operators = candidates + [REFERENCE]
    if not args.skip_render:
        for op in operators:
            cmd = [sys.executable, str(ROOT / "drivers" / "measure_operators.py"), "--operator", op,
                   "--rows-file", args.rows_file, "--ann-file", args.ann_file, "--image-dir", args.image_dir,
                   "--out-dir", str(out / op), "--model-id", "none", "--max-residuals", "0", "--render-only"]
            if op == "photoreal_objectclear":
                cmd += ["--objectclear-repo", args.objectclear_repo]
            if op == REFERENCE:
                cmd += ["--lama-model", args.lama_model]
            subprocess.run(cmd, check=True)
        verify = [sys.executable, str(ROOT / "drivers" / "verify_removals.py"), "--rows-file", args.rows_file,
                  "--out-dir", str(out / "verify"), "--damoyolo-dir", args.damoyolo_dir, "--verifiers", "damoyolo,owlv2",
                  "--ann-file", args.ann_file, "--image-dir", args.image_dir]
        for op in operators:
            verify += ["--views", str(out / op / "views.jsonl")]
        subprocess.run(verify, check=True)
    summary = json.loads((out / "verify" / "verification_summary.json").read_text())
    table = {}
    for op in operators:
        views = read_jsonl(out / op / "views.jsonl")
        by_row = {}
        for v in views:
            by_row.setdefault(v["row_id"], {})[v["view_type"]] = v
        complete = {r for r, d in by_row.items() if "target_erased" in d} >= expected_rows
        outside_ok, ring = True, []
        for r, d in by_row.items():
            if "target_erased" not in d:
                continue
            obs = np.asarray(Image.open(d["observed"]["path"]).convert("RGB"))
            erased = np.asarray(Image.open(d["target_erased"]["path"]).convert("RGB"))
            declared = np.asarray(Image.open(d["target_erased"]["mask_path"])) > 0
            if (obs != erased).any(axis=2)[~declared].any():
                outside_ok = False
            ring.append(quality.edit_quality(obs, erased, declared)["ring_ssim"])
        rates = [summary.get(f"{op}|{det}", {}).get("post_removal_detection") for det in ("damoyolo", "owlv2")]
        table[op] = {"eligible": bool(complete and outside_ok), "complete": bool(complete), "outside_unchanged": outside_ok,
                     "detection_rates": rates,
                     "mean_detection_rate": float(np.mean(rates)) if all(r is not None for r in rates) else None,
                     "median_ring_ssim": float(np.median(ring)) if ring else None}
    eligible = [op for op in candidates if table[op]["eligible"] and table[op]["mean_detection_rate"] is not None]
    choice = None
    if eligible:
        best = min(table[op]["mean_detection_rate"] for op in eligible)
        tied = [op for op in eligible if table[op]["mean_detection_rate"] <= best + TIE]
        choice = sorted(tied, key=lambda op: (-(table[op]["median_ring_ssim"] or -1), op))[0]
    write_json_atomic(out / "choice.json", {"rule": "lowest mean detection rate among the eligible operators; ties go to the higher median SSIM around the edit", "table": table, "choice": choice,
                                            "candidates": candidates, "reference": REFERENCE})
    print(json.dumps({"choice": choice, "table": table}, indent=2))
    return 0 if choice else 3


if __name__ == "__main__":
    raise SystemExit(main())
