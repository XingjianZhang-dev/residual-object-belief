#!/usr/bin/env python
"""Region query: the edited region of each target-removed view is cropped and put to the model alone.

Usage:
  python scripts/measure_region_query.py render --run $WORK/measurement/qwen25vl7b__bbox_mean ... --out-dir $WORK/region_query
  python scripts/measure_region_query.py analyze --out-dir $WORK/region_query --scores-dir $WORK/measurement [--scores-dir ...]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from residual_belief import cohorts, configs, stages  # noqa: E402
from residual_belief.io import read_jsonl, write_json_atomic, write_jsonl_atomic  # noqa: E402

VIEW_TYPE = "erased_region_crop"
PROMPTS = ("evidence_strict", "neutral", "visible_strict")


def wilson(k: int, n: int, z: float = 1.959963984540054) -> list:
    if n == 0:
        return [None, None]
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(centre - half), float(centre + half)]


def cmd_render(args) -> int:
    renderer = stages.target_renderer()
    decode = stages.coco_rows().decode_coco_mask
    rows = {r["row_id"]: r for r in cohorts.load_rows(Path(args.rows_file), Path(args.ann_file), Path(args.image_dir), None)}
    out = Path(args.out_dir)
    records, problems = [], []
    for run in args.run:
        run = Path(run)
        operator = run.name.split("__", 1)[1]
        erased = [v for v in read_jsonl(run / "views.jsonl") if v["view_type"] == "target_erased" and v["row_id"] in rows]
        for view in erased:
            row = rows[view["row_id"]]
            image = np.asarray(Image.open(view["path"]).convert("RGB"))
            bounds = renderer.mask_bounds(decode(row["target_annotation"], image.shape[0], image.shape[1]), padding_fraction=0.10)
            if bounds is None:
                problems.append(f"{operator}/{row['row_id']}: empty target mask")
                continue
            x1, y1, x2, y2 = bounds
            crop = image[y1:y2, x1:x2]
            reference = run / "views" / row["row_id"] / "target_crop.png"   # the crop view of the observed image
            if reference.exists() and Image.open(reference).size != (crop.shape[1], crop.shape[0]):
                problems.append(f"{operator}/{row['row_id']}: crop size differs from the run's target_crop.png")
                continue
            path = out / "views" / operator / f"{row['row_id']}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(crop).save(path)
            records.append({"row_id": row["row_id"], "image_id": row["image_id"], "target_category": row["target_category"],
                            "erasure": operator, "view_id": f"{VIEW_TYPE}__{operator}", "view_type": VIEW_TYPE,
                            "path": str(path), "crop_bounds": [int(v) for v in bounds], "source_view": view["path"]})
        print(f"{operator}: {len(erased)} target-removed views")
    write_jsonl_atomic(out / "views.jsonl", records)
    write_json_atomic(out / "render_report.json", {"views": len(records), "problems": problems,
                                                   "operators": sorted({r["erasure"] for r in records})})
    print(f"{len(records)} crops written; {len(problems)} problems")
    for line in problems[:10]:
        print("  ", line)
    return 0 if records and not problems else 1


def run_scores(scores_dirs: list[Path]) -> dict[tuple[str, str], pd.DataFrame]:
    found = {}
    for base in scores_dirs:
        for f in sorted(base.glob("*__*/scores.jsonl")):
            model, operator = f.parent.name.split("__", 1)
            s = pd.DataFrame(read_jsonl(f))
            if "query_type" in s:
                s = s[s.query_type.fillna("target") == "target"]
            found[(model, operator)] = s
    return found


def cmd_analyze(args) -> int:
    out = Path(args.out_dir)
    runs = run_scores([Path(d) for d in args.scores_dir])
    report: dict = {"rule": "recognized: P(yes) >= 0.5 on the observed image and on its crop; persistent: P(yes) >= 0.5 on the "
                            "target-removed view; context-only: persistent and P(yes) < 0.5 on the crop of the edited region",
                    "cells": {}}
    for crop_file in sorted(out.glob("*/scores.jsonl")):
        model = crop_file.parent.name
        crops = pd.DataFrame(read_jsonl(crop_file))
        crops = crops[crops.view_type == VIEW_TYPE]
        for (run_model, operator), s in sorted(runs.items()):
            if run_model != model:
                continue
            for prompt in PROMPTS:
                piv = s[s.prompt_id == prompt].pivot_table(index="row_id", columns="view_type", values="p_yes", aggfunc="first")
                if not {"observed", "target_crop", "target_erased"} <= set(piv.columns):
                    continue
                piv = piv[(piv.observed >= 0.5) & (piv.target_crop >= 0.5)].dropna(subset=["target_erased"])
                c = crops[(crops.erasure == operator) & (crops.prompt_id == prompt)].set_index("row_id").p_yes
                piv = piv.join(c.rename("region_crop"), how="left")
                missing = int(piv.region_crop.isna().sum())
                piv = piv.dropna(subset=["region_crop"])
                n = len(piv)
                persistent = piv.target_erased >= 0.5
                crop_yes = piv.region_crop >= 0.5
                k_p, k_no, k_yes = int(persistent.sum()), int((persistent & ~crop_yes).sum()), int((persistent & crop_yes).sum())
                report["cells"][f"{model}|{operator}|{prompt}"] = {
                    "recognized": n, "without_crop_score": missing, "persistent": k_p,
                    "persistence": k_p / n if n else None,
                    "persistent_crop_not_affirmed": k_no, "persistent_crop_affirmed": k_yes,
                    "share_context_only_among_persistent": k_no / k_p if k_p else None,
                    "share_context_only_wilson95": wilson(k_no, k_p),
                    "context_only_persistence": k_no / n if n else None,
                    "context_only_persistence_wilson95": wilson(k_no, n),
                    "crop_affirmed_among_recognized": float(crop_yes.mean()) if n else None,
                    "crop_affirmed_among_not_persistent": float(crop_yes[~persistent].mean()) if (~persistent).any() else None,
                    "median_p_yes_region_crop_persistent": float(piv.region_crop[persistent].median()) if k_p else None,
                }
    write_json_atomic(out / "summary.json", report)
    for key, cell in report["cells"].items():
        if key.endswith("evidence_strict"):
            lo, hi = cell["share_context_only_wilson95"]
            print(f"{key:58s} recognized {cell['recognized']:3d} persistent {cell['persistent']:3d} crop-no {cell['persistent_crop_not_affirmed']:3d} "
                  f"share {cell['share_context_only_among_persistent'] if cell['share_context_only_among_persistent'] is not None else float('nan'):.3f} "
                  f"[{lo if lo is not None else float('nan'):.3f}, {hi if hi is not None else float('nan'):.3f}] context-only rate {cell['context_only_persistence']:.3f}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("render")
    r.add_argument("--run", action="append", required=True, help="an operator run folder with views.jsonl (repeatable)")
    r.add_argument("--rows-file", required=True)
    r.add_argument("--out-dir", required=True)
    r.add_argument("--ann-file", default=str(configs.ANN_FILE))
    r.add_argument("--image-dir", default=str(configs.IMAGE_DIR))
    a = sub.add_parser("analyze")
    a.add_argument("--out-dir", required=True)
    a.add_argument("--scores-dir", action="append", required=True, help="folder holding <model>__<operator>/scores.jsonl (repeatable)")
    args = parser.parse_args(argv)
    return {"render": cmd_render, "analyze": cmd_analyze}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
