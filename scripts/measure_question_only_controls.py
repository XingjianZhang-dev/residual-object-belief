#!/usr/bin/env python
"""Question-only and background-only controls.

Usage:
  python scripts/measure_question_only_controls.py render --out-dir $WORK/controls_question_only
  python scripts/measure_question_only_controls.py score --out-dir $WORK/controls_question_only --model llava_ov7b
  python scripts/measure_question_only_controls.py analyze --out-dir $WORK/controls_question_only
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from residual_belief import analysis, cohorts, configs, localstats, stages  # noqa: E402
from residual_belief.io import append_jsonl, done_keys, read_jsonl, write_json_atomic  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data"
ROWS_FILE = DATA / "cohorts" / "coco_2000.jsonl"
NUM_ROWS = 500
VIEWS = ["empty_00", "all_removed_box", "observed_11"]


def render_arrays(row: dict) -> dict[str, np.ndarray]:
    decode = stages.coco_rows().decode_coco_mask
    image = np.asarray(Image.open(row["image_path"]).convert("RGB"))
    height, width = image.shape[:2]
    fill = localstats.median_fill(image)
    empty = np.broadcast_to(fill, image.shape).copy()
    removed = image.copy()
    for ann in [row["target_annotation"], *row["residual_annotations"]]:
        rect = localstats.effective_rect(decode(ann, height, width))
        if rect is not None:
            removed[rect[0] : rect[1], rect[2] : rect[3]] = fill
    return {"empty_00": empty, "all_removed_box": removed, "observed_11": image}


def cmd_render(args) -> int:
    out = Path(args.out_dir)
    rows = cohorts.load_rows(ROWS_FILE, Path(args.ann_file), Path(args.image_dir), NUM_ROWS)
    done = done_keys(out / "views.jsonl", ["row_id", "view_id"])
    for row in rows:
        arrays = render_arrays(row)
        records = []
        for view_id in VIEWS:
            if (row["row_id"], view_id) in done:
                continue
            path = out / "views" / row["row_id"] / f"{view_id}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(arrays[view_id].astype(np.uint8)).save(path, compress_level=3)
            records.append({"row_id": row["row_id"], "image_id": row["image_id"],
                            "target_category": row["target_category"], "view_id": view_id,
                            "view_type": view_id, "path": str(path)})
        append_jsonl(out / "views.jsonl", records)
    return 0


def cmd_score(args) -> int:
    from residual_belief.scoring import MockScorer, make_scorer

    out = Path(args.out_dir)
    views = read_jsonl(out / "views.jsonl")
    path = out / f"scores_{args.model}.jsonl"
    done = done_keys(path, ["row_id", "view_id", "prompt_id"])
    tasks = [(v, p, configs.PROMPTS[p].format(target=v["target_category"]))
             for v in views for p in configs.PROMPTS if (v["row_id"], v["view_id"], p) not in done]
    if args.mock:
        model, batch_size = MockScorer(), 8
    else:
        model, settings = make_scorer(args.model, "attribution", local_files_only=True)
        batch_size = settings["batch_size"]
    for start in range(0, len(tasks), batch_size):
        batch = tasks[start : start + batch_size]
        scores = model.score_batch([t[0]["path"] for t in batch], [t[2] for t in batch])
        append_jsonl(path, [{**v, "prompt_id": p, "prompt": prompt, "model": args.model, **s}
                            for (v, p, prompt), s in zip(batch, scores)])
    return 0


def cmd_analyze(args) -> int:
    out = Path(args.out_dir)
    summary = {}
    for path in sorted(out.glob("scores_*.jsonl")):
        model = path.stem[len("scores_"):]
        data = pd.DataFrame(read_jsonl(path))
        rng = np.random.default_rng(args.seed)
        entry = {}
        for (view, prompt), group in data.groupby(["view_id", "prompt_id"]):
            entry[f"{view}|{prompt}"] = {
                "images": int(group.row_id.nunique()),
                "mean_log_odds": float(group.yes_no_log_odds.mean()),
                "ci95": analysis.row_bootstrap_ci(group.yes_no_log_odds, group.row_id, args.bootstrap, rng),
                "mean_p_yes": float(group.p_yes.mean()),
                "share_yes": float((group.p_yes >= 0.5).mean()),
            }
        summary[model] = entry
    write_json_atomic(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    render = sub.add_parser("render")
    render.add_argument("--out-dir", required=True)
    render.add_argument("--ann-file", default=str(configs.ANN_FILE))
    render.add_argument("--image-dir", default=str(configs.IMAGE_DIR))
    score = sub.add_parser("score")
    score.add_argument("--out-dir", required=True)
    score.add_argument("--model", required=True, choices=sorted(configs.ATTRIBUTION))
    score.add_argument("--mock", action="store_true")
    analyze = sub.add_parser("analyze")
    analyze.add_argument("--out-dir", required=True)
    analyze.add_argument("--bootstrap", type=int, default=5000)
    analyze.add_argument("--seed", type=int, default=20260812)
    args = parser.parse_args(argv)
    return {"render": cmd_render, "score": cmd_score, "analyze": cmd_analyze}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
