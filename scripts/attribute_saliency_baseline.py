#!/usr/bin/env python
"""RISE saliency baseline (Petsiuk et al., 2018) for the identification of the driver object.

Usage:
  python scripts/attribute_saliency_baseline.py --attribution-run $WORK/attribution/qwen25vl7b_bbox --out-dir $WORK/drivers --skip 100 --count 100
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from residual_belief import cohorts, configs, stages  # noqa: E402
from residual_belief.io import append_jsonl, done_keys, read_jsonl  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data"
MAX_RESIDUALS = 12


def rise_masks(rng: np.random.Generator, height: int, width: int, count: int, grid: int, prob: float) -> np.ndarray:
    """Randomly shifted, bilinearly upsampled Bernoulli grids (the published RISE construction)."""
    cell_h, cell_w = int(np.ceil(height / grid)), int(np.ceil(width / grid))
    up_h, up_w = (grid + 1) * cell_h, (grid + 1) * cell_w
    masks = np.empty((count, height, width), dtype=np.float32)
    for k in range(count):
        coarse = (rng.random((grid, grid)) < prob).astype(np.float32)
        up = cv2.resize(coarse, (up_w, up_h), interpolation=cv2.INTER_LINEAR)
        oy, ox = int(rng.integers(0, cell_h)), int(rng.integers(0, cell_w))
        masks[k] = up[oy:oy + height, ox:ox + width]
    return masks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--attribution-run", required=True, help="attribution run folder (views.jsonl with target_erased views)")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--row-ids", default=str(DATA / "cohorts" / "drivers_rows.txt"))
    parser.add_argument("--skip", type=int, default=0, help="skip the first K images of the list")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--masks", type=int, default=256)
    parser.add_argument("--grid", type=int, default=7)
    parser.add_argument("--prob", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=4,
                        help="masked images per scoring call; the masks of one image share one size and one "
                             "prompt, so a call holds no padding and its size is a throughput setting")
    parser.add_argument("--model", default="qwen25vl7b", choices=sorted(configs.ATTRIBUTION))
    parser.add_argument("--ann-file", default=str(configs.ANN_FILE))
    parser.add_argument("--image-dir", default=str(configs.IMAGE_DIR))
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args(argv)

    ids = cohorts.read_id_list(Path(args.row_ids))[args.skip:args.skip + args.count]
    rows = {r["row_id"]: r for r in cohorts.load_rows(DATA / "cohorts" / "coco_2000.jsonl",
                                                     Path(args.ann_file), Path(args.image_dir), None)
            if r["row_id"] in set(ids)}
    erased = {v["row_id"]: v for v in read_jsonl(Path(args.attribution_run) / "views.jsonl") if v["view_type"] == "target_erased"}
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"rise_object_scores_{args.model}.jsonl"
    done = {key[0] for key in done_keys(path, ["row_id"])}
    if args.mock:
        from residual_belief.scoring import MockScorer
        model, batch = MockScorer(), 8
    else:
        from residual_belief.scoring import make_scorer
        model, settings = make_scorer(args.model, "attribution")
        batch = args.batch_size
    decode = stages.coco_rows().decode_coco_mask
    started = time.perf_counter()
    for n, row_id in enumerate(ids, start=1):
        if row_id in done or row_id not in rows or row_id not in erased:
            continue
        row = rows[row_id]
        image = np.asarray(Image.open(erased[row_id]["path"]).convert("RGB"))
        height, width = image.shape[:2]
        seed = int(hashlib.sha256(f"{row_id}:rise".encode()).hexdigest()[:16], 16)
        masks = rise_masks(np.random.default_rng(seed), height, width, args.masks, args.grid, args.prob)
        prompt = configs.PROMPTS["neutral"].format(target=row["target_category"])
        p_yes = np.empty(args.masks, dtype=np.float64)
        with tempfile.TemporaryDirectory(prefix="rise_") as tmp:
            for start in range(0, args.masks, batch):
                paths = []
                for k in range(start, min(start + batch, args.masks)):
                    masked = (image.astype(np.float32) * masks[k][..., None]).round().astype(np.uint8)
                    p = Path(tmp) / f"m{k:04d}.png"
                    Image.fromarray(masked).save(p, compress_level=1)
                    paths.append(str(p))
                scores = model.score_batch(paths, [prompt] * len(paths))
                p_yes[start:start + len(paths)] = [s["p_yes"] for s in scores]
        saliency = np.tensordot(p_yes, masks, axes=1) / (args.masks * args.prob)
        object_scores = {}
        for ann in cohorts.top_residuals(row, MAX_RESIDUALS):
            m = decode(ann, height, width)
            if m.any():
                object_scores[str(int(ann["id"]))] = float(saliency[m].mean())
        append_jsonl(path, [{"row_id": row_id, "object_scores": object_scores, "masks": args.masks, "grid": args.grid,
                             "batch_size": batch,
                             "prob": args.prob, "seed": seed, "mean_p_yes": float(p_yes.mean()),
                             "image": erased[row_id]["path"]}])
        if n % 10 == 0:
            print(f"rise {n}/{len(ids)} rows, {time.perf_counter() - started:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
