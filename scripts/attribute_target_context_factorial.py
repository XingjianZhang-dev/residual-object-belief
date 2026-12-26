#!/usr/bin/env python
"""Target-context factorial: target and context are each kept or removed, and the four views are scored.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from residual_belief.data.coco_rows import decode_coco_mask
from residual_belief.render.object_views import bbox_mask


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows-file")
    parser.add_argument("--ann-file")
    parser.add_argument("--image-dir")
    parser.add_argument("--model-id")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--num-rows", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260812)
    parser.add_argument("--prompt", action="append", choices=sorted(PROMPTS))
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--analyze-only", action="store_true",
                        help="recompute the summaries from the scores in --out-dir; no image and no model is needed")
    args = parser.parse_args()
    if not args.analyze_only:
        absent = [name for name in ("rows_file", "ann_file", "image_dir", "model_id") if getattr(args, name) is None]
        if absent:
            parser.error("required unless --analyze-only is given: " + ", ".join("--" + name.replace("_", "-") for name in absent))
    return args


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def save_png(array: np.ndarray, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array.astype(np.uint8)).save(path, compress_level=3)
    return str(path)


def render_views(args: argparse.Namespace) -> list[dict[str, Any]]:
    rows = read_jsonl(Path(args.rows_file))[: args.num_rows]
    coco = json.loads(Path(args.ann_file).read_text(encoding="utf-8"))
    annotations = {int(ann["id"]): ann for ann in coco["annotations"]}
    image_info = {int(image["id"]): image for image in coco["images"]}
    out_dir = Path(args.out_dir)
    views_path = out_dir / "fusion_views.jsonl"
    existing = read_jsonl(views_path) if views_path.exists() else []
    completed = {(row["row_id"], row["view_type"]) for row in existing}
    rendered = list(existing)
    for row in tqdm(rows, desc="render-fusion-factorial"):
        required = {
            (row["row_id"], view)
            for view in ["empty_00", "target_only_10", "context_only_01", "observed_11"]
        }
        if required.issubset(completed):
            continue
        info = image_info[int(row["image_id"])]
        image = np.asarray(
            Image.open(Path(args.image_dir) / info["file_name"]).convert("RGB")
        )
        target = annotations[int(row["target_annotation_id"])]
        instance_mask = decode_coco_mask(target, image.shape[0], image.shape[1])
        component_mask = bbox_mask(instance_mask)
        fill = np.median(image.reshape(-1, 3), axis=0).astype(np.uint8)
        empty = np.broadcast_to(fill, image.shape).copy()
        target_only = empty.copy()
        target_only[component_mask] = image[component_mask]
        context_only = image.copy()
        context_only[component_mask] = fill
        row_dir = out_dir / "fusion_views" / row["row_id"]
        arrays = {
            "empty_00": empty,
            "target_only_10": target_only,
            "context_only_01": context_only,
            "observed_11": image,
        }
        new_rows = []
        for view_type, array in arrays.items():
            key = (row["row_id"], view_type)
            if key in completed:
                continue
            path = save_png(array, row_dir / f"{view_type}.png")
            new_rows.append(
                {
                    **row,
                    "view_id": view_type,
                    "view_type": view_type,
                    "path": path,
                    "target_component_pixels": int(component_mask.sum()),
                    "target_component_fraction": float(component_mask.mean()),
                    "factor_target": int(view_type in {"target_only_10", "observed_11"}),
                    "factor_context": int(view_type in {"context_only_01", "observed_11"}),
                    "component_rule": "padded_target_bbox_vs_complement",
                    "neutral_canvas_rule": "per_image_global_rgb_median",
                    "lossless_render": True,
                }
            )
            completed.add(key)
        append_jsonl(views_path, new_rows)
        rendered.extend(new_rows)
    return rendered


def bootstrap_summary(data: pd.DataFrame, repeats: int, seed: int) -> pd.DataFrame:
    metrics = [
        "language_prior_00",
        "target_shapley",
        "context_shapley",
        "target_context_fusion_interaction",
        "total_visual_evidence",
    ]
    rng = np.random.default_rng(seed)
    rows = []
    for prompt_id, group in data.groupby("prompt_id"):
        for metric in metrics:
            values = group[metric].to_numpy(dtype=float)
            draws = np.empty(repeats, dtype=float)
            for repeat in range(repeats):
                draws[repeat] = rng.choice(values, len(values), replace=True).mean()
            rows.append(
                {
                    "prompt_id": prompt_id,
                    "metric": metric,
                    "rows": len(values),
                    "point_estimate": float(values.mean()),
                    "ci_lower": float(np.quantile(draws, 0.025)),
                    "ci_upper": float(np.quantile(draws, 0.975)),
                    "bootstrap_unit": "image_target_row",
                    "bootstrap_repeats": repeats,
                }
            )
        interaction = group["target_context_fusion_interaction"].to_numpy(dtype=float)
        for metric, statistic, point in [
            (
                "target_context_fusion_interaction_median",
                lambda values: np.median(values),
                float(np.median(interaction)),
            ),
            (
                "target_context_fusion_interaction_positive_rate",
                lambda values: np.mean(values > 0),
                float(np.mean(interaction > 0)),
            ),
        ]:
            draws = np.empty(repeats, dtype=float)
            for repeat in range(repeats):
                draws[repeat] = statistic(
                    rng.choice(interaction, len(interaction), replace=True)
                )
            rows.append(
                {
                    "prompt_id": prompt_id,
                    "metric": metric,
                    "rows": len(interaction),
                    "point_estimate": point,
                    "ci_lower": float(np.quantile(draws, 0.025)),
                    "ci_upper": float(np.quantile(draws, 0.975)),
                    "bootstrap_unit": "image_target_row",
                    "bootstrap_repeats": repeats,
                }
            )
    return pd.DataFrame(rows)


def analyze(scores: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    data = pd.DataFrame(scores)
    index = ["row_id", "image_id", "target_category", "prompt_id", "model_id"]
    wide = data.pivot(index=index, columns="view_type", values="yes_no_log_odds").reset_index()
    required = ["empty_00", "target_only_10", "context_only_01", "observed_11"]
    wide = wide.dropna(subset=required).copy()
    l00, l10, l01, l11 = (wide[name] for name in required)
    wide["language_prior_00"] = l00
    wide["target_context_fusion_interaction"] = l11 - l10 - l01 + l00
    wide["target_shapley"] = 0.5 * ((l10 - l00) + (l11 - l01))
    wide["context_shapley"] = 0.5 * ((l01 - l00) + (l11 - l10))
    wide["total_visual_evidence"] = l11 - l00
    wide["shapley_reconstruction_error"] = (
        wide.target_shapley + wide.context_shapley - wide.total_visual_evidence
    )
    out_dir = Path(args.out_dir)
    wide.to_csv(out_dir / "fusion_decomposition_rows.csv", index=False)
    summary = bootstrap_summary(wide, args.bootstrap, args.seed)
    summary.to_csv(out_dir / "fusion_decomposition_summary.csv", index=False)
    return {
        "rows": int(wide.row_id.nunique()),
        "prompt_ids": sorted(wide.prompt_id.unique().tolist()),
        "factorial_estimand": "l11-l10-l01+l00",
        "shapley_reconstruction_max_abs_error": float(
            wide.shapley_reconstruction_error.abs().max()
        ),
        "scale": "yes-vs-no first-token log odds",
        "bootstrap_unit": "image_target_row",
        "bootstrap_repeats": args.bootstrap,
    }


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.analyze_only:
        analyze(read_jsonl(out_dir / "fusion_scores.jsonl"), args)
        return 0
    views = render_views(args)
    if args.render_only:
        print(json.dumps({"rows": len({row['row_id'] for row in views}), "render_only": True}))
        return 0
    prompt_ids = args.prompt or list(PROMPTS)
    scores_path = out_dir / "fusion_scores.jsonl"
    scores = read_jsonl(scores_path) if scores_path.exists() else []
    completed = {(row["row_id"], row["view_type"], row["prompt_id"]) for row in scores}
    tasks = []
    for view in views:
        for prompt_id in prompt_ids:
            key = (view["row_id"], view["view_type"], prompt_id)
            if key not in completed:
                tasks.append((view, prompt_id, PROMPTS[prompt_id].format(target=view["target_category"])))
    from residual_belief.models.hf_vlm import ScoredHfVLM  # imported here: the analysis alone needs no model library

    model = ScoredHfVLM(args.model_id, local_files_only=args.local_files_only)
    for start in tqdm(range(0, len(tasks), args.batch_size), desc="score-fusion-factorial"):
        batch = tasks[start : start + args.batch_size]
        batch_scores = model.score_batch(
            [item[0]["path"] for item in batch], [item[2] for item in batch]
        )
        records = [
            {
                **view,
                "prompt_id": prompt_id,
                "prompt": prompt,
                "model_id": args.model_id,
                **score,
            }
            for (view, prompt_id, prompt), score in zip(batch, batch_scores)
        ]
        append_jsonl(scores_path, records)
        scores.extend(records)
    manifest = {
        **analyze(scores, args),
        "model_id": args.model_id,
        "views": len(views),
        "score_records": len(scores),
        "component_rule": "padded target bbox versus exact pixel complement",
        "neutral_canvas_rule": "per-image global RGB median",
        "target_context_composition_is_exact_before_lossless_png_encoding": True,
        "selection_uses_model_outputs": False,
        "model_device_map": getattr(model, "device_map", None),
    }
    (out_dir / "fusion_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
