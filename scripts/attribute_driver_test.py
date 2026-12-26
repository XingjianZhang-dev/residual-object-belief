#!/usr/bin/env python
"""Test of sufficiency that defines a driver object, and the rank that the audit gives it.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from residual_belief import analysis, cohorts, configs, localstats, plant, stages  # noqa: E402
from residual_belief.io import append_jsonl, done_keys, read_jsonl, write_json_atomic  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data"
GAIN_MIN = 1.0      # design A: sufficiency gain of the driver over the empty scene (log-odds)
MARGIN_MIN = 0.5    # design A: gain margin over the runner-up
MAX_RESIDUALS = 12


def render_design_b(row, coco, image_dir, counts, cooccurrence, renderer, erasure, out_root, kind):
    """kind = 'cue' (C vs N) or 'negative' (N vs N2)."""
    decode = stages.coco_rows().decode_coco_mask
    image = np.asarray(plant.Image.open(row["image_path"]).convert("RGB"))
    height, width = image.shape[:2]
    fill = localstats.median_fill(image)
    target_rect = localstats.effective_rect(decode(row["target_annotation"], height, width))
    residual_rects = [localstats.effective_rect(decode(a, height, width)) for a in row["residual_annotations"]]
    none = plant.fill_boxes(image, [target_rect, *[r for r in residual_rects if r]], fill)
    cats = plant.choose_categories(row["target_category"], cooccurrence, counts)
    pair = (cats["cue"], cats["irrelevant"]) if kind == "cue" else (cats["irrelevant"], cats["irrelevant_2"])
    area = int(np.clip(plant.PLANT_AREA_FRACTION * height * width, *plant.PLANT_AREA_BOUNDS))
    patches = []
    for k, category in enumerate(pair):
        try:
            donor = plant.choose_donor(category, coco, int(row["image_id"]), f"{row['row_id']}:{kind}:{k}", image_dir)
        except ValueError:
            return []
        patches.append((category, donor, *plant.donor_patch(donor, coco, image_dir, area)))
    shapes = [p[3].shape for p in patches]
    positions = plant.mirrored_positions(target_rect, shapes, height, width, f"{row['row_id']}:{kind}")
    if positions is None:
        return []
    scene = none
    masks = []
    for (category, donor, pixels, mask), (top, left) in zip(patches, positions):
        scene, full = plant.paste(scene, pixels, mask, top, left)
        masks.append((category, donor, full))
    forbidden = localstats.rect_mask((height, width), target_rect)
    for r in residual_rects:
        if r:
            forbidden[r[0]:r[1], r[2]:r[3]] = True
    for _, _, full in masks:
        r = localstats.effective_rect(full)
        forbidden[r[0]:r[1], r[2]:r[3]] = True
    row_dir = out_root / "views" / row["row_id"]
    base = {"row_id": row["row_id"], "image_id": row["image_id"], "target_category": row["target_category"], "design": "B", "kind": kind}
    records = [{**base, "view_id": f"b_{kind}_scene", "view_type": "planted_scene",
                "path": renderer.save_rgb(scene, row_dir / f"b_{kind}_scene.jpg")}]
    for k, (category, donor, full) in enumerate(masks):
        removed, eff = erasure.erase(scene, full)
        control_mask = renderer.matched_random_mask(full, forbidden, row["row_id"], 10**9 + k + (0 if kind == "cue" else 10),
                                                effective_transform=erasure.effective_mask)
        control, ceff = erasure.erase(scene, control_mask)
        overlap = float(np.logical_and(ceff, forbidden).sum() / max(1, int(ceff.sum())))
        role = ("cue" if k == 0 else "irrelevant") if kind == "cue" else ("irrelevant" if k == 0 else "irrelevant_2")
        info = {"planted_role": role, "planted_category": category, "donor_annotation_id": int(donor["id"])}
        records.append({**base, **info, "view_id": f"b_{kind}_remove_{k}", "view_type": "planted_removal",
                        "edited_pixels": int(eff.sum()), "path": renderer.save_rgb(removed, row_dir / f"b_{kind}_remove_{k}.jpg")})
        records.append({**base, **info, "view_id": f"b_{kind}_control_{k}", "view_type": "planted_control",
                        "edited_pixels": int(ceff.sum()), "matched_control_valid": overlap <= 1e-12,
                        "path": renderer.save_rgb(control, row_dir / f"b_{kind}_control_{k}.jpg")})
    return records


def cmd_render(args) -> int:
    renderer = stages.object_renderer()
    erasure = renderer.ErasureEngine("bbox_mean")
    out = Path(args.out_dir)
    ids = set(cohorts.read_id_list(Path(args.row_ids)))
    rows = [r for r in cohorts.load_rows(DATA / "cohorts" / "coco_2000.jsonl",
                                         Path(args.ann_file), Path(args.image_dir), None) if r["row_id"] in ids]
    coco = plant.load_coco(Path(args.ann_file))
    counts = plant.category_counts(coco)
    from residual_belief.data.hard_negatives import coco_cooccurrence  # reference helper

    _, cooccurrence = coco_cooccurrence(args.ann_file)
    done = {k[0] for k in done_keys(out / "rendered_rows.jsonl", ["row_id"])}
    for row in rows:
        if row["row_id"] in done:
            continue
        residual_ids = [int(a["id"]) for a in cohorts.top_residuals(row, MAX_RESIDUALS)]
        records = []
        row_dir = out / "views" / row["row_id"]
        for view_id, array in plant.design_a_views(row, residual_ids).items():
            records.append({"row_id": row["row_id"], "image_id": row["image_id"], "target_category": row["target_category"],
                            "design": "A", "view_id": view_id, "view_type": "keep_one" if "keep" in view_id else "none",
                            "kept_annotation_id": int(view_id.rsplit("_", 1)[1]) if "keep" in view_id else None,
                            "path": renderer.save_rgb(array, row_dir / f"{view_id}.jpg")})
        for kind in (("cue", "negative") if "B" in args.designs else ()):
            records.extend(render_design_b(row, coco, Path(args.image_dir), counts, cooccurrence, renderer, erasure, out, kind))
        append_jsonl(out / "views.jsonl", records)
        append_jsonl(out / "rendered_rows.jsonl", [{"row_id": row["row_id"]}])
    return 0


def subset_ids(args) -> list[str]:
    ids = cohorts.read_id_list(Path(args.row_ids))
    return ids[args.skip:] if args.count is None else ids[args.skip:args.skip + args.count]


def cmd_score(args) -> int:
    from residual_belief.scoring import MockScorer, make_scorer

    out = Path(args.out_dir)
    keep = set(subset_ids(args))
    views = [v for v in read_jsonl(out / "views.jsonl") if v["row_id"] in keep]
    path = out / f"scores_{args.model}.jsonl"
    done = done_keys(path, ["row_id", "view_id"])
    prompt = configs.PROMPTS["neutral"]
    tasks = [(v, prompt.format(target=v["target_category"])) for v in views if (v["row_id"], v["view_id"]) not in done]
    if args.mock:
        model, batch = MockScorer(), 8
    else:
        model, settings = make_scorer(args.model, "attribution", local_files_only=True)
        batch = settings["batch_size"]
    for start in range(0, len(tasks), batch):
        chunk = tasks[start : start + batch]
        scores = model.score_batch([t[0]["path"] for t in chunk], [t[1] for t in chunk])
        append_jsonl(path, [{**v, "prompt_id": "neutral", "prompt": p, "model": args.model, **s} for (v, p), s in zip(chunk, scores)])
    return 0


def heuristic_rankings(row: dict, candidates: list[int], cooccurrence) -> dict[str, list[int]]:
    decode = stages.coco_rows().decode_coco_mask
    h, w = int(row["height"]), int(row["width"])
    t = decode(row["target_annotation"], h, w)
    ty, tx = np.where(t)
    by_id = {int(a["id"]): (a, c) for a, c in zip(row["residual_annotations"], row["residual_object_classes"])}

    def centre_distance(j):
        ys, xs = np.where(decode(by_id[j][0], h, w))
        return float(np.hypot(ys.mean() - ty.mean(), xs.mean() - tx.mean()))

    co = cooccurrence.get(row["target_category"], {})
    return {
        "largest": sorted(candidates, key=lambda j: (-float(by_id[j][0]["area"]), j)),
        "nearest": sorted(candidates, key=lambda j: (centre_distance(j), j)),
        "cooccurrence_prior": sorted(candidates, key=lambda j: (-co.get(by_id[j][1], 0), j)),
        "random": sorted(candidates, key=lambda j: plant._hash(f"{row['row_id']}:{j}:random")),
    }


def cmd_analyze(args) -> int:
    from residual_belief.data.hard_negatives import coco_cooccurrence

    out = Path(args.out_dir)
    driver_scores = pd.DataFrame(read_jsonl(out / f"scores_{args.model}.jsonl"))
    driver_scores = driver_scores[driver_scores.row_id.isin(set(subset_ids(args)))]
    _, cooccurrence = coco_cooccurrence(args.ann_file)
    ids = set(driver_scores.row_id)
    rows = {r["row_id"]: r for r in cohorts.load_rows(DATA / "cohorts" / "coco_2000.jsonl",
                                                     Path(args.ann_file), Path(args.image_dir), None) if r["row_id"] in ids}
    attribution_scores = pd.DataFrame(read_jsonl(Path(args.attribution_run) / f"scores_{args.model}.jsonl"))
    rise_path = Path(args.saliency_scores) if args.saliency_scores else out / f"rise_object_scores_{args.model}.jsonl"
    rise = ({r["row_id"]: r["object_scores"] for r in read_jsonl(rise_path)}
            if args.saliency_scores != "none" and rise_path.exists() else {})
    report = {}
    # Design A
    a = driver_scores[driver_scores.design == "A"]
    records = []
    for row_id, group in a.groupby("row_id"):
        none = group[group.view_type == "none"].yes_no_log_odds
        keep = group[group.view_type == "keep_one"]
        if none.empty or keep.empty:
            continue
        gains = dict(zip(keep.kept_annotation_id.astype(int), keep.yes_no_log_odds - float(none.iloc[0])))
        ordered = sorted(gains.items(), key=lambda kv: -kv[1])
        if ordered[0][1] < GAIN_MIN or (len(ordered) > 1 and ordered[0][1] - ordered[1][1] < MARGIN_MIN):
            continue
        truth = ordered[0][0]
        for control in ("localstat_ablation", "matched_random_ablation"):
            pairs = analysis.specificity_pairs(attribution_scores[attribution_scores.row_id == row_id], control, "neutral")
            if len(pairs) < 2 or truth not in set(pairs.residual_annotation_id.astype(int)):
                continue
            candidates = [int(j) for j in pairs.residual_annotation_id]
            audit = list(pairs.sort_values("specificity_log_odds", ascending=False).residual_annotation_id.astype(int))
            rankings = {"audit": audit, **heuristic_rankings(rows[row_id], candidates, cooccurrence)}
            if row_id in rise:  # RISE baseline (scripts/attribute_saliency_baseline.py), same candidates
                scores = rise[row_id]
                rankings["rise"] = sorted(candidates, key=lambda j: (-scores.get(str(j), float("-inf")), j))
            for name, ranking in rankings.items():
                rank = ranking.index(truth) + 1
                records.append({"row_id": row_id, "control": control, "method": name, "top1": rank == 1,
                                "reciprocal_rank": 1.0 / rank, "candidates": len(candidates)})
    a_frame = pd.DataFrame(records)
    rng = np.random.default_rng(args.seed)
    report["subset"] = {"skip": args.skip, "count": args.count, "rows_scored": int(driver_scores.row_id.nunique()),
                        "design_A_rows_with_views": int(a.row_id.nunique())}
    report["design_A"] = {}
    report["design_A_paired"] = {}
    if not a_frame.empty:
        for (control, method), g in a_frame.groupby(["control", "method"]):
            report["design_A"][f"{control}|{method}"] = {
                "images": int(len(g)), "top1": float(g.top1.mean()),
                "top1_ci95": analysis.row_bootstrap_ci(g.top1.astype(float), g.row_id, args.bootstrap, rng),
                "mrr": float(g.reciprocal_rank.mean()), "mean_candidates": float(g.candidates.mean())}
        # Paired comparison on the same images: audit minus each other method (image bootstrap).
        for control, g in a_frame.groupby("control"):
            wide = g.pivot_table(index="row_id", columns="method", values="top1", aggfunc="first").astype(float)
            mrr = g.pivot_table(index="row_id", columns="method", values="reciprocal_rank", aggfunc="first")
            for method in [m for m in wide.columns if m != "audit"]:
                both = wide[["audit", method]].dropna()
                if both.empty:
                    continue
                diff = both["audit"] - both[method]
                index = rng.integers(0, len(diff), size=(args.bootstrap, len(diff)))
                boot = diff.to_numpy()[index].mean(axis=1)
                rr = (mrr.loc[both.index, "audit"] - mrr.loc[both.index, method]).to_numpy()
                rr_boot = rr[index].mean(axis=1)
                report["design_A_paired"][f"{control}|audit_minus_{method}"] = {
                    "images": int(len(diff)), "top1_difference": float(diff.mean()),
                    "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
                    "mrr_difference": float(rr.mean()),
                    "mrr_ci95": [float(np.quantile(rr_boot, 0.025)), float(np.quantile(rr_boot, 0.975))]}
    # Design B
    b = driver_scores[driver_scores.design == "B"]
    report["design_B"] = {}
    for kind, g in (b.groupby("kind") if "kind" in b.columns and not b.empty else []):
        rows_b = []
        for row_id, gr in g.groupby("row_id"):
            s = {}
            for k in (0, 1):
                rem = gr[gr.view_id == f"b_{kind}_remove_{k}"].yes_no_log_odds
                ctl = gr[(gr.view_id == f"b_{kind}_control_{k}")]
                if rem.empty or ctl.empty or not bool(ctl.matched_control_valid.iloc[0]):
                    break
                s[k] = float(ctl.yes_no_log_odds.iloc[0]) - float(rem.iloc[0])
            if len(s) == 2:
                rows_b.append({"row_id": row_id, "first_ranked_above": s[0] > s[1], "s_first": s[0], "s_second": s[1]})
        frame = pd.DataFrame(rows_b)
        if frame.empty:
            continue
        report["design_B"][kind] = {
            "images": int(len(frame)),
            "share_first_above_second": float(frame.first_ranked_above.mean()),
            "ci95": analysis.row_bootstrap_ci(frame.first_ranked_above.astype(float), frame.row_id, args.bootstrap, rng),
            "mean_s_first": float(frame.s_first.mean()), "mean_s_second": float(frame.s_second.mean()),
            "note": "cue: first = planted cue, second = planted irrelevant; negative: two irrelevant plants (chance 0.5)",
        }
    write_json_atomic(out / f"summary_{args.model}{'_' + args.tag if args.tag else ''}.json", report)
    print(json.dumps(report, indent=2))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("render", "score", "analyze"):
        p = sub.add_parser(name)
        p.add_argument("--out-dir", required=True)
        p.add_argument("--ann-file", default=str(configs.ANN_FILE))
        p.add_argument("--image-dir", default=str(configs.IMAGE_DIR))
        if name == "render":
            p.add_argument("--row-ids", default=str(DATA / "cohorts" / "drivers_rows.txt"))
            p.add_argument("--designs", default="AB", choices=["AB", "A"],
                           help="A = design A only (the second set)")
        if name in ("score", "analyze"):
            p.add_argument("--model", default="qwen25vl7b", choices=sorted(configs.ATTRIBUTION))
            # A slice of the fixed row list: the first 100 images fix the thresholds, the others are evaluated.
            p.add_argument("--row-ids", default=str(DATA / "cohorts" / "drivers_rows.txt"))
            p.add_argument("--skip", type=int, default=0)
            p.add_argument("--count", type=int, default=None)
        if name == "score":
            p.add_argument("--mock", action="store_true")
        if name == "analyze":
            p.add_argument("--tag", default="", help="suffix of the summary file, e.g. evaluation")
            p.add_argument("--attribution-run", required=True)
            p.add_argument("--saliency-scores", default=None,
                           help="object scores of the saliency baseline (default: rise_object_scores_<model>.jsonl "
                                "in --out-dir when present; 'none' leaves the baseline out)")
            p.add_argument("--bootstrap", type=int, default=5000)
            p.add_argument("--seed", type=int, default=20260810)
    args = parser.parse_args(argv)
    return {"render": cmd_render, "score": cmd_score, "analyze": cmd_analyze}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
