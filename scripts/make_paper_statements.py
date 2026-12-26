#!/usr/bin/env python
r"""Estimates quoted in the running text of the article that stand in no table and in no released summary.

They are computed from the image-level scores and the per-object analyses under data/ and written as one JSON
file. Intervals are 95% percentile intervals of a bootstrap over images (5,000 draws unless stated otherwise).

Usage:
  python scripts/unpack_data.py
  python scripts/make_paper_statements.py --out $RESIDUAL_BELIEF_WORK/statements.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_paper_tables import (BOX2000, DATA, FOUR, MODELS, STATISTICS, image_bootstrap, read_jsonl,  # noqa: E402
                               removal_and_region)

GAIN_MIN, MARGIN_MIN = 1.0, 0.5     # the sufficiency test that defines a driver object (log-odds)


def share(values, seed: int, draws: int = 5000) -> dict:
    """A share over images with its percentile interval."""
    values = np.asarray(values, dtype=float)
    means = values[np.random.default_rng(seed).integers(0, len(values), size=(draws, len(values)))].mean(axis=1)
    return {"estimate": float(values.mean()), "ci95": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))],
            "images": int(len(values)), "count": int(values.sum())}


def context_driven_consensus() -> dict:
    """Images whose target stays affirmed, with the edited region not affirmed, under at least two of the four
    operators (evidence-only prompt; 2,000 draws)."""
    out = {}
    for model in MODELS:
        frame = removal_and_region(model)
        frame = frame[(frame["observed_bbox_mean"] >= 0.5) & (frame["crop_bbox_mean"] >= 0.5)]
        context = np.stack([((frame[f"removed_{operator}"] >= 0.5) & ~(frame[f"region_{operator}"] >= 0.5)).to_numpy()
                            for operator in FOUR], axis=1)
        out[model] = share(context.sum(axis=1) >= 2, seed=20261225, draws=2000)
    return out


def per_object(prompt: str) -> pd.DataFrame:
    """The objects of the 2,000-image cohort that have a valid geometric control (Qwen2.5-VL-7B, box replacement)."""
    pairs = pd.read_csv(DATA / BOX2000 / "analysis/all_ablation_pairs_control_sensitivity.csv", low_memory=False)
    pairs = pairs[(pairs.prompt_id == prompt) & (pairs.matched_control_valid.astype(str) == "True")].copy()
    pairs["persist"] = (pairs.base_p_yes >= 0.5) & (pairs.observed_p_yes >= 0.5)
    return pairs


def specificity_by_fate() -> dict:
    neutral, evidence = per_object("neutral"), per_object("evidence_strict")
    return {"neutral, target no longer affirmed": image_bootstrap(neutral[~neutral.persist], 7003),
            "evidence-only, target still affirmed": image_bootstrap(evidence[evidence.persist], 7101)}


def specificity_under_consensus() -> dict:
    """Specificity under box replacement on the common cohort, by whether the target stays affirmed under at least
    two of the three operators applied to it (geometric controls, neutral prompt)."""
    box = {model: pd.read_csv(DATA / f"attribution/coco_500/box/pairs_geometric_{model}.csv") for model in MODELS if model != "qwen25vl7b"}
    qwen = pd.read_csv(DATA / STATISTICS / "pairs_geometric_qwen25vl7b.csv")
    box["qwen25vl7b"] = qwen[qwen.row_id.isin(set(box["llava_ov7b"].row_id))]
    out, seed = {}, 9700
    for model in MODELS:
        pairs = box[model]
        image = pairs.groupby("row_id").agg(observed=("observed_p_yes", "first"), box=("base_p_yes", "first"))
        for operator in ("telea", "lama"):
            other = pd.read_csv(DATA / f"attribution/coco_500/{operator}/pairs_geometric_{model}.csv")
            image = image.join(other.groupby("row_id").base_p_yes.first().rename(operator), how="left")
        removed = image[["box", "telea", "lama"]]
        consensus = removed.notna().all(axis=1) & (image.observed >= 0.5) & ((removed >= 0.5).sum(axis=1) >= 2)
        inside = pairs.row_id.map(consensus).astype(bool)
        out[model] = {"consensus": image_bootstrap(pairs[inside], seed + 1), "other images": image_bootstrap(pairs[~inside], seed + 4)}
        seed += 5
    return out


def drivers() -> dict:
    """How often a driver exists, where it lies, and how often the audit ranks it first (evaluation images)."""
    records = pd.DataFrame(read_jsonl(DATA / "drivers/pooled/scores_qwen25vl7b.jsonl"))
    evaluation = set((DATA / "cohorts/drivers_rows_pooled.txt").read_text().split())
    records = records[(records.design == "A") & records.row_id.isin(evaluation)]
    pairs = pd.read_csv(DATA / BOX2000 / "analysis/all_ablation_pairs_control_sensitivity.csv", low_memory=False)
    pairs = pairs[pairs.prompt_id == "neutral"]
    first = pairs.drop_duplicates("row_id").set_index("row_id")
    persists = ((first.base_p_yes >= 0.5) & (first.observed_p_yes >= 0.5)).reindex(sorted(evaluation)).fillna(False).astype(bool)
    objects = pairs.drop_duplicates(["row_id", "residual_annotation_id"]).set_index(["row_id", "residual_annotation_id"])
    audited = {row_id: group for row_id, group in pd.read_csv(DATA / STATISTICS / "pairs_localstat_qwen25vl7b.csv").groupby("row_id")}
    found = []
    for row_id, group in records.groupby("row_id"):
        empty = float(group[group.view_type == "none"].yes_no_log_odds.iloc[0])
        kept = group[group.view_type == "keep_one"]
        gains = sorted(zip(kept.kept_annotation_id.astype(int), kept.yes_no_log_odds - empty), key=lambda item: -item[1])
        if gains[0][1] < GAIN_MIN or (len(gains) > 1 and gains[0][1] - gains[1][1] < MARGIN_MIN):
            continue
        driver = gains[0][0]
        entry = {"row_id": row_id, "persist": bool(persists[row_id]), "gap": objects.target_bbox_gap_norm.get((row_id, float(driver))),
                 "surviving": len(gains), "ranked": False}
        candidates = audited.get(row_id)
        if candidates is not None and len(candidates) >= 2 and driver in set(candidates.residual_annotation_id.astype(int)):
            ids = candidates.residual_annotation_id.astype(int)
            position = [objects.loc[(row_id, float(j))] for j in ids]
            table = pd.DataFrame({"id": ids.to_numpy(), "specificity": candidates.specificity_log_odds.to_numpy(),
                                  "gap": [p.target_bbox_gap_norm for p in position], "area": [p.mask_area_frac for p in position],
                                  "distance": [p.target_center_distance_norm for p in position]})
            meeting = table[table.gap == 0]
            largest = (meeting.sort_values("area", ascending=False) if len(meeting) else table.sort_values("distance")).id.iloc[0]
            entry.update(ranked=True, candidates=len(table), first=bool(table.sort_values("specificity", ascending=False).id.iloc[0] == driver),
                         largest_meeting=bool(largest == driver))
        found.append(entry)
    found = pd.DataFrame(found)
    in_images = objects[objects.index.get_level_values(0).isin(set(found.row_id))]
    ranked = found[found.ranked]
    three = ranked[ranked.surviving >= 3]
    advantage = ranked["first"].astype(float) - ranked.largest_meeting.astype(float)
    return {
        "evaluation images": len(evaluation), "images with a driver": len(found), "share with a driver": len(found) / len(evaluation),
        "share with a driver, target still affirmed": float(found.persist.sum() / persists.sum()),
        "driver's box meets the target's": float((found.gap == 0).mean()),
        "surviving objects of these images whose box meets the target's": float((in_images.target_bbox_gap_norm == 0).mean()),
        "driver ranked first": share(ranked["first"], 9101),
        "largest object whose box meets the target's is the driver": share(ranked.largest_meeting, 9101),
        "advantage over the largest object whose box meets the target's": share(advantage, 9101),
        "three or more surviving objects: driver ranked first": share(three["first"], 9101),
        "three or more surviving objects: chance": float((1 / three.candidates).mean()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default="statements.json")
    args = parser.parse_args(argv)
    result = {"context-driven under at least two operators": context_driven_consensus(), "matched specificity by the fate of the belief": specificity_by_fate(),
              "matched specificity where the belief persists under two of three operators": specificity_under_consensus(), "driver objects": drivers()}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
