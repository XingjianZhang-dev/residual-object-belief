#!/usr/bin/env python
"""Persistence by supercategory of the removed target.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


HOUSEHOLD_SUPERCATEGORIES = {
    "kitchen",
    "furniture",
    "electronic",
    "appliance",
    "indoor",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", action="append", required=True)
    parser.add_argument("--rows-file", required=True)
    parser.add_argument("--ann-file", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260810)
    return parser.parse_args()


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def percentile_ci(values: list[float], rng: np.random.Generator, n_boot: int) -> list[float]:
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return [float("nan"), float("nan")]
    draws = rng.integers(0, array.size, size=(n_boot, array.size))
    means = array[draws].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def difference_ci(
    left: list[float], right: list[float], rng: np.random.Generator, n_boot: int
) -> list[float]:
    left_array = np.asarray(left, dtype=float)
    right_array = np.asarray(right, dtype=float)
    if left_array.size == 0 or right_array.size == 0:
        return [float("nan"), float("nan")]
    left_draws = rng.integers(0, left_array.size, size=(n_boot, left_array.size))
    right_draws = rng.integers(0, right_array.size, size=(n_boot, right_array.size))
    deltas = left_array[left_draws].mean(axis=1) - right_array[right_draws].mean(axis=1)
    return [float(np.quantile(deltas, 0.025)), float(np.quantile(deltas, 0.975))]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    rows = read_jsonl(args.rows_file)
    row_by_id = {str(row["row_id"]): row for row in rows}
    annotations = json.loads(Path(args.ann_file).read_text(encoding="utf-8"))
    supercategory_by_name = {
        str(category["name"]): str(category.get("supercategory", "unknown"))
        for category in annotations["categories"]
    }
    rng = np.random.default_rng(args.seed)
    summary_rows: list[dict[str, Any]] = []
    animal_household_rows: list[dict[str, Any]] = []
    persistence_by_source_prompt: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}

    for score_path in args.scores:
        score_rows = [
            row
            for row in read_jsonl(score_path)
            if row.get("query_type", "target") == "target"
            and str(row["row_id"]) in row_by_id
        ]
        by_key = {
            (str(row["row_id"]), str(row["prompt_id"]), str(row.get("view_type", row.get("view_id")))): row
            for row in score_rows
        }
        prompts = sorted({str(row["prompt_id"]) for row in score_rows})
        model_id = str(score_rows[0].get("model_id", "unknown")) if score_rows else "unknown"
        erasure = str(score_rows[0].get("erasure", "unknown")) if score_rows else "unknown"
        for prompt_id in prompts:
            grounded_records: list[dict[str, Any]] = []
            for row_id, metadata in row_by_id.items():
                observed = by_key.get((row_id, prompt_id, "observed"))
                crop = by_key.get((row_id, prompt_id, "target_crop"))
                erased = by_key.get((row_id, prompt_id, "target_erased"))
                if not observed or not crop or not erased:
                    continue
                if float(observed["p_yes"]) < 0.5 or float(crop["p_yes"]) < 0.5:
                    continue
                category = str(metadata["target_category"])
                grounded_records.append(
                    {
                        "row_id": row_id,
                        "category": category,
                        "supercategory": supercategory_by_name.get(category, "unknown"),
                        "persistent": float(float(erased["p_yes"]) >= 0.5),
                        "p_yes": float(erased["p_yes"]),
                    }
                )
            persistence_by_source_prompt[(score_path, prompt_id)] = {
                record["row_id"]: record for record in grounded_records
            }
            grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for record in grounded_records:
                grouped[record["supercategory"]].append(record)
            for supercategory, records_for_group in sorted(grouped.items()):
                persistent = [record["persistent"] for record in records_for_group]
                per_category: dict[str, list[float]] = defaultdict(list)
                for record in records_for_group:
                    per_category[record["category"]].append(record["persistent"])
                summary_rows.append(
                    {
                        "score_source": score_path,
                        "model_id": model_id,
                        "erasure": erasure,
                        "prompt_id": prompt_id,
                        "supercategory": supercategory,
                        "grounded_rows": len(records_for_group),
                        "categories": len(per_category),
                        "grounded_false_yes_rate": float(np.mean(persistent)),
                        "grounded_false_yes_rate_ci": json.dumps(
                            percentile_ci(persistent, rng, args.bootstrap)
                        ),
                        "category_macro_false_yes_rate": float(
                            np.mean([np.mean(values) for values in per_category.values()])
                        ),
                        "mean_target_erased_p_yes": float(
                            np.mean([record["p_yes"] for record in records_for_group])
                        ),
                    }
                )
            animal = [
                record["persistent"]
                for record in grounded_records
                if record["supercategory"] == "animal"
            ]
            household = [
                record["persistent"]
                for record in grounded_records
                if record["supercategory"] in HOUSEHOLD_SUPERCATEGORIES
            ]
            animal_household_rows.append(
                {
                    "score_source": score_path,
                    "model_id": model_id,
                    "erasure": erasure,
                    "prompt_id": prompt_id,
                    "animal_grounded_rows": len(animal),
                    "household_grounded_rows": len(household),
                    "animal_false_yes_rate": float(np.mean(animal)) if animal else float("nan"),
                    "household_false_yes_rate": float(np.mean(household)) if household else float("nan"),
                    "animal_minus_household": (
                        float(np.mean(animal) - np.mean(household))
                        if animal and household
                        else float("nan")
                    ),
                    "animal_minus_household_ci": json.dumps(
                        difference_ci(animal, household, rng, args.bootstrap)
                    ),
                }
            )

    consensus_rows: list[dict[str, Any]] = []
    prompt_ids = sorted({prompt for _, prompt in persistence_by_source_prompt})
    for prompt_id in prompt_ids:
        source_maps = [
            records
            for (source, prompt), records in persistence_by_source_prompt.items()
            if prompt == prompt_id
        ]
        if len(source_maps) < 2:
            continue
        shared = set.intersection(*(set(records) for records in source_maps))
        common_rows = [row_id for row_id in source_maps[0] if row_id in shared]  # in the order of the cohort file
        grouped_consensus: dict[str, list[float]] = defaultdict(list)
        for row_id in common_rows:
            reference = source_maps[0][row_id]
            grouped_consensus[reference["supercategory"]].append(
                float(all(source[row_id]["persistent"] >= 0.5 for source in source_maps))
            )
        for supercategory, values in sorted(grouped_consensus.items()):
            consensus_rows.append(
                {
                    "prompt_id": prompt_id,
                    "supercategory": supercategory,
                    "engines": len(source_maps),
                    "complete_grounded_rows": len(values),
                    "consensus_false_yes_rate": float(np.mean(values)),
                    "consensus_false_yes_rate_ci": json.dumps(
                        percentile_ci(values, rng, args.bootstrap)
                    ),
                }
            )

    out_dir = Path(args.out_dir)
    write_csv(out_dir / "semantic_supercategory_persistence.csv", summary_rows)
    write_csv(out_dir / "animal_vs_household.csv", animal_household_rows)
    write_csv(out_dir / "semantic_supercategory_consensus.csv", consensus_rows)
    manifest = {
        "scores": args.scores,
        "rows_file": args.rows_file,
        "ann_file": args.ann_file,
        "grouping_source": "COCO category supercategory field",
        "household_supercategories": sorted(HOUSEHOLD_SUPERCATEGORIES),
        "grounded_definition": "observed p_yes >= 0.5 and target_crop p_yes >= 0.5",
        "bootstrap_unit": "image/row",
        "bootstrap_replicates": args.bootstrap,
        "outcome_blind_groups": True,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "analysis_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
