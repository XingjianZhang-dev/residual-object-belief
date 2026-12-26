#!/usr/bin/env python
"""Score the BEAF benchmark with the first-token scorer and compute its metrics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from residual_belief.models.hf_vlm import ScoredHfVLM


TRANSITION = {
    ("TP", "TN"): "TU",
    ("FN", "FP"): "IG",
    ("TP", "FP"): "SBp",
    ("FN", "TN"): "SBn",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qna", required=True)
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260812)
    parser.add_argument("--audit-generations", type=int, default=64)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--repo-commit", default="unknown")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def original_name(image: str) -> str:
    # BEAF v1 contains manipulated files with both PNG and JPG extensions.
    # Their final ``_NN`` suffix identifies the edit; unedited originals do
    # not carry that suffix.
    match = re.fullmatch(r"(.+)_\d{2}\.(?:png|jpg|jpeg)", image, flags=re.IGNORECASE)
    if match:
        return match.group(1) + ".jpg"
    if image.lower().endswith((".jpg", ".jpeg")):
        return image
    raise ValueError(f"Unrecognized BEAF manipulated-image name: {image}")


def confusion(gt: str, prediction: str) -> str:
    return {
        ("yes", "yes"): "TP",
        ("no", "no"): "TN",
        ("yes", "no"): "FN",
        ("no", "yes"): "FP",
    }[(gt.lower(), prediction.lower())]


def cluster_counts(qna: list[dict[str, Any]], scored: dict[int, dict[str, Any]]) -> pd.DataFrame:
    original_predictions: dict[tuple[str, str], str] = {}
    original_confusions: dict[tuple[str, str], str] = {}
    rows: list[dict[str, Any]] = []
    for item in qna:
        if item["orig_img"]:
            key = (item["image"], item["question"])
            pred = scored[int(item["id"])] ["prediction"]
            original_predictions[key] = pred
            original_confusions[key] = confusion(item["gt"], pred)

    counters: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for item in qna:
        record = scored[int(item["id"])]
        pred = record["prediction"]
        outcome = confusion(item["gt"], pred)
        cluster = original_name(item["image"])
        counters[cluster][outcome] += 1
        if item["orig_img"]:
            continue
        key = (cluster, item["question"])
        if key not in original_confusions:
            raise KeyError(f"Manipulated QnA lacks original pair: {key}")
        before = original_confusions[key]
        if item["removed_q"]:
            counters[cluster]["removed_total"] += 1
            transition = TRANSITION.get((before, outcome))
            if transition is None:
                raise ValueError(f"Unexpected removed-object transition: {before}->{outcome}")
            counters[cluster][transition] += 1
        else:
            counters[cluster]["preserved_total"] += 1
            # This exactly matches the official correctness-flip definition.
            counters[cluster]["ID"] += int(before[0] != outcome[0])

    columns = ["TP", "FP", "TN", "FN", "TU", "IG", "SBp", "SBn", "ID",
               "removed_total", "preserved_total"]
    for cluster in sorted(counters):
        rows.append({"cluster": cluster, **{col: counters[cluster].get(col, 0) for col in columns}})
    return pd.DataFrame(rows)


def metrics_from_counts(counts: np.ndarray, columns: list[str]) -> dict[str, float]:
    value = dict(zip(columns, counts.astype(float)))
    total = value["TP"] + value["FP"] + value["TN"] + value["FN"]
    accuracy = (value["TP"] + value["TN"]) / total
    precision = value["TP"] / max(value["TP"] + value["FP"], 1.0)
    recall = value["TP"] / max(value["TP"] + value["FN"], 1.0)
    f1 = 2 * precision * recall / max(precision + recall, np.finfo(float).eps)
    removed = max(value["removed_total"], 1.0)
    preserved = max(value["preserved_total"], 1.0)
    tu = value["TU"] / removed
    identity_decision = value["ID"] / preserved
    f1_tuid = 2 * tu * (1 - identity_decision) / max(
        tu + (1 - identity_decision), np.finfo(float).eps
    )
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_precision_recall": f1,
        "TU": tu,
        "IG": value["IG"] / removed,
        "SBp": value["SBp"] / removed,
        "SBn": value["SBn"] / removed,
        "ID": identity_decision,
        "f1_TU_one_minus_ID": f1_tuid,
    }


def evaluate(
    qna: list[dict[str, Any]], scored_records: list[dict[str, Any]], repeats: int, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    scored = {int(row["id"]): row for row in scored_records}
    expected = {int(row["id"]) for row in qna}
    if set(scored) != expected:
        raise ValueError(f"Expected {len(expected)} IDs, found {len(scored)}")
    clusters = cluster_counts(qna, scored)
    count_columns = [column for column in clusters.columns if column != "cluster"]
    matrix = clusters[count_columns].to_numpy(dtype=np.int64)
    point = metrics_from_counts(matrix.sum(axis=0), count_columns)
    rng = np.random.default_rng(seed)
    draws = {metric: np.empty(repeats) for metric in point}
    for repeat in tqdm(range(repeats), desc="cluster-bootstrap"):
        indices = rng.integers(0, len(matrix), size=len(matrix))
        sample = metrics_from_counts(matrix[indices].sum(axis=0), count_columns)
        for metric, estimate in sample.items():
            draws[metric][repeat] = estimate
    summary = pd.DataFrame(
        [
            {
                "metric": metric,
                "estimate": estimate,
                "ci_lower": float(np.quantile(draws[metric], 0.025)),
                "ci_upper": float(np.quantile(draws[metric], 0.975)),
                "scale": "proportion",
                "bootstrap_unit": "original_image_cluster",
                "bootstrap_repeats": repeats,
            }
            for metric, estimate in point.items()
        ]
    )
    return summary, clusters


def main() -> int:
    args = parse_args()
    qna_path = Path(args.qna)
    qna = json.loads(qna_path.read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scores_path = out_dir / "beaf_scores.jsonl"
    completed = {int(row["id"]) for row in read_jsonl(scores_path)}
    pending = [item for item in qna if int(item["id"]) not in completed]

    if pending:
        model = ScoredHfVLM(args.model_id, local_files_only=args.local_files_only)
        image_dir = Path(args.image_dir)
        for start in tqdm(range(0, len(pending), args.batch_size), desc="BEAF-full"):
            batch = pending[start : start + args.batch_size]
            prompts = [item["question"] + " Answer yes or no." for item in batch]
            scored = model.score_batch(
                [str(image_dir / item["image"]) for item in batch],
                prompts,
            )
            audit_count = max(0, min(len(batch), args.audit_generations - start))
            generated = (
                model.generate_batch(
                    [str(image_dir / item["image"]) for item in batch[:audit_count]],
                    prompts[:audit_count],
                    max_new_tokens=8,
                )
                if audit_count
                else []
            )
            output_rows = []
            for index, (item, score) in enumerate(zip(batch, scored)):
                audit: dict[str, Any] = {}
                if index < audit_count:
                    answer = generated[index]
                    normalized = answer.strip().lower()
                    generated_binary = (
                        "yes" if normalized.startswith("yes")
                        else "no" if normalized.startswith("no")
                        else "other"
                    )
                    audit = {
                        "generated_answer": answer,
                        "generated_binary": generated_binary,
                        "score_generation_agree": generated_binary
                        == ("yes" if score["p_yes"] >= 0.5 else "no"),
                    }
                output_rows.append(
                    {
                        **item,
                        "model_id": args.model_id,
                        "prediction": "yes" if score["p_yes"] >= 0.5 else "no",
                        **score,
                        **audit,
                    }
                )
            append_jsonl(
                scores_path,
                output_rows,
            )

    records = read_jsonl(scores_path)
    summary, clusters = evaluate(qna, records, args.bootstrap, args.seed)
    summary.to_csv(out_dir / "beaf_metric_summary.csv", index=False)
    clusters.to_csv(out_dir / "beaf_cluster_counts.csv", index=False)
    official_answers = [
        {"id": int(row["id"]), "answer": "Yes." if row["prediction"] == "yes" else "No."}
        for row in sorted(records, key=lambda value: int(value["id"]))
    ]
    (out_dir / "beaf_answers_official_format.json").write_text(
        json.dumps(official_answers, indent=2), encoding="utf-8"
    )
    image_names = {item["image"] for item in qna}
    missing_images = sorted(name for name in image_names if not (Path(args.image_dir) / name).is_file())
    audited = [row for row in records if "generated_binary" in row]
    parsed_audits = [row for row in audited if row["generated_binary"] in {"yes", "no"}]
    manifest = {
        "benchmark": "BEAF_v1",
        "official_repository": "https://github.com/kaist-ami/BEAF",
        "official_repo_commit": args.repo_commit,
        "qna_sha256": hashlib.sha256(qna_path.read_bytes()).hexdigest(),
        "qna_records": len(qna),
        "unique_images": len(image_names),
        "original_image_clusters": int(clusters.shape[0]),
        "removed_object_transitions": int(clusters.removed_total.sum()),
        "preserved_object_transitions": int(clusters.preserved_total.sum()),
        "missing_images": missing_images,
        "model_id": args.model_id,
        "threshold": "p_yes >= 0.5",
        "generation_audit_records": len(audited),
        "generation_audit_parse_rate": (
            len(parsed_audits) / len(audited) if audited else None
        ),
        "generation_score_agreement": (
            sum(bool(row["score_generation_agree"]) for row in parsed_audits)
            / len(parsed_audits)
            if parsed_audits
            else None
        ),
        "bootstrap_unit": "original_image_cluster",
        "bootstrap_repeats": args.bootstrap,
        "official_constant_correction": {
            "repository_qna_records": len(qna),
            "official_script_hardcoded_total": 26118,
            "repository_removed_transitions": int(clusters.removed_total.sum()),
            "official_script_hardcoded_removed_transitions": 1727,
        },
    }
    (out_dir / "beaf_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(summary.to_json(orient="records", indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
