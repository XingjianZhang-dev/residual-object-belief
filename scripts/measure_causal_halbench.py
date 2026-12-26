#!/usr/bin/env python
"""Score Causal-HalBench with the first-token scorer and compute the benchmark's own metrics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

from tqdm import tqdm
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from residual_belief.eval.causal_halbench import normalize_answer, scene_bootstrap, score_items
from residual_belief.models.hf_vlm import ScoredHfVLM


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--dataset-id", default="MM-Hallu/Causal-HalBench")
    parser.add_argument("--split", default="train")
    parser.add_argument("--dataset-cache", required=True)
    parser.add_argument("--num-records", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-pixels", type=int, default=512 * 512)
    parser.add_argument("--gpu-memory-fraction", type=float, default=0.35)
    parser.add_argument("--generation-audit-fraction", type=float, default=0.02)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260810)
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args()


def append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def stable_audit(identifier: int, fraction: float) -> bool:
    digest = hashlib.sha256(f"causal-halbench:{identifier}:audit".encode()).hexdigest()
    return int(digest[:12], 16) / float(16**12) < fraction


def safe_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
    suffix = hashlib.sha256(name.encode()).hexdigest()[:12]
    return f"{suffix}_{cleaned}"


def materialize_image(image: Any, image_name: str, root: Path) -> str:
    path = root / f"{safe_name(image_name)}.png"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        image.convert("RGB").save(path, compress_level=2)
    return str(path)


def main() -> int:
    run_started = time.perf_counter()
    args = parse_args()
    from datasets import load_dataset

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(
        args.dataset_id,
        split=args.split,
        cache_dir=args.dataset_cache,
    )
    limit = len(dataset) if args.num_records is None else min(args.num_records, len(dataset))
    qa_data = [
        {key: dataset[index][key] for key in ["image_name", "question", "type", "answer", "id", "tag"]}
        for index in range(limit)
    ]
    image_root = out_dir / "images"
    scores_path = out_dir / "scores.jsonl"
    existing = read_jsonl(scores_path)
    completed = {int(row["id"]) for row in existing}
    tasks = []
    for index in tqdm(range(limit), desc="materialize"):
        record = dataset[index]
        identifier = int(record["id"])
        if identifier in completed:
            continue
        image_path = materialize_image(record["image"], str(record["image_name"]), image_root)
        prompt = str(record["question"]).strip()
        if "yes or no" not in prompt.lower():
            prompt += " Answer yes or no."
        tasks.append((identifier, image_path, prompt, record))

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    model_load_started = time.perf_counter()
    model = ScoredHfVLM(
        args.model_id,
        local_files_only=args.local_files_only,
        max_pixels=args.max_pixels,
        gpu_memory_fraction=args.gpu_memory_fraction,
    )
    model_load_seconds = time.perf_counter() - model_load_started
    score_started = time.perf_counter()
    for start in tqdm(range(0, len(tasks), args.batch_size), desc="score"):
        batch = tasks[start : start + args.batch_size]
        scored = model.score_batch(
            [row[1] for row in batch], [row[2] for row in batch]
        )
        output = []
        for (identifier, image_path, prompt, record), score in zip(batch, scored):
            output.append(
                {
                    "id": identifier,
                    "image_name": str(record["image_name"]),
                    "image_path": image_path,
                    "question": prompt,
                    "type": str(record["type"]),
                    "tag": str(record["tag"]),
                    "ground_truth": str(record["answer"]),
                    **score,
                }
            )
        append_jsonl(scores_path, output)
    score_seconds = time.perf_counter() - score_started

    scores = read_jsonl(scores_path)
    scores = [row for row in scores if int(row["id"]) in {int(q["id"]) for q in qa_data}]
    audit_candidates = [
        row for row in scores if stable_audit(int(row["id"]), args.generation_audit_fraction)
    ]
    generation_rows = []
    for start in tqdm(range(0, len(audit_candidates), args.batch_size), desc="audit"):
        batch = audit_candidates[start : start + args.batch_size]
        generated = model.generate_batch(
            [row["image_path"] for row in batch],
            [row["question"] for row in batch],
        )
        for row, text in zip(batch, generated):
            parsed = normalize_answer(text)
            scored_answer = "yes" if float(row["p_yes"]) >= 0.5 else "no"
            generation_rows.append(
                {
                    "id": row["id"],
                    "generated_output": text,
                    "generated_answer": parsed,
                    "scored_answer": scored_answer,
                    "agreement": parsed == scored_answer if parsed else None,
                }
            )
    with (out_dir / "generation_score_audit.jsonl").open("w", encoding="utf-8") as handle:
        for row in generation_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    responses = [
        {
            "image_name": row["image_name"],
            "type": row["type"],
            "answer": "yes" if float(row["p_yes"]) >= 0.5 else "no",
            "tag": row["tag"],
            "id": int(row["id"]),
        }
        for row in scores
    ]
    (out_dir / "responses.json").write_text(
        json.dumps(responses, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    metrics = score_items(qa_data, responses)
    metrics["scene_bootstrap_95_ci"] = scene_bootstrap(
        qa_data, responses, args.bootstrap, args.seed
    )
    valid_audit = [row for row in generation_rows if row["agreement"] is not None]
    metrics["generation_score_agreement"] = (
        float(sum(bool(row["agreement"]) for row in valid_audit) / len(valid_audit))
        if valid_audit
        else None
    )
    metrics["generation_audit_records"] = len(generation_rows)
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    manifest = {
        "dataset_id": args.dataset_id,
        "split": args.split,
        "dataset_records": len(dataset),
        "evaluated_records": limit,
        "model_id": args.model_id,
        "max_pixels": args.max_pixels,
        "gpu_memory_fraction": args.gpu_memory_fraction,
        "official_metrics": ["CAC", "NAC", "CHR", "CPR-target", "CPR-absent"],
        "additional_uncertainty": "scene-level paired bootstrap",
        "runtime_seconds": {
            "model_load": model_load_seconds,
            "scoring_pending_tasks": score_seconds,
            "total_current_invocation": time.perf_counter() - run_started,
        },
        "cuda_peak_memory_allocated_mib": (
            torch.cuda.max_memory_allocated() / (1024**2)
            if torch.cuda.is_available()
            else None
        ),
    }
    (out_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps({"manifest": manifest, "metrics": metrics}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
