#!/usr/bin/env python
"""Score an existing manifest of rendered views with a model, prompt by prompt.

Adds a model or a prompt to a run without rendering its views again.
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

from residual_belief.models.hf_vlm import ScoredHfVLM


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
    parser.add_argument("--views-file", required=True)
    parser.add_argument(
        "--rows-file",
        default=None,
        help="Optional JSONL row allow-list for paired model-diversity subsets.",
    )
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--prompt", action="append", choices=sorted(PROMPTS), default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-pixels", type=int, default=512 * 512)
    parser.add_argument("--gpu-memory-fraction", type=float, default=0.35)
    parser.add_argument("--generation-audit-fraction", type=float, default=0.02)
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def selected_for_audit(record: dict[str, Any], fraction: float) -> bool:
    key = ":".join(
        str(record[field])
        for field in ["row_id", "view_id", "prompt_id", "target_category"]
    )
    return int(hashlib.sha256(key.encode()).hexdigest()[:12], 16) / float(16**12) < fraction


def parse_yes_no(text: str) -> str | None:
    match = re.search(r"\b(yes|no)\b", text.lower())
    return match.group(1) if match else None


def key(record: dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        str(record["row_id"]),
        str(record["view_id"]),
        str(record["prompt_id"]),
        str(record["target_category"]),
    )


def main() -> int:
    run_started = time.perf_counter()
    args = parse_args()
    views_path = Path(args.views_file)
    views = read_jsonl(views_path)
    if args.rows_file:
        allowed = {
            str(row["row_id"]) for row in read_jsonl(Path(args.rows_file))
        }
        views = [view for view in views if str(view["row_id"]) in allowed]
    prompt_ids = args.prompt or list(PROMPTS)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scores_path = out_dir / "scores.jsonl"
    completed = {key(row) for row in read_jsonl(scores_path)} if scores_path.exists() else set()
    tasks = []
    for view in views:
        for prompt_id in prompt_ids:
            task = {
                **view,
                "prompt_id": prompt_id,
                "prompt": PROMPTS[prompt_id].format(target=view["target_category"]),
            }
            if key(task) not in completed:
                tasks.append(task)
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
    for start in tqdm(range(0, len(tasks), args.batch_size), desc="score-generic-views"):
        batch = tasks[start : start + args.batch_size]
        scores = model.score_batch(
            [row["path"] for row in batch], [row["prompt"] for row in batch]
        )
        append_jsonl(
            scores_path,
            [
                {
                    **task,
                    "query_type": "target",
                    "query_label": task["target_category"],
                    "model_id": args.model_id,
                    **score,
                }
                for task, score in zip(batch, scores)
            ],
        )
    score_seconds = time.perf_counter() - score_started

    score_rows = read_jsonl(scores_path)
    audit_candidates = [
        row for row in score_rows if selected_for_audit(row, args.generation_audit_fraction)
    ]
    audit_rows = []
    audit_started = time.perf_counter()
    for start in tqdm(
        range(0, len(audit_candidates), args.batch_size), desc="generation-audit"
    ):
        batch = audit_candidates[start : start + args.batch_size]
        generated = model.generate_batch(
            [row["path"] for row in batch], [row["prompt"] for row in batch]
        )
        for record, raw in zip(batch, generated):
            generated_answer = parse_yes_no(raw)
            scored_answer = "yes" if float(record["p_yes"]) >= 0.5 else "no"
            audit_rows.append(
                {
                    "row_id": record["row_id"],
                    "view_id": record["view_id"],
                    "prompt_id": record["prompt_id"],
                    "target_category": record["target_category"],
                    "p_yes": record["p_yes"],
                    "scored_answer": scored_answer,
                    "generated_output": raw,
                    "generated_answer": generated_answer,
                    "agreement": (
                        generated_answer == scored_answer
                        if generated_answer is not None
                        else None
                    ),
                }
            )
    write_jsonl(out_dir / "generation_score_audit.jsonl", audit_rows)
    parseable = [row for row in audit_rows if row["agreement"] is not None]
    audit_seconds = time.perf_counter() - audit_started
    manifest = {
        "views_file": str(views_path.resolve()),
        "rows_allowlist": (
            str(Path(args.rows_file).resolve()) if args.rows_file else None
        ),
        "model_id": args.model_id,
        "rows": len({str(view["row_id"]) for view in views}),
        "views": len(views),
        "prompts": prompt_ids,
        "score_records": len(score_rows),
        "generation_audit_records": len(audit_rows),
        "generation_score_agreement": (
            sum(bool(row["agreement"]) for row in parseable) / len(parseable)
            if parseable
            else None
        ),
        "runtime_seconds": {
            "model_load": model_load_seconds,
            "scoring_pending_tasks": score_seconds,
            "generation_audit": audit_seconds,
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
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
