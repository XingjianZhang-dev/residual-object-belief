#!/usr/bin/env python
"""Agreement of the target-removed probabilities across prompts.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize prompt robustness outputs.")
    parser.add_argument("--outputs", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def load_metrics(output_dir: str | Path) -> dict[str, Any]:
    output_dir = Path(output_dir)
    metrics = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
    return {
        "output_dir": str(output_dir),
        "grounded_residual_persistence_rate": metrics.get("grounded_residual_persistence_rate"),
        "random_absent_false_yes_rate": metrics.get("target_erased_random_absent_false_yes_rate"),
        "true_target_minus_random_absent_gap": metrics.get("true_target_minus_random_absent_gap"),
        "wrong_erasure_target_yes_rate": metrics.get("wrong_erasure_target_yes_rate"),
        "ambiguous_parse_rate": metrics.get("ambiguous_parse_rate"),
    }


def main() -> int:
    args = parse_args()
    rows = [load_metrics(path) for path in args.outputs]
    payload = {
        "prompts": rows,
        "min_grounded_rpr": min(
            row["grounded_residual_persistence_rate"]
            for row in rows
            if row["grounded_residual_persistence_rate"] is not None
        ),
        "min_true_target_minus_random_absent_gap": min(
            row["true_target_minus_random_absent_gap"]
            for row in rows
            if row["true_target_minus_random_absent_gap"] is not None
        ),
        "max_ambiguous_parse_rate": max(
            row["ambiguous_parse_rate"] for row in rows if row["ambiguous_parse_rate"] is not None
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(str(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
