#!/usr/bin/env python
"""Consensus persistence over four removal operators, from the score files of their runs.

Usage:
  python scripts/measure_consensus.py --measurement-dir $WORK/measurement [--verified $WORK/verification/verified_removals.jsonl]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from residual_belief.io import read_jsonl, write_json_atomic  # noqa: E402

PROMPTS = ("evidence_strict", "neutral", "visible_strict")


def wilson(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(centre - half), float(centre + half)]


def table(scores: pd.DataFrame, prompt: str, keep: set | None) -> pd.DataFrame:
    data = scores[(scores.query_type.fillna("target") == "target") & (scores.prompt_id == prompt)]
    piv = data.pivot_table(index=["row_id", "erasure"], columns="view_type", values="p_yes", aggfunc="first").reset_index()
    piv = piv[(piv.observed >= 0.5) & (piv.target_crop >= 0.5)]
    wide = piv.pivot_table(index="row_id", columns="erasure", values="target_erased", aggfunc="first").dropna()
    if keep is not None:   # images whose removal no verifier flags under any operator
        wide = wide[wide.index.isin(keep)]
    return wide


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--measurement-dir", required=True)
    parser.add_argument("--verified", default=None, help="verified_removals.jsonl of verification (optional)")
    parser.add_argument("--out", default=None)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260810)
    args = parser.parse_args(argv)
    measurement_dir = Path(args.measurement_dir)
    runs: dict[str, list[Path]] = {}
    for f in sorted(measurement_dir.glob("*__*/scores.jsonl")):
        runs.setdefault(f.parent.name.split("__")[0], []).append(f)
    verified = None
    if args.verified:
        v = pd.DataFrame(read_jsonl(Path(args.verified)))
        verified = v.groupby("row_id").erasure.nunique()
    rng = np.random.default_rng(args.seed)
    report: dict = {"rule": "recognized image persists when at least 2 operators leave the target affirmed (P(yes) >= 0.5)", "models": {}}
    for model, files in runs.items():
        scores = pd.concat([pd.DataFrame(read_jsonl(f)) for f in files], ignore_index=True)
        if "query_type" not in scores:
            scores["query_type"] = "target"
        entry: dict = {}
        for prompt in PROMPTS:
            for label in (["all"] + (["verified_under_every_operator"] if verified is not None else [])):
                keep = None
                if label != "all":
                    k_ops = scores.erasure.nunique()
                    keep = set(verified[verified == k_ops].index)
                wide = table(scores, prompt, keep)
                n, k = len(wide), wide.shape[1]
                positive = (wide >= 0.5).sum(axis=1).to_numpy()
                cell = {"operators": list(wide.columns), "recognized_images": int(n)}
                for name, hit in (("at_least_2", positive >= 2), ("strict_majority", positive > k / 2), ("every_operator", positive == k),
                                  ("any_operator", positive >= 1)):
                    count = int(hit.sum())
                    boot = hit[rng.integers(0, n, size=(args.bootstrap, n))].mean(axis=1) if n else np.array([np.nan])
                    cell[name] = {"count": count, "rate": count / n if n else float("nan"), "wilson95": wilson(count, n),
                                  "bootstrap95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]}
                entry[f"{prompt}|{label}"] = cell
        report["models"][model] = entry
    out = Path(args.out) if args.out else measurement_dir / "consensus_all_operators.json"
    write_json_atomic(out, report)
    for model, entry in report["models"].items():
        for key, cell in entry.items():
            if key.startswith("evidence_strict"):
                a, s = cell["at_least_2"], cell["strict_majority"]
                print(f"{model:15s} {key:48s} k={len(cell['operators'])} n={cell['recognized_images']:3d} "
                      f">=2: {a['count']:3d} ({a['rate']:.3f}, Wilson [{a['wilson95'][0]:.3f}, {a['wilson95'][1]:.3f}])  "
                      f"majority: {s['count']:3d} ({s['rate']:.3f})  all: {cell['every_operator']['count']}  any: {cell['any_operator']['count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
