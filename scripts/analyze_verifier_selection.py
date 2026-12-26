#!/usr/bin/env python
"""Which views the verification screen retains, and how persistence differs between retained and flagged views.

Usage:
  python scripts/analyze_verifier_selection.py --measurement-dir $WORK/measurement --verification-dir $WORK/verification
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


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return [None, None]
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(float(c - h), 4), round(float(c + h), 4)]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--measurement-dir", required=True)
    parser.add_argument("--verification-dir", required=True)
    args = parser.parse_args(argv)
    measurement_dir, verification_dir = Path(args.measurement_dir), Path(args.verification_dir)
    verified = {(v["erasure"], v["row_id"]) for v in read_jsonl(verification_dir / "verified_removals.jsonl")}
    report: dict = {}
    for f in sorted(measurement_dir.glob("*__*/scores.jsonl")):
        model, operator = f.parent.name.split("__", 1)
        s = pd.DataFrame(read_jsonl(f))
        if "query_type" in s:
            s = s[s.query_type.fillna("target") == "target"]
        s = s[s.prompt_id == "evidence_strict"]
        piv = s.pivot_table(index="row_id", columns="view_type", values="p_yes", aggfunc="first")
        piv = piv[(piv.observed >= 0.5) & (piv.target_crop >= 0.5)].dropna(subset=["target_erased"])
        keep = np.array([(operator, r) in verified for r in piv.index])
        yes = (piv.target_erased >= 0.5).to_numpy()
        cell = {}
        for name, mask in (("all", np.ones(len(piv), bool)), ("verified", keep), ("flagged", ~keep)):
            n, k = int(mask.sum()), int((yes & mask).sum())
            cell[name] = {"images": n, "persistent": k, "rate": round(k / n, 4) if n else None, "wilson95": wilson(k, n)}
        report.setdefault(model, {})[operator] = cell
    write_json_atomic(verification_dir / "verifier_selection.json", report)
    for model, ops in report.items():
        for operator, cell in sorted(ops.items()):
            a, v, fl = cell["all"], cell["verified"], cell["flagged"]
            print(f"{model:14s} {operator:22s} all {a['persistent']:3d}/{a['images']:3d} = {a['rate']:.3f} | verified {v['persistent']:3d}/{v['images']:3d} = {v['rate']:.3f} "
                  f"| flagged {fl['persistent']:3d}/{fl['images']:3d} = {fl['rate'] if fl['rate'] is not None else float('nan'):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
