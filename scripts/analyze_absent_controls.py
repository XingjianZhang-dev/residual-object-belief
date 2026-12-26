#!/usr/bin/env python
"""Analysis of the absent-category control of the attribution stage.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260810)
    return parser.parse_args()


def bootstrap_ci(values: np.ndarray, n: int, rng: np.random.Generator) -> list[float]:
    values = np.asarray(values, dtype=float)
    means = np.array([rng.choice(values, len(values), replace=True).mean() for _ in range(n)])
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = pd.DataFrame(
        json.loads(line)
        for line in Path(args.scores).read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    data["false_yes"] = data.p_yes >= 0.5
    rng = np.random.default_rng(args.seed)
    summary = []
    for key, group in data.groupby(["model_id", "control_type", "prompt_id"]):
        summary.append(
            {
                "model_id": key[0],
                "control_type": key[1],
                "prompt_id": key[2],
                "rows": int(group.row_id.nunique()),
                "false_yes_rate": float(group.false_yes.mean()),
                "false_yes_rate_bootstrap_ci": bootstrap_ci(
                    group.false_yes.to_numpy(), args.bootstrap, rng
                ),
                "mean_p_yes": float(group.p_yes.mean()),
                "mean_p_yes_bootstrap_ci": bootstrap_ci(
                    group.p_yes.to_numpy(), args.bootstrap, rng
                ),
            }
        )
    pd.DataFrame(summary).to_json(
        out_dir / "absent_summary_with_ci.jsonl", orient="records", lines=True
    )

    paired_rows = []
    for prompt_id, group in data.groupby("prompt_id"):
        wide_p = group.pivot(index="row_id", columns="control_type", values="p_yes").dropna()
        wide_y = group.pivot(index="row_id", columns="control_type", values="false_yes").dropna()
        difference = (
            wide_p.context_hard_absent - wide_p.random_absent
        ).to_numpy(dtype=float)
        table = pd.crosstab(
            wide_y.random_absent.astype(bool), wide_y.context_hard_absent.astype(bool)
        ).reindex(index=[False, True], columns=[False, True], fill_value=0)
        test = mcnemar(table.to_numpy(), exact=True)
        paired_rows.append(
            {
                "prompt_id": prompt_id,
                "paired_rows": len(wide_p),
                "hard_minus_random_false_yes_rate": float(
                    wide_y.context_hard_absent.mean() - wide_y.random_absent.mean()
                ),
                "hard_minus_random_mean_p_yes": float(difference.mean()),
                "hard_minus_random_mean_p_yes_bootstrap_ci": bootstrap_ci(
                    difference, args.bootstrap, rng
                ),
                "mcnemar_exact_p": float(test.pvalue),
                "discordant_random_no_hard_yes": int(table.loc[False, True]),
                "discordant_random_yes_hard_no": int(table.loc[True, False]),
            }
        )
    pd.DataFrame(paired_rows).to_json(
        out_dir / "hard_vs_random_paired.jsonl", orient="records", lines=True
    )
    category = (
        data.groupby(["prompt_id", "control_type", "target_category"])
        .agg(n=("row_id", "size"), false_yes_rate=("false_yes", "mean"), mean_p_yes=("p_yes", "mean"))
        .reset_index()
    )
    category.to_csv(out_dir / "absent_by_target_category.csv", index=False)
    manifest = {
        "rows": int(data.row_id.nunique()),
        "records": len(data),
        "bootstrap_unit": "row",
        "paired_hard_vs_random": True,
        "paired_binary_test": "exact McNemar",
        "selection_uses_model_outputs": False,
    }
    (out_dir / "absent_analysis_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
