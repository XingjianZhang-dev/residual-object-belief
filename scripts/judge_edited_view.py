#!/usr/bin/env python
r"""Vision-language judges asked, of the edited view alone, whether the removal has succeeded.

Usage:
  python scripts/judge_edited_view.py score --measurement-dir $WORK/measurement --verified $WORK/verification/verified_removals.jsonl \
      --out-dir $WORK/judges --model qwen25vl7b
  python scripts/judge_edited_view.py analyze --measurement-dir $WORK/measurement --verified ... --out-dir $WORK/judges
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from residual_belief import configs  # noqa: E402
from residual_belief.io import append_jsonl, done_keys, read_jsonl, write_json_atomic  # noqa: E402


def removal_views(measurement_dir: Path, model: str, verified: set[tuple[str, str]]) -> list[dict]:
    views = []
    for views_file in sorted(measurement_dir.glob(f"{model}__*/views.jsonl")) or sorted(measurement_dir.glob("qwen25vl7b__*/views.jsonl")):
        for view in read_jsonl(views_file):
            if view["view_type"] == "target_erased" and (view["erasure"], view["row_id"]) in verified:
                views.append(view)
    return views


def cmd_score(args) -> int:
    from residual_belief.scoring import MockScorer, make_scorer

    verified = {(r["erasure"], r["row_id"]) for r in read_jsonl(args.verified)}
    views = removal_views(Path(args.measurement_dir), args.model, verified)
    path = Path(args.out_dir) / f"judge_{args.model}.jsonl"
    done = done_keys(path, ["erasure", "row_id", "prompt_id"])
    tasks = [(v, p, text.format(target=v["target_category"])) for v in views
             for p, text in configs.JUDGE_PROMPTS.items() if (v["erasure"], v["row_id"], p) not in done]
    if args.mock:
        model, batch = MockScorer(), 8
    else:
        model, settings = make_scorer(args.model, "measurement", local_files_only=True)
        batch = settings["batch_size"]
    for start in range(0, len(tasks), batch):
        chunk = tasks[start : start + batch]
        scores = model.score_batch([t[0]["path"] for t in chunk], [t[2] for t in chunk])
        append_jsonl(path, [{"erasure": v["erasure"], "row_id": v["row_id"], "target_category": v["target_category"],
                             "path": v["path"], "prompt_id": p, "prompt": prompt, "model": args.model, **s}
                            for (v, p, prompt), s in zip(chunk, scores)])
    return 0


def cmd_analyze(args) -> int:
    from scipy.stats import fisher_exact

    measurement_dir = Path(args.measurement_dir)
    out = Path(args.out_dir)
    report = {}
    for judge_file in sorted(out.glob("judge_*.jsonl")):
        model = judge_file.stem[len("judge_"):]
        judge = pd.DataFrame(read_jsonl(judge_file))
        presence = []
        for scores_file in sorted(measurement_dir.glob(f"{model}__*/scores.jsonl")):
            s = pd.DataFrame(read_jsonl(scores_file))
            if "query_type" in s:
                s = s[s.query_type.fillna("target") == "target"]
            s = s[(s.view_type == "target_erased") & (s.prompt_id == "evidence_strict")]
            presence.append(s[["erasure", "row_id", "p_yes"]].rename(columns={"p_yes": "presence_p_yes"}))
        if not presence:
            continue
        merged = judge.merge(pd.concat(presence), on=["erasure", "row_id"], how="inner")
        merged["judged_failure"] = merged.p_yes < 0.5
        merged["residual_belief"] = merged.presence_p_yes >= 0.5
        rng = np.random.default_rng(args.seed)
        entry = {}
        for prompt, group in merged.groupby("prompt_id"):
            table = pd.crosstab(group.residual_belief, group.judged_failure).reindex(index=[True, False], columns=[True, False], fill_value=0)
            with_belief = group[group.residual_belief].judged_failure.mean()
            without = group[~group.residual_belief].judged_failure.mean()
            images = group.row_id.unique()
            boot = []
            for _ in range(args.bootstrap):
                sample = group[group.row_id.isin(rng.choice(images, size=len(images), replace=True))]
                a = sample[sample.residual_belief].judged_failure.mean()
                b = sample[~sample.residual_belief].judged_failure.mean()
                if np.isfinite(a) and np.isfinite(b):
                    boot.append(a - b)
            entry[prompt] = {
                "verified_removal_views": int(len(group)),
                "judged_failure_rate": float(group.judged_failure.mean()),
                "failure_rate_with_residual_belief": float(with_belief) if np.isfinite(with_belief) else None,
                "failure_rate_without_residual_belief": float(without) if np.isfinite(without) else None,
                "risk_difference_ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))] if boot else None,
                "fisher_p": float(fisher_exact(table.to_numpy())[1]),
                "table_belief_x_failure": table.to_numpy().tolist(),
            }
        report[model] = entry
    write_json_atomic(out / "summary.json", report)
    print(json.dumps(report, indent=2))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ["score", "analyze"]:
        p = sub.add_parser(name)
        p.add_argument("--measurement-dir", required=True)
        p.add_argument("--verified", required=True)
        p.add_argument("--out-dir", required=True)
        if name == "score":
            p.add_argument("--model", required=True, choices=sorted(configs.MEASUREMENT))
            p.add_argument("--mock", action="store_true")
        else:
            p.add_argument("--bootstrap", type=int, default=2000)
            p.add_argument("--seed", type=int, default=20260810)
    args = parser.parse_args(argv)
    return cmd_score(args) if args.command == "score" else cmd_analyze(args)


if __name__ == "__main__":
    raise SystemExit(main())
