#!/usr/bin/env python
"""Vision-language judges given the observed image beside the edited one.

Usage:
  python scripts/judge_with_observed_image.py score --measurement-dir $WORK/measurement --out-dir $WORK/judges_pair --model qwen25vl7b
  python scripts/judge_with_observed_image.py analyze --verified $WORK/verification/verified_removals.jsonl --out-dir $WORK/judges_pair
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from residual_belief import configs  # noqa: E402
from residual_belief.io import append_jsonl, done_keys, read_jsonl, stable_unit, write_json_atomic  # noqa: E402

OPERATORS = ["bbox_mean", "telea", "lama_modelscope", "photoreal_objectclear"]
JUDGES = ["qwen25vl7b", "llava_ov7b", "internvl35_8b"]
SEED = 20261225
KEY = ["erasure", "row_id", "prompt_id"]


def load_views(measurement_dir: Path, operators: list[str]) -> dict[tuple[str, str], dict[str, dict]]:
    """(erasure, row_id) -> view_type -> view record, from the rendered runs (Qwen-named folders)."""
    out: dict[tuple[str, str], dict[str, dict]] = {}
    for operator in operators:
        views_file = measurement_dir / f"qwen25vl7b__{operator}" / "views.jsonl"
        if not views_file.exists():
            raise SystemExit(f"missing {views_file}")
        for view in read_jsonl(views_file):
            out.setdefault((view["erasure"], view["row_id"]), {})[view["view_type"]] = view
    return out


def make_pair_scorer(scorer):
    """The reference scorer with two images per query (first, second); one query per call."""
    from PIL import Image

    base = getattr(scorer, "_model", scorer)
    pair = copy.copy(base)

    def _prepare_batch(self, pairs, prompts):
        if len(pairs) != 1 or len(prompts) != 1:
            raise ValueError("pair queries are scored one per call")
        (first, second), prompt = pairs[0], prompts[0]
        messages = [{"role": "user", "content": [
            {"type": "image", "image": first}, {"type": "image", "image": second}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images = [Image.open(first).convert("RGB"), Image.open(second).convert("RGB")]
        inputs = self.processor(images=images, text=[text], padding=True, return_tensors="pt")
        return {key: value.to(self.device) if hasattr(value, "to") else value for key, value in inputs.items()}

    pair._prepare_batch = types.MethodType(_prepare_batch, pair)
    return pair


class MockPair:
    def __init__(self, mock):
        self._mock = mock

    def score_batch(self, pairs, prompts):
        return self._mock.score_batch([p[1] for p in pairs], prompts)

    def generate_batch(self, pairs, prompts, max_new_tokens: int = 4):
        return self._mock.generate_batch([p[1] for p in pairs], prompts)


def cmd_score(args: argparse.Namespace) -> int:
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    operators = [op for op in args.operators.split(",") if op]
    if any(op not in OPERATORS for op in operators):
        raise SystemExit(f"unknown operator in {operators}")
    views = load_views(Path(args.measurement_dir), operators)
    keys = sorted(views)
    if args.limit:
        keys = keys[: args.limit]
    for key in keys:
        missing = {"observed", "target_erased", "target_matched_random_edit"} - set(views[key])
        if missing:
            raise SystemExit(f"{key}: missing views {sorted(missing)}")
    if args.mock:
        from residual_belief.scoring import MockScorer

        single, batch = MockScorer(), 4
        pair = MockPair(single)
        settings: dict[str, Any] = {"mock": True}
    else:
        from residual_belief.scoring import make_scorer

        stage = "measurement" if args.model in configs.MEASUREMENT else "attribution"
        single, settings = make_scorer(args.model, stage, local_files_only=True)
        batch = settings["batch_size"]
        pair = make_pair_scorer(single)
    started = time.perf_counter()

    def run_single(name: str, prompts: dict[str, str]) -> None:
        path = out / f"{name}_{args.model}.jsonl"
        done = done_keys(path, KEY)
        tasks = [(views[k]["target_erased"], pid, text.format(target=views[k]["target_erased"]["target_category"]))
                 for k in keys for pid, text in prompts.items() if (k[0], k[1], pid) not in done]
        for start in range(0, len(tasks), batch):
            chunk = tasks[start : start + batch]
            scores = single.score_batch([t[0]["path"] for t in chunk], [t[2] for t in chunk])
            append_jsonl(path, [{"erasure": v["erasure"], "row_id": v["row_id"], "target_category": v["target_category"],
                                 "path": v["path"], "prompt_id": pid, "prompt": prompt, "model": args.model, **s}
                                for (v, pid, prompt), s in zip(chunk, scores)])
        print(f"{name}: {len(tasks)} new tasks, {time.perf_counter() - started:.0f}s", flush=True)

    run_single("presence", {"evidence_strict": configs.PROMPTS["evidence_strict"]})
    run_single("single", configs.JUDGE_PROMPTS)

    path = out / f"pair_{args.model}.jsonl"
    pair_key = ["erasure", "row_id", "kind", "prompt_id"]
    done = done_keys(path, pair_key)
    tasks = []
    for k in keys:
        v = views[k]
        for kind, second in [("removal", v["target_erased"]), ("control", v["target_matched_random_edit"])]:
            for pid, text in configs.PAIR_JUDGE_PROMPTS.items():
                tasks.append((k, kind, pid, (v["observed"]["path"], second["path"]), text.format(target=second["target_category"])))
    # Gate: the first 16 pair queries scored twice give identical log-odds.
    probe = tasks[:16]
    first = [pair.score_batch([t[3]], [t[4]])[0]["yes_no_log_odds"] for t in probe]
    second_pass = [pair.score_batch([t[3]], [t[4]])[0]["yes_no_log_odds"] for t in probe]
    deterministic = bool(first == second_pass)
    print(f"pair determinism gate: {'PASS' if deterministic else 'FAIL'} ({len(probe)} queries)", flush=True)
    if not deterministic:
        write_json_atomic(out / f"score_manifest_{args.model}.json", {"model": args.model, "pair_deterministic": False,
                                                                     "first": first, "second": second_pass})
        return 3
    todo = [t for t in tasks if (t[0][0], t[0][1], t[1], t[2]) not in done]
    for index, (k, kind, pid, paths, prompt) in enumerate(todo):
        s = pair.score_batch([paths], [prompt])[0]
        append_jsonl(path, [{"erasure": k[0], "row_id": k[1], "kind": kind, "prompt_id": pid, "prompt": prompt,
                             "first_path": paths[0], "second_path": paths[1], "model": args.model, **s}])
        if index % 500 == 0:
            print(f"pair: {index + 1}/{len(todo)} new tasks, {time.perf_counter() - started:.0f}s", flush=True)
    records = read_jsonl(path)
    audit = [r for r in records if stable_unit(f"{r['erasure']}:{r['row_id']}:{r['kind']}:{r['prompt_id']}") < args.audit_fraction]
    parsed_n, agree = 0, 0
    for r in audit:
        text = pair.generate_batch([(r["first_path"], r["second_path"])], [r["prompt"]])[0].strip().lower()
        answer = "yes" if text.startswith("yes") else "no" if text.startswith("no") else None
        if answer is not None:
            parsed_n += 1
            agree += int(answer == ("yes" if r["p_yes"] >= 0.5 else "no"))
    expected = {"presence": len(keys), "single": len(keys) * len(configs.JUDGE_PROMPTS), "pair": len(tasks)}
    have = {"presence": len(done_keys(out / f"presence_{args.model}.jsonl", KEY)),
            "single": len(done_keys(out / f"single_{args.model}.jsonl", KEY)), "pair": len(done_keys(path, pair_key))}
    write_json_atomic(out / f"score_manifest_{args.model}.json", {
        "model": args.model, "operators": operators, "settings": {k: v for k, v in settings.items()}, "pair_deterministic": deterministic,
        "generation_audit_records": len(audit), "generation_audit_parsed": parsed_n,
        "generation_score_agreement": (agree / parsed_n) if parsed_n else None,
        "expected": expected, "have": have, "complete": all(have[k] >= expected[k] for k in expected),
        "mock": bool(args.mock), "seconds": round(time.perf_counter() - started, 1),
    })
    return 0


def _difference(frame, n_boot: int, rng) -> dict[str, Any]:
    """Failure rate with and without the belief, and the image-bootstrap interval of the difference."""
    with_belief = frame[frame.belief]
    without = frame[~frame.belief]
    out: dict[str, Any] = {
        "views": int(len(frame)), "failures": int(frame.failure.sum()), "failure_rate": float(frame.failure.mean()) if len(frame) else None,
        "views_with_belief": int(len(with_belief)), "views_without_belief": int(len(without)),
        "failure_rate_with_belief": float(with_belief.failure.mean()) if len(with_belief) else None,
        "failure_rate_without_belief": float(without.failure.mean()) if len(without) else None,
    }
    if len(with_belief) and len(without):
        out["difference"] = out["failure_rate_with_belief"] - out["failure_rate_without_belief"]
        by_image = {image: group[["belief", "failure"]].to_numpy() for image, group in frame.groupby("row_id")}
        images = list(by_image)
        boot = []
        for _ in range(n_boot):
            sample = np.concatenate([by_image[images[i]] for i in rng.integers(0, len(images), size=len(images))])
            b, f = sample[:, 0].astype(bool), sample[:, 1].astype(bool)
            if b.any() and (~b).any():
                boot.append(f[b].mean() - f[~b].mean())
        out["difference_ci95"] = [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))] if boot else None
    return out


def cmd_analyze(args: argparse.Namespace) -> int:
    import pandas as pd

    out = Path(args.out_dir)
    verified = pd.DataFrame(read_jsonl(args.verified))[["erasure", "row_id"]].drop_duplicates()
    judged = {operator for manifest in out.glob("score_manifest_*.json")
              for operator in json.loads(manifest.read_text()).get("operators") or []}
    if judged:  # the verified removals of the operators that the judges have seen
        verified = verified[verified.erasure.isin(judged)]
    rng = np.random.default_rng(SEED)
    report: dict[str, Any] = {"seed": SEED, "bootstrap": args.bootstrap,
                              "verified_views": int(len(verified)), "verified_images": int(verified.row_id.nunique()),
                              "verified_by_operator": verified.erasure.value_counts().to_dict(), "models": {}}
    for model in JUDGES + ["qwen3vl32b"]:
        manifest_path = out / f"score_manifest_{model}.json"
        if not manifest_path.exists():
            continue
        manifest = json.loads(manifest_path.read_text())
        audit_ok = manifest.get("generation_score_agreement") is None or manifest["generation_score_agreement"] >= 0.95
        entry: dict[str, Any] = {"complete": bool(manifest.get("complete")), "operators": manifest.get("operators"),
                                 "pair_deterministic": bool(manifest.get("pair_deterministic")),
                                 "generation_score_agreement": manifest.get("generation_score_agreement"),
                                 "pair_score_reliable": bool(manifest.get("pair_deterministic")) and audit_ok}
        dedup = lambda name, key: pd.DataFrame(read_jsonl(out / f"{name}_{model}.jsonl")).drop_duplicates(key, keep="last")  # noqa: E731
        presence = dedup("presence", KEY)
        presence["belief"] = presence.p_yes >= 0.5
        belief = presence[["erasure", "row_id", "belief"]]
        single = dedup("single", KEY)
        pair = dedup("pair", ["erasure", "row_id", "kind", "prompt_id"])
        entry["belief_rate_verified"] = float(verified.merge(belief, on=["erasure", "row_id"]).belief.mean())
        entry["single"], entry["pair"], entry["positive_control_no_rate"], entry["pair_yes_rate_verified"] = {}, {}, {}, {}
        for prompt, group in single.groupby("prompt_id"):
            frame = verified.merge(group, on=["erasure", "row_id"]).merge(belief, on=["erasure", "row_id"])
            frame["failure"] = frame.p_yes < 0.5
            entry["single"][prompt] = _difference(frame, args.bootstrap, rng)
            entry["single"][prompt]["by_operator"] = {op: {"views": int(len(g)), "failure_rate": float(g.failure.mean()),
                                                           "belief_rate": float(g.belief.mean())} for op, g in frame.groupby("erasure")}
        for prompt, group in pair.groupby("prompt_id"):
            removal = verified.merge(group[group.kind == "removal"], on=["erasure", "row_id"]).merge(belief, on=["erasure", "row_id"])
            removal["failure"] = removal.p_yes < 0.5
            entry["pair"][prompt] = _difference(removal, args.bootstrap, rng)
            entry["pair"][prompt]["by_operator"] = {op: {"views": int(len(g)), "failure_rate": float(g.failure.mean()),
                                                         "belief_rate": float(g.belief.mean())} for op, g in removal.groupby("erasure")}
            control = group[group.kind == "control"]
            entry["positive_control_no_rate"][prompt] = float((control.p_yes < 0.5).mean()) if len(control) else None
            entry["pair_yes_rate_verified"][prompt] = float((removal.p_yes >= 0.5).mean()) if len(removal) else None
        pc, yes = entry["positive_control_no_rate"].get("pair_removed"), entry["pair_yes_rate_verified"].get("pair_removed")
        entry["assessed_as_judge_of_pairs"] = bool(entry["pair_score_reliable"] and entry["complete"] and pc is not None and pc >= 0.70
                                             and yes is not None and yes >= 0.50)
        report["models"][model] = entry

    write_json_atomic(out / "report.json", report)
    print(json.dumps(report, indent=1))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    score = sub.add_parser("score")
    score.add_argument("--measurement-dir", required=True)
    score.add_argument("--out-dir", required=True)
    score.add_argument("--model", required=True, choices=sorted(configs.ATTRIBUTION))
    score.add_argument("--operators", default=",".join(OPERATORS), help="comma-separated; those whose views are present")
    score.add_argument("--limit", type=int, default=None)
    score.add_argument("--audit-fraction", type=float, default=0.03)
    score.add_argument("--mock", action="store_true")
    analyze = sub.add_parser("analyze")
    analyze.add_argument("--verified", required=True)
    analyze.add_argument("--out-dir", required=True)
    analyze.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args(argv)
    return cmd_score(args) if args.command == "score" else cmd_analyze(args)


if __name__ == "__main__":
    raise SystemExit(main())
