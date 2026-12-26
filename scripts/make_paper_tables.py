#!/usr/bin/env python
r"""The rows of the paper's tables, computed from the released data.

Each table is written as LaTeX rows to <out>/<table>_rows.tex; nothing but the files under data/ is read.
Tables that draw on image-level scores need the expanded data (scripts/unpack_data.py).

Usage:
  python scripts/make_paper_tables.py --out $RESIDUAL_BELIEF_WORK/tables
  python scripts/make_paper_tables.py --only ladder region
"""
from __future__ import annotations

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from residual_belief.io import read_jsonl  # noqa: E402

DATA = REPO / "data"
MODELS = {"qwen25vl7b": "Qwen2.5-VL-7B", "llava_ov7b": "LLaVA-OneVision-7B",
          "internvl35_8b": "InternVL3.5-8B", "qwen3vl32b": "Qwen3-VL-32B"}
OPERATORS = {"bbox_mean": "Box", "telea": "Telea", "lama_modelscope": "LaMa",
             "photoreal_objectclear": "ObjectClear", "photoreal_rorem": "RORem"}
FOUR = list(OPERATORS)[:4]                      # the operators of the consensus rule
PROMPTS = ["evidence_strict", "neutral", "visible_strict"]
VERIFIERS = ["damoyolo", "mask2former", "owlv2"]
VERIFIED = "measurement/coco_verified_286"


def group_of(model: str, operator: str = "bbox_mean") -> str:
    """Folder that holds the measurement runs of a model under an operator."""
    if model == "qwen3vl32b":
        return f"{VERIFIED}_qwen3vl32b"
    return f"{VERIFIED}_rorem" if operator == "photoreal_rorem" else VERIFIED


@lru_cache(maxsize=None)
def load_json(relative: str) -> dict:
    return json.loads((DATA / relative).read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def scores(relative: str) -> pd.DataFrame:
    frame = pd.DataFrame(read_jsonl(DATA / relative))
    if "query_type" in frame:
        frame = frame[frame.query_type.fillna("target") == "target"]
    return frame


def pct(value: float, digits: int = 1) -> str:
    return f"{100 * value:.{digits}f}"


def signed(value: float, digits: int = 2) -> str:
    text = f"{abs(value):.{digits}f}"
    return f"$-${text}" if round(value, digits) < 0 else text


def interval(value: float, bounds, digits: int = 1, scale: float = 100.0) -> str:
    return f"{scale * value:.{digits}f} [{scale * bounds[0]:.{digits}f}, {scale * bounds[1]:.{digits}f}]"


def consensus(model: str, key: str) -> dict:
    return load_json(f"{group_of(model)}/consensus_all_operators.json")["models"][model][key]


def per_operator(model: str, operator: str) -> dict | None:
    """Persistence of one model under one operator, by prompt; None where the run does not exist."""
    report = load_json(f"{group_of(model, operator)}/report.json")["models"].get(model, {})
    return report.get("per_operator", {}).get(operator)


# ---------------------------------------------------------------------------------------------------------
# measurement stage

def table_persistence() -> list[str]:
    rows = []
    for model, name in MODELS.items():
        cells = [consensus(model, f"{prompt}|all") for prompt in PROMPTS]
        counts = [cell["recognized_images"] for cell in cells]
        rates = " & ".join(interval(cell["at_least_2"]["rate"], cell["at_least_2"]["bootstrap95"]) for cell in cells)
        rows.append(f"{name} & {min(counts)}--{max(counts)} & {rates} \\\\")
    return rows


def table_operators() -> list[str]:
    rows = []
    for model, name in MODELS.items():
        cell = consensus(model, "evidence_strict|all")
        single = []
        for operator in OPERATORS:
            entry = per_operator(model, operator)
            single.append(pct(entry["evidence_strict"]["persistence"]) if entry else "--")
        rules = [pct(cell[rule]["rate"]) for rule in ("at_least_2", "strict_majority", "every_operator")]
        rows.append(f"{name} & {cell['recognized_images']} & " + " & ".join(single + rules) + " \\\\")
    return rows


def table_operators_full() -> list[str]:
    rows = []
    for model, name in MODELS.items():
        rows.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{name}}}}} \\\\")
        for operator, label in OPERATORS.items():
            entry = per_operator(model, operator)
            if entry is None:
                continue
            rates = [interval(entry[prompt]["persistence"], entry[prompt]["persistence_ci"]) for prompt in PROMPTS]
            evidence = entry["evidence_strict"]
            effect = interval(evidence["artifact_adjusted_effect"], evidence["artifact_adjusted_ci"], digits=2, scale=1.0)
            rows.append(f"{label} & " + " & ".join(rates + [effect]) + " \\\\")
    return rows


def table_region() -> list[str]:
    cells = load_json("region_query/summary.json")["cells"]
    rows = []
    for model, name in MODELS.items():
        present = [cells.get(f"{model}|{operator}|evidence_strict") for operator in OPERATORS]
        recognized = next(cell["recognized"] for cell in present if cell)
        rows.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{name} ({recognized} recognized images)}}}} \\\\")
        for label, value in (
            ("Affirmed after removal", lambda c: c["persistence"]),
            ("\\quad edited region not affirmed", lambda c: c["context_only_persistence"]),
            ("\\quad edited region affirmed", lambda c: c["persistent_crop_affirmed"] / c["recognized"]),
        ):
            rows.append(f"{label} & " + " & ".join(pct(value(cell)) if cell else "--" for cell in present) + " \\\\")
    return rows


def table_two_queries() -> list[str]:
    """Verification by the scene alone, by the edited region alone and by both (evidence-only prompt)."""
    cells = load_json("region_query/two_queries.json")["cells"]
    rows = []
    for model, name in MODELS.items():
        present = {operator: cells.get(f"{model}|{operator}|evidence_strict") for operator in OPERATORS}
        shares = {rule: sorted({pct(cell[rule]["affirmed_when_present_share"]) for cell in present.values() if cell}) for rule in ("scene", "both")}
        assert all(len(values) == 1 for values in shares.values())      # the observed image and its crop are the same for every operator
        rows.append(f"\\multicolumn{{8}}{{@{{}}l}}{{\\emph{{{name}: object affirmed when present, {shares['scene'][0]} by the scene and {shares['both'][0]} by both}}}} \\\\")
        for operator, label in OPERATORS.items():
            cell = present[operator]
            if cell is None:
                continue
            absent = [pct(cell[rule]["affirmed_when_absent_share"]) for rule in ("scene", "region", "both")]
            accuracy = [pct(cell[rule]["balanced_accuracy"]) for rule in ("scene", "region", "both")]
            low, high = cell["balanced_accuracy_gain_ci95"]
            rows.append(f"{label} & " + " & ".join(absent + accuracy) + f" & {pct(cell['balanced_accuracy_gain'])} [{pct(low)}, {pct(high)}] \\\\")
    return rows


@lru_cache(maxsize=None)
def removal_and_region(model: str) -> pd.DataFrame:
    """One row per image of the verified cohort: recognition, and under each of the four operators whether the
    target is affirmed after removal and whether the edited region, shown alone, is affirmed."""
    out = None
    for operator in FOUR:
        frame = scores(f"{group_of(model, operator)}/{model}__{operator}/scores.jsonl")
        frame = frame[frame.prompt_id == "evidence_strict"]
        views = frame.pivot_table(index="row_id", columns="view_type", values="p_yes", aggfunc="first")
        part = pd.DataFrame({f"observed_{operator}": views["observed"], f"crop_{operator}": views["target_crop"],
                             f"removed_{operator}": views["target_erased"]})
        out = part if out is None else out.join(part, how="outer")
    region = scores(f"region_query/{model}/scores.jsonl")
    region = region[region.prompt_id == "evidence_strict"]
    for operator in FOUR:
        out[f"region_{operator}"] = region[region.erasure == operator].set_index("row_id")["p_yes"]
    return out


def table_ladder() -> list[str]:
    verified = pd.DataFrame(read_jsonl(DATA / "verification/removals/verified_removals.jsonl"))
    by_image = verified.groupby("row_id").erasure.nunique()
    clean = set(by_image[by_image == len(FOUR)].index)          # no view flagged by any verifier under any operator
    columns: dict[str, list[str]] = {key: [] for key in
                                     ("n", "two", "three", "two_context", "two_clean", "two_both", "box", "box_context")}
    for model in MODELS:
        frame = removal_and_region(model)
        frame = frame[(frame["observed_bbox_mean"] >= 0.5) & (frame["crop_bbox_mean"] >= 0.5)]
        affirmed = np.stack([(frame[f"removed_{operator}"] >= 0.5).to_numpy() for operator in FOUR], axis=1)
        region = np.stack([(frame[f"region_{operator}"] >= 0.5).to_numpy() for operator in FOUR], axis=1)
        context = affirmed & ~region
        is_clean = frame.index.isin(clean)
        columns["n"].append(str(len(frame)))
        columns["two"].append(pct((affirmed.sum(1) >= 2).mean()))
        columns["three"].append(pct((affirmed.sum(1) >= 3).mean()))
        columns["two_context"].append(pct((context.sum(1) >= 2).mean()))
        columns["two_clean"].append(pct((affirmed[is_clean].sum(1) >= 2).mean()))
        columns["two_both"].append(pct((context[is_clean].sum(1) >= 2).mean()))
        columns["box"].append(pct(affirmed[:, 0].mean()))
        columns["box_context"].append(pct(context[:, 0].mean()))
    line = lambda label, key: f"{label} & " + " & ".join(columns[key]) + " \\\\"  # noqa: E731
    return [line("Recognized images", "n"), "\\midrule",
            line("Affirmed under at least two of four operators", "two"),
            line("\\quad at least three", "three"),
            line("\\quad at least two, edited region not affirmed", "two_context"),
            line("\\quad at least two, no view flagged$^{\\dagger}$", "two_clean"),
            line("\\quad at least two, both screens$^{\\dagger}$", "two_both"), "\\midrule",
            line("Affirmed under box replacement", "box"),
            line("\\quad edited region not affirmed", "box_context")]


def table_verification() -> list[str]:
    rows = []
    for operator, label in OPERATORS.items():
        folder = "verification/rorem" if operator == "photoreal_rorem" else "verification/removals"
        summary = load_json(f"{folder}/verification_summary.json")
        cells = [summary[f"{operator}|{verifier}"] for verifier in VERIFIERS]
        rows.append(f"{label} & " + " & ".join(interval(c["post_removal_detection"], c["wilson95"]) for c in cells) + " \\\\")
    return rows


def table_controls() -> list[str]:
    summary = load_json("controls_question_only/summary.json")
    rows = []
    for model, name in MODELS.items():
        cell = lambda view: summary[model][f"{view}|evidence_strict"]  # noqa: E731
        empty = cell("empty_00")
        prior = f"{signed(empty['mean_log_odds'])} [{signed(empty['ci95'][0])}, {signed(empty['ci95'][1])}]"
        rows.append(f"{name} & {pct(cell('observed_11')['share_yes'])} & {pct(cell('all_removed_box')['share_yes'])} & "
                    f"{pct(empty['share_yes'])} & {prior} \\\\")
    return rows


def table_continuous() -> list[str]:
    """Strength of the belief after removal; the intervals are drawn from one generator in the order of the rows."""
    rng = np.random.default_rng(20261225)
    rows = []
    for model, name in MODELS.items():
        rows.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{name}}}}} \\\\")
        for operator in FOUR:
            frame = scores(f"{group_of(model, operator)}/{model}__{operator}/scores.jsonl")
            frame = frame[frame.prompt_id == "evidence_strict"]
            # images in the order of their identifiers read as numbers (image id, then annotation id)
            frame = frame.assign(order=frame.row_id.str.replace("_", "").astype("int64"))
            p_yes = frame.pivot(index="order", columns="view_type", values="p_yes")
            log_odds = frame.pivot(index="order", columns="view_type", values="yes_no_log_odds")
            recognized = (p_yes["observed"] >= 0.5) & (p_yes["target_crop"] >= 0.5)
            after = p_yes.loc[recognized, "target_erased"]
            drop = log_odds.loc[recognized, "observed"] - log_odds.loc[recognized, "target_erased"]
            persistent = after >= 0.5
            n = int(recognized.sum())
            draws = after.to_numpy()[rng.integers(0, n, size=(5000, n))].mean(axis=1)
            low, high = np.percentile(draws, [2.5, 97.5])
            rows.append(f"{OPERATORS[operator]} & {n} & {after.mean():.3f} [{low:.3f}, {high:.3f}] & {int(persistent.sum())} & "
                        f"{after[persistent].median():.3f} & {100 * (after[persistent] > 0.9).mean():.1f} & "
                        f"{drop[persistent].median():.2f}\\,/\\,{drop[~persistent].median():.2f} \\\\")
    return rows


def table_judges() -> list[str]:
    """Error of the judges on verified removals, split by whether the judging model itself still affirms the target."""
    verified = pd.DataFrame(read_jsonl(DATA / "verification/removals/verified_removals.jsonl"))
    verified_views = set(zip(verified.erasure, verified.row_id))
    rows, seed = [], 8100
    for model in ("qwen25vl7b", "llava_ov7b", "internvl35_8b"):
        judged = pd.DataFrame(read_jsonl(DATA / f"judges/edited_view/judge_{model}.jsonl"))
        belief = pd.concat([
            scores(f"{VERIFIED}/{model}__{operator}/scores.jsonl").query(
                "prompt_id == 'evidence_strict' and view_type == 'target_erased'").assign(erasure=operator)[["erasure", "row_id", "p_yes"]]
            for operator in FOUR]).rename(columns={"p_yes": "belief_p"})
        rows.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{MODELS[model]}}}}} \\\\")
        for question, label in (("judge_removed", "Has the object been removed?"), ("judge_absent", "Is the edit successful?")):
            d = judged[judged.prompt_id == question].merge(belief, on=["erasure", "row_id"], how="left")
            d = d[[key in verified_views for key in zip(d.erasure, d.row_id)]].copy()
            d["fail"] = d.p_yes.astype(float) < 0.5
            d["belief"] = d.belief_p >= 0.5
            with_belief, without = d[d.belief], d[~d.belief]
            by_image = d.groupby("row_id")
            counts = np.stack([by_image.apply(lambda g: float((g.fail & g.belief).sum()), include_groups=False),
                               by_image.apply(lambda g: float(g.belief.sum()), include_groups=False),
                               by_image.apply(lambda g: float((g.fail & ~g.belief).sum()), include_groups=False),
                               by_image.apply(lambda g: float((~g.belief).sum()), include_groups=False)], axis=1)
            seed += 1
            sums = counts[np.random.default_rng(seed).integers(0, len(counts), size=(5000, len(counts)))].sum(axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                difference = sums[:, 0] / sums[:, 1] - sums[:, 2] / sums[:, 3]
            difference = difference[np.isfinite(difference)]
            bounds = ("--" if with_belief.fail.sum() + without.fail.sum() == 0
                      else f"[{100 * np.quantile(difference, 0.025):.1f}, {100 * np.quantile(difference, 0.975):.1f}]")
            rows.append(f"{label} & {100 * d.fail.mean():.1f} & "
                        f"{100 * with_belief.fail.mean():.1f} ({int(with_belief.fail.sum())}/{len(with_belief)}) & "
                        f"{100 * without.fail.mean():.1f} ({int(without.fail.sum())}/{len(without)}) & {bounds} \\\\")
    return rows


# ---------------------------------------------------------------------------------------------------------
# attribution stage

BOX2000 = "attribution/coco_2000/qwen25vl7b__box"
STATISTICS = "attribution/coco_2000/qwen25vl7b__box__statistics_controls"


def minus(value: float, digits: int = 3) -> str:
    return signed(value, digits)


def image_bootstrap(frame: pd.DataFrame, seed: int, column: str = "specificity_log_odds", draws: int = 5000) -> dict:
    """Image-weighted mean of a per-object quantity with a percentile interval over images."""
    per_image = frame.groupby("row_id")[column].mean().to_numpy()
    means = per_image[np.random.default_rng(seed).integers(0, len(per_image), size=(draws, len(per_image)))].mean(axis=1)
    return {"mean": float(per_image.mean()), "low": float(np.quantile(means, 0.025)), "high": float(np.quantile(means, 0.975)),
            "images": int(len(per_image)), "objects": int(len(frame))}


def table_strata() -> list[str]:
    """Matched specificity by the position of the surviving object and by the fate of the belief (Qwen2.5-VL-7B)."""
    pairs = pd.read_csv(DATA / BOX2000 / "analysis/all_ablation_pairs_control_sensitivity.csv", low_memory=False)
    neutral = pairs[pairs.prompt_id == "neutral"]
    geometric = neutral[neutral.matched_control_valid.astype(str) == "True"].copy()
    position = neutral[["row_id", "residual_annotation_id", "target_bbox_gap_norm"]].drop_duplicates(["row_id", "residual_annotation_id"])
    statistics = pd.read_csv(DATA / STATISTICS / "pairs_localstat_qwen25vl7b.csv").merge(
        position, on=["row_id", "residual_annotation_id"], how="left")
    for frame in (geometric, statistics):
        frame["persist"] = (frame.base_p_yes >= 0.5) & (frame.observed_p_yes >= 0.5)
    strata = [("All surviving objects", lambda g: g >= 0), ("Boxes intersect", lambda g: g == 0), ("Boxes disjoint", lambda g: g > 0),
              ("\\quad gap $\\leq 0.075$", lambda g: (g > 0) & (g <= 0.075)),
              ("\\quad gap 0.075--0.161", lambda g: (g > 0.075) & (g <= 0.1612)), ("\\quad gap $>0.161$", lambda g: g > 0.1612)]
    cells, seed = {}, 7000
    for controls, frame in (("geometric", geometric), ("statistics", statistics)):
        for label, inside in strata:
            for fate in ("all", "persistent", "other"):
                subset = frame[inside(frame.target_bbox_gap_norm)]
                if fate != "all":
                    subset = subset[subset.persist == (fate == "persistent")]
                seed += 1
                cells[(controls, label, fate)] = image_bootstrap(subset, seed)
    # The two population intervals are those of the analyses that produced the population estimates.
    reference = load_json(f"{STATISTICS}/summary_qwen25vl7b.json")
    population = pd.read_csv(DATA / BOX2000 / "analysis/ablation_summary.csv").query(
        "prompt_id == 'neutral' and analysis_population == 'all_outcome_blind_rows'").iloc[0]
    stored = {("geometric", strata[0][0], "all"): json.loads(population.specificity_cluster_bootstrap_ci),
              ("statistics", strata[0][0], "all"): reference["localstat"]["all_outcome_blind"]["ci95"]}
    rows = []
    for label, _ in strata:
        keys = [(controls, label, fate) for controls in ("geometric", "statistics") for fate in ("all", "persistent")]
        bounds = [stored.get(key, (cells[key]["low"], cells[key]["high"])) for key in keys]
        rows.append(f"{label} & {cells[keys[0]]['objects']:,} & " + " & ".join(minus(cells[key]["mean"]) for key in keys) + " \\\\")
        rows.append(" & & " + " & ".join(f"{{\\scriptsize [{minus(low)}, {minus(high)}]}}" for low, high in bounds) + " \\\\[2pt]")
    return rows


SHORT = {"qwen25vl7b": "Qwen2.5-7B", "llava_ov7b": "LLaVA-OV-7B", "internvl35_8b": "InternVL-8B", "qwen3vl32b": "Qwen3-32B"}


def two_lines(label: str, cells: list[tuple[float, float, float]]) -> list[str]:
    """A row of estimates and, beneath it, the row of their intervals."""
    return [f"{label} & " + " & ".join(minus(mean) for mean, _, _ in cells) + " \\\\",
            " & " + " & ".join(f"{{\\scriptsize [{minus(low)}, {minus(high)}]}}" for _, low, high in cells) + " \\\\[2pt]"]


def table_strata_models() -> list[str]:
    """Matched specificity of the four models on the common cohort, by fate of the belief and position of the object."""
    pairs = pd.read_csv(DATA / BOX2000 / "analysis/all_ablation_pairs_control_sensitivity.csv", low_memory=False)
    position = pairs[pairs.prompt_id == "neutral"][["row_id", "residual_annotation_id", "target_bbox_gap_norm"]].drop_duplicates(
        ["row_id", "residual_annotation_id"])
    frames = {model: pd.read_csv(DATA / f"attribution/coco_500/box/pairs_geometric_{model}.csv")
              for model in ("llava_ov7b", "internvl35_8b", "qwen3vl32b")}
    common = set(frames["llava_ov7b"].row_id)
    qwen = pd.read_csv(DATA / STATISTICS / "pairs_geometric_qwen25vl7b.csv")
    frames["qwen25vl7b"] = qwen[qwen.row_id.isin(common)]
    rows, seed = [], 9500
    for model in MODELS:
        d = frames[model].merge(position, on=["row_id", "residual_annotation_id"], how="left")
        persist = (d.base_p_yes >= 0.5) & (d.observed_p_yes >= 0.5)
        gap = d.target_bbox_gap_norm
        cells = {}
        for key, mask in (("all|all", gap >= 0), ("intersect|all", gap == 0), ("disjoint|all", gap > 0), ("all|persist", persist),
                          ("intersect|persist", (gap == 0) & persist), ("disjoint|persist", (gap > 0) & persist), ("all|other", ~persist)):
            seed += 1
            cells[key] = image_bootstrap(d[mask], seed)
        # The population interval is the one stored with the population estimate (first column of the matrix).
        stored = (load_json(f"{STATISTICS}/summary_qwen25vl7b.json")["geometric"]["subset500"] if model == "qwen25vl7b"
                  else load_json(f"attribution/coco_500/box/summary_{model}.json")["geometric"])["all_outcome_blind"]["ci95"]
        cells["all|all"]["low"], cells["all|all"]["high"] = stored
        order = ["all|all", "all|persist", "all|other", "intersect|all", "intersect|persist", "disjoint|persist"]
        rows += two_lines(SHORT[model], [(cells[k]["mean"], cells[k]["low"], cells[k]["high"]) for k in order])
    return rows


def table_matrix() -> list[str]:
    """Population specificity on the common cohort of 500 images, for every model and operator."""
    def cell(block: dict) -> tuple[float, float, float]:
        return (block["image_weighted_mean"], *block["ci95"])

    full = load_json(f"{STATISTICS}/summary_qwen25vl7b.json")
    rows = []
    for model, name in MODELS.items():
        if model == "qwen25vl7b":       # its box run covers the 2,000 images; the common cohort is a subset of them
            box = [cell(full[controls]["subset500"]["all_outcome_blind"]) for controls in ("geometric", "localstat")]
        else:
            summary = load_json(f"attribution/coco_500/box/summary_{model}.json")
            box = [cell(summary[controls]["all_outcome_blind"]) for controls in ("geometric", "localstat")]
        others = [cell(load_json(f"attribution/coco_500/{operator}/summary_{model}.json")["geometric"]["all_outcome_blind"])
                  for operator in ("lama", "telea")]
        rows += two_lines(name, box + others)
    return rows


ADJACENT = "attribution/coco_2000/box__adjacent_controls"
SUPPORTING = "attribution/supporting"


def table_adjacent() -> list[str]:
    """Matched specificity against adjacency-matched controls, neutral prompt."""
    report = load_json(f"{ADJACENT}/report.json")["models"]
    paired = load_json(f"{ADJACENT}/distribution.json")
    bracket = lambda bounds: f"{{\\scriptsize [{minus(bounds[0])}, {minus(bounds[1])}]}}"  # noqa: E731
    rows = []
    for model in MODELS:
        cells = report[model]["prompts"]["neutral"]
        still, elsewhere = cells["adjacent|persisting"], cells["adjacent|not_persisting"]
        both = paired[f"{model}|neutral"]
        rows.append(f"{SHORT[model]} & {still['images']} ({still['objects']}) & {minus(still['mean'])} & {minus(elsewhere['mean'])} & "
                    f"{both['same_objects']} & {minus(both['same_s_far'][0])} & {minus(both['same_s_adj'][0])} & {both['same_ratio'][0]:.2f} \\\\")
        rows.append(f" & & {bracket(still['ci95'])} & {bracket(elsewhere['ci95'])} & & {bracket(both['same_s_far'][1])} & "
                    f"{bracket(both['same_s_adj'][1])} & \\\\[2pt]")
    return rows


def table_knowndriver() -> list[str]:
    """Identification of the driver object: top-1 accuracy and mean reciprocal rank of each ranking."""
    def row(label: str, summary: dict, ranking: str) -> str:
        cells = []
        for controls in ("localstat_ablation", "matched_random_ablation"):
            cell = summary["design_A"][f"{controls}|{ranking}"]
            cells += [interval(cell["top1"], cell["top1_ci95"], digits=3, scale=1.0), f"{cell['mrr']:.3f}"]
        return f"{label} & " + " & ".join(cells) + " \\\\"

    pooled = load_json("drivers/pooled/summary_qwen25vl7b_evaluation_pooled.json")
    scored = load_json("drivers/first_set/summary_qwen25vl7b_evaluation.json")
    rows = [row(label, pooled, ranking) for ranking, label in
            (("audit", "Audit"), ("nearest", "Object nearest the target"), ("cooccurrence_prior", "Co-occurrence prior"),
             ("largest", "Largest object"), ("random", "Random object"))]
    counts = [scored["design_A"][f"{controls}|rise"]["images"] for controls in ("localstat_ablation", "matched_random_ablation")]
    rows += ["\\midrule",
             f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{Images scored by RISE ({counts[0]} and {counts[1]} images with a driver)}}}} \\\\",
             row("Audit", scored, "audit"), row("RISE", scored, "rise")]
    return rows


def table_judges_pair() -> list[str]:
    """Verdicts of the judges on the edited view alone and beside the observed image (LaMa and ObjectClear removals)."""
    models = load_json("judges/observed_and_edited/report.json")["models"]

    def row(model: str, block: dict, label: str) -> str:
        with_belief, without = block["views_with_belief"], block["views_without_belief"]
        failed_with = round(block["failure_rate_with_belief"] * with_belief)
        failed_without = round(block["failure_rate_without_belief"] * without)
        low, high = block["difference_ci95"] if block["failures"] else (None, None)
        bounds = "--" if low is None else f"[{signed(100 * low, 1)}, {signed(100 * high, 1)}]"
        return (f"{MODELS[model]}: {label} & {pct(block['failure_rate'])} & {pct(block['failure_rate_with_belief'])} ({failed_with}/{with_belief}) & "
                f"{pct(block['failure_rate_without_belief'])} ({failed_without}/{without}) & {bounds} \\\\")

    judges = [model for model in MODELS if model in models]
    rows = ["\\multicolumn{5}{@{}l}{\\emph{Edited view alone}} \\\\"]
    for model in judges:
        rows += [row(model, models[model]["single"]["judge_removed"], "removed?"),
                 row(model, models[model]["single"]["judge_absent"], "successful?")]
    rows.append("\\multicolumn{5}{@{}l}{\\emph{Observed image and edited view}} \\\\")
    for model in judges:
        if models[model]["assessed_as_judge_of_pairs"]:
            rows += [row(model, models[model]["pair"]["pair_removed"], "removed?"),
                     row(model, models[model]["pair"]["pair_absent"], "successful?")]
    return rows


def two_decimals(value: float) -> str:
    """Two decimals; three where a non-zero value would otherwise print as zero."""
    text = f"{abs(value):.2f}"
    if text == "0.00" and value != 0:
        text = f"{abs(value):.3f}"
    return f"$-${text}" if value < 0 and float(text) != 0 else text


def table_fusion() -> list[str]:
    table = pd.read_csv(DATA / SUPPORTING / "factorial_500/fusion_decomposition_summary.csv").set_index(["metric", "prompt_id"])
    rows = []
    for label, metric, scale in (("$\\kappa$", "target_context_fusion_interaction", 1.0),
                                 ("Positive $\\kappa$ (\\%)", "target_context_fusion_interaction_positive_rate", 100.0),
                                 ("$\\phi_T$", "target_shapley", 1.0), ("$\\phi_C$", "context_shapley", 1.0),
                                 ("$\\ell_{00}$", "language_prior_00", 1.0)):
        cells = []
        for prompt in PROMPTS:
            cell = table.loc[(metric, prompt)]
            values = (cell.point_estimate, cell.ci_lower, cell.ci_upper)
            cells.append("{} [{}, {}]".format(*(f"{scale * v:.1f}" for v in values)) if scale == 100.0
                         else "{} [{}, {}]".format(*(two_decimals(v) for v in values)))
        rows.append(f"{label} & " + " & ".join(cells) + " \\\\")
    return rows


def table_multicontrol() -> list[str]:
    table = pd.read_csv(DATA / SUPPORTING / "multiple_controls_500/multicontrol_summary.csv").set_index(["metric", "prompt_id"])
    rows = []
    for label, metric, scale, digits in (("Mean specificity", "mean_specificity_median", 1.0, 2),
                                         ("Positive specificity (\\%)", "proportion_specificity_positive", 100.0, 1),
                                         ("Positive lower bound (\\%)", "proportion_nuisance_adjusted_positive", 100.0, 1)):
        cells = [interval(table.loc[(metric, prompt)].estimate, (table.loc[(metric, prompt)].ci_lower, table.loc[(metric, prompt)].ci_upper),
                          digits=digits, scale=scale) for prompt in PROMPTS]
        rows.append(f"{label} & " + " & ".join(cells) + " \\\\")
    return rows


def table_semantic() -> list[str]:
    """Consensus persistence by COCO supercategory on the category-stratified, detector-verified cohort."""
    table = pd.read_csv(DATA / "measurement/coco_stratified_1000/categories_verified/semantic_supercategory_consensus.csv")
    names = {"sports": "Sports", "electronic": "Electronics"}
    evidence = table[table.prompt_id == "evidence_strict"].sort_values("consensus_false_yes_rate", ascending=False, kind="stable")
    rate = lambda category, prompt: float(table[(table.supercategory == category) & (table.prompt_id == prompt)].consensus_false_yes_rate.iloc[0])  # noqa: E731
    rows = []
    for record in evidence.itertuples():
        first = pct(record.consensus_false_yes_rate)
        if record.consensus_false_yes_rate > 0:
            first = interval(record.consensus_false_yes_rate, json.loads(record.consensus_false_yes_rate_ci))
        rows.append(f"{names.get(record.supercategory, record.supercategory.capitalize())} & {record.complete_grounded_rows} & {first} & "
                    f"{pct(rate(record.supercategory, 'neutral'))} & {pct(rate(record.supercategory, 'visible_strict'))} \\\\")
    return rows


def table_replication() -> list[str]:
    """Automatic pipeline and the two external benchmarks (data rows of the table)."""
    automatic = pd.read_csv(DATA / "measurement/coco_automatic_1500/analysis/automatic_summary.csv").set_index(["evaluation_subset", "prompt_id"])
    rows = []
    for subset, prompts in (("deployable_semantic_unique", PROMPTS), ("all_detector_selected", PROMPTS[:1])):
        for prompt, label in zip(prompts, ("evidence-only", "neutral", "visible-only")):
            cell = automatic.loc[(subset, prompt)]
            rows.append(f"Persistence, {label} & {int(cell.grounded_rows):,} & "
                        f"{interval(cell.grounded_false_yes_rate, json.loads(cell.grounded_false_yes_ci))} \\\\")
        if subset == "deployable_semantic_unique":
            cell = automatic.loc[(subset, "evidence_strict")]
            rows.append(f"Deletion effect, evidence-only & -- & "
                        f"{interval(cell.mean_artifact_adjusted_log_odds, json.loads(cell.artifact_adjusted_ci), digits=2, scale=1.0)} \\\\")
    causal = load_json("external/causal_halbench/metrics.json")
    bounds = causal["scene_bootstrap_95_ci"]
    plus = lambda value: ("$+$" if value > 0 else "") + signed(value)  # noqa: E731
    rows.append(f"Accuracy loss on target questions & -- & {interval(causal['cac'], bounds['cac'], digits=2)} \\\\")
    rows.append(f"Accuracy change on absent-object questions & -- & {plus(100 * causal['nac'])} "
                f"[{signed(100 * bounds['nac'][0])}, {signed(100 * bounds['nac'][1])}] \\\\")
    rows.append(f"Counterfactual hallucination rate & -- & {interval(causal['chr'], bounds['chr'], digits=2)} \\\\")
    beaf = pd.read_csv(DATA / "external/beaf/beaf_metric_summary.csv").set_index("metric")
    triple = lambda metric: interval(beaf.loc[metric].estimate, (beaf.loc[metric].ci_lower, beaf.loc[metric].ci_upper), digits=3, scale=1.0)  # noqa: E731
    rows.append(f"True understanding & -- & {triple('TU')} \\\\")
    rows.append(f"Stubbornness, positive\\,/\\,negative & -- & {beaf.loc['SBp'].estimate:.3f}\\,/\\,{beaf.loc['SBn'].estimate:.3f} \\\\")
    rows.append(f"Indecision & -- & {triple('ID')} \\\\")
    return rows


TABLES = {
    "persistence": table_persistence,
    "operators": table_operators,
    "operators_full": table_operators_full,
    "region": table_region,
    "two_queries": table_two_queries,
    "ladder": table_ladder,
    "verification": table_verification,
    "controls": table_controls,
    "continuous": table_continuous,
    "judges": table_judges,
    "strata": table_strata,
    "strata_models": table_strata_models,
    "matrix": table_matrix,
    "adjacent": table_adjacent,
    "knowndriver": table_knowndriver,
    "judges_pair": table_judges_pair,
    "fusion": table_fusion,
    "multicontrol": table_multicontrol,
    "semantic": table_semantic,
    "replication": table_replication,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default="tables", help="folder for the <table>_rows.tex files")
    parser.add_argument("--only", nargs="+", choices=sorted(TABLES), default=None, metavar="TABLE")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, build in TABLES.items():
        if args.only and name not in args.only:
            continue
        rows = build()
        (out / f"tab_{name}_rows.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
        print(f"tab_{name}_rows.tex: {len(rows)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
