#!/usr/bin/env python
r"""The data figures of the paper, drawn from the released summaries.

Draws the figures of persistence, of the region query, of matched specificity, of held-out transfer and of the
regression on object properties. The two figures that show photographs (the audit of one image and the three
verified removals) are assembled from COCO images, which this repository does not redistribute; their images
and the rule by which they were chosen are given in docs/FIGURES.md.

Usage:
  python scripts/make_paper_figures.py --out $RESIDUAL_BELIEF_WORK/figures
  python scripts/make_paper_figures.py --only persistence transfer
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data"
MODELS = {"qwen25vl7b": "Qwen2.5-VL-7B", "llava_ov7b": "LLaVA-OneVision-7B",
          "internvl35_8b": "InternVL3.5-8B", "qwen3vl32b": "Qwen3-VL-32B"}
PROMPTS = [("evidence_strict", "Evidence-only", "#0072B2", "o"), ("neutral", "Neutral", "#D55E00", "s"),
           ("visible_strict", "Visible-only", "#009E73", "^")]
VERIFIED = "measurement/coco_verified_286"
BOX2000 = "attribution/coco_2000/qwen25vl7b__box"
STATISTICS = "attribution/coco_2000/qwen25vl7b__box__statistics_controls"
BLUE = "#0072B2"


def style() -> None:
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
        "axes.titleweight": "normal", "axes.titlelocation": "left", "legend.frameon": False,
        "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def load_json(relative: str) -> dict:
    return json.loads((DATA / relative).read_text(encoding="utf-8"))


def panel_letter(ax, letter: str, dx: float = -0.18, dy: float = 1.02) -> None:
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", ha="left", va="bottom")


def forest(ax, labels, estimates, lows, highs) -> None:
    """Estimates with intervals, top to bottom; the marker is filled where the interval excludes zero."""
    positions = np.arange(len(labels))[::-1]
    ax.axvline(0, color="#333333", lw=0.8, zorder=1)
    for value, low, high, y in zip(estimates, lows, highs, positions):
        excludes_zero = low > 0 or high < 0
        ax.errorbar(value, y, xerr=[[value - low], [high - value]], fmt="o", color=BLUE, mfc=BLUE if excludes_zero else "white",
                    mec=BLUE, ms=4.8, elinewidth=1.2, capsize=0, zorder=3)
    ax.set_yticks(positions, labels)
    ax.set_ylim(-0.6, len(labels) - 0.4)


FOREST_KEY = [Line2D([0], [0], marker="o", color=BLUE, mfc=BLUE, lw=1.2, ms=4.8, label="95% CI excludes 0"),
              Line2D([0], [0], marker="o", color=BLUE, mfc="white", lw=1.2, ms=4.8, label="95% CI includes 0")]


def figure_persistence(out: Path) -> None:
    """Consensus persistence of the four models on COCO and of Qwen2.5-VL-7B on Visual Genome, by prompt."""
    rows = []
    for model, name in MODELS.items():
        group = f"{VERIFIED}_qwen3vl32b" if model == "qwen3vl32b" else VERIFIED
        cells = load_json(f"{group}/consensus_all_operators.json")["models"][model]
        rows.append((name, "COCO", "2 of 4 operators",
                     {p: (cells[f"{p}|all"]["at_least_2"]["rate"], *cells[f"{p}|all"]["at_least_2"]["bootstrap95"],
                          cells[f"{p}|all"]["recognized_images"]) for p, *_ in PROMPTS}))
    genome = pd.read_csv(DATA / "measurement/visual_genome_1000/analysis_verified/cross_engine_consensus.csv").set_index("prompt_id")
    rows.append(("Qwen2.5-VL-7B", "Visual Genome", "both operators",
                 {p: (float(genome.loc[p].consensus_false_yes_rate), *json.loads(genome.loc[p].consensus_false_yes_rate_ci),
                      int(genome.loc[p].complete_grounded_rows)) for p, *_ in PROMPTS}))
    offsets = {"evidence_strict": 0.24, "neutral": 0.0, "visible_strict": -0.24}
    fig, ax = plt.subplots(figsize=(4.45, 3.45))
    positions = np.arange(len(rows))[::-1].astype(float)
    labels = []
    for (name, cohort, rule, cells), y in zip(rows, positions):
        counts = [cells[p][3] for p, *_ in PROMPTS]
        labels.append(f"{name}, {cohort}\n{rule}, n = {min(counts)}–{max(counts)}")
        for prompt, _, colour, marker in PROMPTS:
            value, low, high = (100 * cells[prompt][i] for i in range(3))
            ax.errorbar(value, y + offsets[prompt], xerr=[[value - low], [high - value]], fmt=marker, color=colour,
                        mfc="white" if prompt == "visible_strict" else colour, mec=colour, ms=4.6, elinewidth=1.1, capsize=0, zorder=3)
    for y in positions[:-1] - 0.5:
        ax.axhline(y, color="#DDDDDD", lw=0.6, zorder=0)
    ax.set_yticks(positions, labels)
    ax.set_xlim(0, 50)
    ax.set_ylim(-0.55, len(rows) - 0.45)
    ax.set_xlabel("Persistence among recognized targets (%)")
    handles = [Line2D([0], [0], marker=marker, color=colour, mfc="white" if prompt == "visible_strict" else colour, mec=colour,
                      lw=1.1, ms=4.6, label=label) for prompt, label, colour, marker in PROMPTS]
    ax.legend(handles=handles, ncol=3, loc="lower left", bbox_to_anchor=(0.0, 1.01), borderaxespad=0, handletextpad=0.4, columnspacing=1.2)
    fig.savefig(out / "strict_persistence.pdf")
    plt.close(fig)


def figure_region(out: Path) -> None:
    """Share of recognized targets still affirmed, split by the answer to the edited region shown alone."""
    cells = load_json("region_query/summary.json")["cells"]
    operators = [("bbox_mean", "Box"), ("telea", "Telea"), ("lama_modelscope", "LaMa"),
                 ("photoreal_objectclear", "Object-\nClear"), ("photoreal_rorem", "RORem")]
    context_colour, region_colour = "#0072B2", "#E69F00"
    fig, axes = plt.subplots(2, 2, figsize=(5.95, 4.1), sharex=True, sharey=True, gridspec_kw={"wspace": 0.06, "hspace": 0.28})
    for ax, (model, name) in zip(axes.ravel(), MODELS.items()):
        for i, (operator, _) in enumerate(operators):
            cell = cells.get(f"{model}|{operator}|evidence_strict")
            if cell is None:
                ax.text(i, 1.0, "n.d.", ha="center", va="bottom", fontsize=7, color="#6B6B6B")
                continue
            lower = 100 * cell["persistent_crop_not_affirmed"] / cell["recognized"]
            upper = 100 * cell["persistent_crop_affirmed"] / cell["recognized"]
            low, high = (100 * bound for bound in cell["context_only_persistence_wilson95"])
            ax.bar(i, lower, width=0.68, color=context_colour, edgecolor="black", linewidth=0.5, zorder=2)
            ax.bar(i, upper, bottom=lower, width=0.68, color=region_colour, edgecolor="black", linewidth=0.5, hatch="////", zorder=2)
            ax.errorbar(i, lower, yerr=[[lower - low], [high - lower]], fmt="none", ecolor="black", elinewidth=0.9, capsize=1.8, zorder=4)
        ax.set_xticks(range(len(operators)), [label for _, label in operators])
        ax.set_title(name)
        ax.set_xlim(-0.6, len(operators) - 0.4)
        ax.set_ylim(0, 42)
    fig.supylabel("Recognized targets still affirmed (%)", fontsize=9, x=0.04)
    fig.legend(handles=[Patch(facecolor=context_colour, edgecolor="black", linewidth=0.5, label="Edited region alone not affirmed (context-driven)"),
                        Patch(facecolor=region_colour, edgecolor="black", linewidth=0.5, hatch="////", label="Edited region alone affirmed")],
               ncol=1, loc="lower left", bbox_to_anchor=(0.115, 0.93), handlelength=1.6)
    fig.savefig(out / "fig_region_decomposition.pdf")
    plt.close(fig)


def figure_specificity(out: Path) -> None:
    """Population specificity: (a) Qwen2.5-VL-7B across controls, operators and cohorts; (b) four models, common cohort."""
    def population(run: str) -> dict:
        table = pd.read_csv(DATA / run / "analysis/ablation_summary.csv")
        row = table[(table.analysis_population == "all_outcome_blind_rows") & (table.prompt_id == "neutral")].iloc[0]
        low, high = json.loads(row.specificity_cluster_bootstrap_ci)
        return {"images": int(row.unique_rows_tested), "objects": int(row.ablation_tests),
                "effect": float(row.row_weighted_mean_specificity_log_odds), "low": low, "high": high}

    def from_summary(block: dict) -> dict:
        return {"images": block["images"], "objects": block["pairs"], "effect": block["image_weighted_mean"],
                "low": block["ci95"][0], "high": block["ci95"][1]}

    full = load_json(f"{STATISTICS}/summary_qwen25vl7b.json")
    upper = [("Box replacement", population(BOX2000)),
             ("Box replacement,\nstatistics-matched controls", from_summary(full["localstat"]["all_outcome_blind"])),
             ("LaMa inpainting", population("attribution/coco_2000/qwen25vl7b__lama")),
             ("Telea inpainting", population("attribution/coco_2000/qwen25vl7b__telea_1000")),
             ("Image-disjoint cohort,\nbox replacement", population("attribution/coco_disjoint_424/qwen25vl7b__box")),
             ("Visual Genome,\nbox replacement", population("attribution/visual_genome_500/qwen25vl7b__box"))]
    lower = []
    for model, name in MODELS.items():
        block = (full["geometric"]["subset500"] if model == "qwen25vl7b"
                 else load_json(f"attribution/coco_500/box/summary_{model}.json")["geometric"])["all_outcome_blind"]
        lower.append((name, from_summary(block)))
    fig, axes = plt.subplots(2, 1, figsize=(3.45, 5.6), gridspec_kw={"height_ratios": [6.6, 4], "hspace": 0.36})
    for ax, rows in zip(axes, (upper, lower)):
        forest(ax, [f"{label}\n{cell['images']:,} images, {cell['objects']:,} objects" for label, cell in rows],
               [cell["effect"] for _, cell in rows], [cell["low"] for _, cell in rows], [cell["high"] for _, cell in rows])
        ax.set_xlim(-0.15, 1.08)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    axes[0].set_title("Qwen2.5-VL-7B: controls, operators, cohorts")
    axes[1].set_title("Four models, common cohort, box replacement")
    axes[1].set_xlabel("Matched specificity of surviving objects (log-odds)")
    panel_letter(axes[0], "a", dx=-0.52, dy=1.03)
    panel_letter(axes[1], "b", dx=-0.52, dy=1.05)
    axes[0].legend(handles=FOREST_KEY, ncol=1, loc="lower right", bbox_to_anchor=(1.02, 0.0))
    fig.savefig(out / "fig_specificity_forest.pdf")
    plt.close(fig)


def figure_transfer(out: Path) -> None:
    """Held-out advantage of the identified object over a random object, across operators and across models."""
    operators = pd.read_csv(DATA / "attribution/supporting/cross_operator/cross_erasure_driver_transfer_summary.csv")
    operators = operators[operators.comparison == "heldout_transfer_advantage"]
    names = {"bbox_mean": "Box", "lama": "LaMa", "telea": "Telea"}
    operator_labels = [f"{names[a]} → {names[b]}" for a, b in zip(operators.source_method, operators.heldout_method)]
    models = pd.read_json(DATA / "attribution/supporting/cross_model_500/crossmodel_transfer_summary.jsonl", lines=True)
    models = models[models.prompt_id == "neutral"]
    lows = [bounds[0] for bounds in models.heldout_transfer_advantage_bootstrap_ci]
    highs = [bounds[1] for bounds in models.heldout_transfer_advantage_bootstrap_ci]
    short = lambda identifier: next(name for name in MODELS.values() if name.split("-VL")[0].split("3.5")[0] in identifier)  # noqa: E731
    model_labels = [f"{short(a)} → {short(b)}" for a, b in zip(models.source_model, models.heldout_target_model)]
    fig, axes = plt.subplots(2, 1, figsize=(4.15, 4.6), gridspec_kw={"hspace": 0.62})
    forest(axes[0], operator_labels, operators.point_estimate, operators.ci_lower, operators.ci_upper)
    axes[0].set_title(f"Across removal operators: {int((operators.ci_lower > 0).sum())} of {len(operators)} intervals above zero")
    forest(axes[1], model_labels, models.heldout_transfer_advantage, lows, highs)
    axes[1].set_title(f"Across models: {sum(low > 0 for low in lows)} of {len(models)} intervals above zero")
    for ax in axes:
        ax.set_xlabel("Held-out advantage over a random object (log-odds)")
    axes[0].set_xlim(-0.1, 1.35)
    axes[1].set_xlim(-0.4, 1.7)
    panel_letter(axes[0], "a", dx=-0.06, dy=1.06)
    panel_letter(axes[1], "b", dx=-0.06, dy=1.06)
    axes[1].legend(handles=FOREST_KEY, ncol=1, loc="lower right", bbox_to_anchor=(1.0, 0.0))
    fig.savefig(out / "fig_driver_transfer.pdf")
    plt.close(fig)


def figure_properties(out: Path) -> None:
    """Standardized coefficients of the regression of matched specificity on properties of the surviving object."""
    labels = {"z_log_residual_area_frac": "Area of surviving object (log)", "z_target_bbox_gap_norm": "Gap between bounding boxes",
              "z_log_edit_area_ratio": "Edit-area ratio (log)", "z_coco_val_pmi": "Category co-occurrence (PMI)",
              "z_object_count": "Number of objects", "z_target_center_distance_norm": "Distance to removed target"}
    table = pd.read_csv(DATA / BOX2000 / "mechanisms/mechanism_regression.csv")
    table = table[table.term.isin(labels)].sort_values("coefficient", ascending=False)
    fig, ax = plt.subplots(figsize=(3.35, 2.35))
    forest(ax, [labels[term] for term in table.term], table.coefficient.to_numpy(), table.ci_low.to_numpy(), table.ci_high.to_numpy())
    ax.set_xlim(-1.4, 0.8)
    ax.set_xticks([-1.0, -0.5, 0, 0.5])
    ax.set_xlabel("Standardized coefficient (log-odds per SD)")
    ax.legend(handles=FOREST_KEY, loc="lower right", bbox_to_anchor=(1.02, -0.02), handletextpad=0.3)
    fig.savefig(out / "fig_mechanism_coefficients.pdf")
    plt.close(fig)


FIGURES = {
    "persistence": figure_persistence,
    "region": figure_region,
    "specificity": figure_specificity,
    "transfer": figure_transfer,
    "properties": figure_properties,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default="figures", help="folder for the PDF files")
    parser.add_argument("--only", nargs="+", choices=sorted(FIGURES), default=None, metavar="FIGURE")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    style()
    for name, draw in FIGURES.items():
        if args.only and name not in args.only:
            continue
        draw(out)
        print(f"figure {name}: written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
