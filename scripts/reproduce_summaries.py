#!/usr/bin/env python
r"""Recompute the released summaries from the released scores and compare them value by value.

Every analysis listed in ANALYSES is run on a scratch mirror of data/ in which the released inputs are
links and the summaries are absent; the files that the analysis writes are then compared with the released
ones. Numbers must agree to a relative tolerance of 1e-9 (1e-6 for the one analysis that fits logistic
models iteratively), every other value exactly. Nothing under data/ is written.

Usage:
  python scripts/unpack_data.py
  python scripts/reproduce_summaries.py --coco-annotations $COCO_ROOT/annotations/instances_val2017.json
  python scripts/reproduce_summaries.py --list
  python scripts/reproduce_summaries.py --only persistence consensus
"""
from __future__ import annotations

import argparse
import csv
import fnmatch
import json
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"
MODELS = ("qwen25vl7b", "llava_ov7b", "internvl35_8b")
V286 = "measurement/coco_verified_286"
ROREM = "measurement/coco_verified_286_rorem"
Q32 = "measurement/coco_verified_286_qwen3vl32b"
VERIFIED = "verification/removals/verified_removals.jsonl"
ROWS286 = "cohorts/coco_verified_286.jsonl"
ANN = "datasets/coco2017/annotations/instances_val2017.json"   # linked into the mirror from --coco-annotations


@dataclass
class Analysis:
    """One analysis: the commands that recompute it and the files that they write."""
    name: str
    paper_items: str
    commands: list[list[str]]
    outputs: list[str]                                  # patterns relative to data/
    links: list[tuple[str, str]] = field(default_factory=list)   # (released folder, place in the mirror)
    needs_annotations: bool = False
    tolerance: float = 1e-9                             # relative; larger only where a model is fitted iteratively


def _reference_runs(group: str) -> list[tuple[str, str]]:
    """The box, Telea and LaMa runs of the verified cohort, placed beside the runs of another operator."""
    return [(f"{V286}/{model}__{operator}", f"{group}/{model}__{operator}")
            for model in MODELS for operator in ("bbox_mean", "telea", "lama_modelscope")]


ANALYSES: list[Analysis] = [
    Analysis("persistence", "tab:persistence; tab:operators; tab:operators-full",
             [["analyze_persistence.py", "--measurement-dir", V286, "--rows-file", ROWS286,
               "--compared-operator", "photoreal_objectclear"]],
             [f"{V286}/report.json", f"{V286}/analysis_*/*"]),
    Analysis("persistence_rorem", "tab:operators-full",
             [["analyze_persistence.py", "--measurement-dir", ROREM, "--rows-file", ROWS286,
               "--compared-operator", "photoreal_rorem"]],
             [f"{ROREM}/report.json", f"{ROREM}/analysis_*/*"], links=_reference_runs(ROREM)),
    Analysis("persistence_qwen3vl32b", "tab:persistence",
             [["analyze_persistence.py", "--measurement-dir", Q32, "--rows-file", ROWS286,
               "--compared-operator", "photoreal_objectclear"]],
             [f"{Q32}/report.json", f"{Q32}/analysis_*/*"]),
    Analysis("consensus", "tab:persistence; tab:ladder; tab:verification",
             [["measure_consensus.py", "--measurement-dir", V286, "--verified", VERIFIED]],
             [f"{V286}/consensus_all_operators.json"]),
    Analysis("consensus_rorem", "tab:operators-full",
             [["measure_consensus.py", "--measurement-dir", ROREM]],
             [f"{ROREM}/consensus_all_operators.json"], links=_reference_runs(ROREM)),
    Analysis("consensus_qwen3vl32b", "tab:persistence; tab:ladder",
             [["measure_consensus.py", "--measurement-dir", Q32, "--verified", VERIFIED]],
             [f"{Q32}/consensus_all_operators.json"]),
]

STAT = "attribution/coco_2000/qwen25vl7b__box__statistics_controls"
ADJ = "attribution/coco_2000/box__adjacent_controls"
ALL_MODELS = MODELS + ("qwen3vl32b",)


def _four_model_runs() -> list["Analysis"]:
    """Matched specificity of every model on the 500-image subset, under each operator."""
    out = []
    for operator, controls in (("box", "geometric,localstat"), ("lama", "geometric"), ("telea", "geometric")):
        run = f"attribution/coco_500/{operator}"
        models = [m for m in ALL_MODELS if not (operator == "box" and m == "qwen25vl7b")]
        out.append(Analysis(f"attribution_500_{operator}", "tab:matrix; tab:strata-models; fig:specificity",
                            [["analyze_attribution.py", "--run-dir", run, "--model-tag", model, "--common-cohort", "--controls", controls]
                             for model in models],
                            [f"{run}/summary_*.json", f"{run}/pairs_*.csv"]))
    return out


ANALYSES += [
    Analysis("verifier_selection", "tab:verification",
             [["analyze_verifier_selection.py", "--measurement-dir", V286, "--verification-dir", "verification/removals"]],
             ["verification/removals/verifier_selection.json"]),
    Analysis("region_query", "tab:region; fig:region",
             [["measure_region_query.py", "analyze", "--out-dir", "region_query", "--scores-dir", V286,
               "--scores-dir", ROREM, "--scores-dir", Q32]],
             ["region_query/summary.json"]),
    Analysis("two_queries", "tab:two-queries",
             [["analyze_two_queries.py", "--region-dir", "region_query", "--scores-dir", V286, "--scores-dir", ROREM,
               "--scores-dir", Q32, "--rows-file", ROWS286, "--verified", VERIFIED]],
             ["region_query/two_queries.json"]),
    Analysis("controls_question_only", "tab:controls",
             [["measure_question_only_controls.py", "analyze", "--out-dir", "controls_question_only"]],
             ["controls_question_only/summary.json"]),
    Analysis("judges_edited_view", "tab:judges",
             [["judge_edited_view.py", "analyze", "--measurement-dir", V286, "--verified", VERIFIED,
               "--out-dir", "judges/edited_view"]],
             ["judges/edited_view/summary.json"]),
    Analysis("judges_observed_and_edited", "tab:judges-pair",
             [["judge_with_observed_image.py", "analyze", "--verified", VERIFIED, "--out-dir", "judges/observed_and_edited"]],
             ["judges/observed_and_edited/report.json"]),
    Analysis("calibration", "appendix: calibration",
             [["analyze_calibration.py", "--measurement-dir", V286, "--out-dir", "calibration", "--verified", VERIFIED]],
             ["calibration/summary.json"]),
    Analysis("edit_outline", "appendix: outline of the edit",
             [["analyze_edit_outline.py", "--measurement-dir", V286, "--out-dir", "edit_outline"]],
             ["edit_outline/summary.json"], tolerance=1e-6),
    Analysis("protocol_components", "appendix: protocol components",
             [["analyze_protocol_components.py", "--measurement-dir", V286, "--rows-file", ROWS286,
               "--compared-operator", "photoreal_objectclear", "--ann-file", ANN, "--out-dir", "protocol_components",
               "--verified", VERIFIED, "--attribution-run", f"box={STAT}",
               "--attribution-run", "telea500=attribution/coco_500/telea",
               "--attribution-run", "lama500=attribution/coco_500/lama"]],
             ["protocol_components/summary.json"], needs_annotations=True),
    Analysis("attribution_statistics_controls", "tab:strata; fig:specificity",
             [["analyze_attribution.py", "--run-dir", STAT, "--model-tag", "qwen25vl7b"]],
             [f"{STAT}/summary_qwen25vl7b.json", f"{STAT}/pairs_*.csv"]),
    *_four_model_runs(),
    Analysis("adjacent_controls", "tab:adjacent",
             [["attribute_adjacent_controls.py", "analyze", "--out-dir", ADJ],
              ["analyze_adjacent_controls_by_overlap.py", "--run-dir", ADJ, "--out", f"{ADJ}/distribution.json"],
              ["analyze_adjacent_controls_beyond_target.py", "--run-dir", ADJ,
               "--placements", "placements/controls_adjacent/placements.jsonl", "--out", f"{ADJ}/inside.json"]],
             [f"{ADJ}/report.json", f"{ADJ}/distribution.json", f"{ADJ}/inside.json"]),
    Analysis("drivers", "tab:knowndriver",
             [["attribute_driver_test.py", "analyze", "--out-dir", "drivers/first_set", "--model", "qwen25vl7b",
               "--attribution-run", STAT, "--skip", "0", "--count", "100", "--tag", "development", "--ann-file", ANN, "--saliency-scores", "none"],
              ["attribute_driver_test.py", "analyze", "--out-dir", "drivers/first_set", "--model", "qwen25vl7b",
               "--attribution-run", STAT, "--skip", "100", "--tag", "evaluation", "--ann-file", ANN],
              ["attribute_driver_test.py", "analyze", "--out-dir", "drivers/second_set", "--model", "qwen25vl7b",
               "--attribution-run", STAT, "--row-ids", "cohorts/drivers_rows_second_set.txt", "--tag", "evaluation", "--ann-file", ANN],
              ["attribute_driver_test.py", "analyze", "--out-dir", "drivers/pooled", "--model", "qwen25vl7b",
               "--attribution-run", STAT, "--row-ids", "cohorts/drivers_rows_pooled.txt", "--tag", "evaluation_pooled", "--ann-file", ANN]],
             ["drivers/*/summary_*.json"], needs_annotations=True),
]

# Runs of the attribution stage with geometric controls, and the analyses built on them.
BOX2000 = "attribution/coco_2000/qwen25vl7b__box"
LAMA2000 = "attribution/coco_2000/qwen25vl7b__lama"
TELEA1000 = "attribution/coco_2000/qwen25vl7b__telea_1000"
INTERNVL500 = "attribution/supporting/internvl35_8b__box_500"
QWEN3_500 = "attribution/supporting/qwen3vl32b__box_500"
GEOMETRIC_RUNS = {
    "coco_2000_box": (BOX2000, "fig:specificity; tab:strata; fig:mechanism"),
    "coco_2000_lama": (LAMA2000, "fig:specificity"),
    "coco_2000_telea": (TELEA1000, "fig:specificity"),
    "coco_disjoint_424": ("attribution/coco_disjoint_424/qwen25vl7b__box", "fig:specificity"),
    "visual_genome_500": ("attribution/visual_genome_500/qwen25vl7b__box", "fig:specificity"),
    "internvl35_8b_500": (INTERNVL500, "fig:transfer"),
    "qwen3vl32b_500": (QWEN3_500, "fig:transfer"),
}
SEEDED = ["--bootstrap", "5000", "--permutations", "20000", "--seed", "20260810"]
SUPPORTING = "attribution/supporting"
AUTOMATIC = "measurement/coco_automatic_1500"
STRATIFIED = "measurement/coco_stratified_1000"
STRATIFIED_ROWS = "cohorts/selection/uniqueness_stratified_1000/damo_yolo/strict_detector_rows.jsonl"
VG1000 = "measurement/visual_genome_1000"
VG_ROWS = "cohorts/visual_genome_1000/detector_verified/strict_detector_rows.jsonl"


def _two_operator_scores(group: str) -> list[str]:
    return ["--scores", f"{group}/qwen25vl7b__bbox_mean/scores.jsonl", "--scores", f"{group}/qwen25vl7b__telea/scores.jsonl"]


ANALYSES += [
    *[Analysis(f"specificity_{name}", items,
               [["analyze_object_removal.py", "--scores", f"{run}/scores.jsonl", "--out-dir", f"{run}/analysis", *SEEDED]],
               [f"{run}/analysis/*"])
      for name, (run, items) in GEOMETRIC_RUNS.items()],
    *[Analysis(f"object_properties_{name}", "fig:mechanism",
               [["analyze_object_properties.py", "--ablation-pairs", f"{run}/analysis/all_ablation_pairs.csv", "--ann-file", ANN,
                 "--pair-interactions", f"{run}/analysis/pair_interactions.jsonl", "--out-dir", f"{run}/mechanisms", *SEEDED]],
               [f"{run}/mechanisms/*"], needs_annotations=True)
      for name, run in (("coco_2000_box", BOX2000), ("coco_2000_lama", LAMA2000), ("coco_2000_telea", TELEA1000),
                        ("internvl35_8b_500", INTERNVL500), ("qwen3vl32b_500", QWEN3_500))],
    Analysis("transfer_across_operators", "fig:transfer",
             [["analyze_transfer_across_operators.py", "--scores", f"{BOX2000}/scores.jsonl", "--scores", f"{LAMA2000}/scores.jsonl",
               "--scores", f"{TELEA1000}/scores.jsonl", "--out-dir", f"{SUPPORTING}/cross_operator",
               "--bootstrap", "5000", "--seed", "20260810"]],
             [f"{SUPPORTING}/cross_operator/*"]),
    Analysis("transfer_across_models", "fig:transfer",
             [["analyze_transfer_across_models.py", "--scores", f"{BOX2000}/scores.jsonl", "--scores", f"{QWEN3_500}/scores.jsonl",
               "--scores", f"{INTERNVL500}/scores.jsonl", "--out-dir", f"{SUPPORTING}/cross_model_500", *SEEDED,
               "--random-candidates", f"{SUPPORTING}/cross_model_500/random_candidates.csv"]],
             [f"{SUPPORTING}/cross_model_500/crossmodel_*"]),
    Analysis("removal_detector_check", "appendix: completeness of removal",
             [["analyze_removal_detector_check.py", "--pairs", f"{SUPPORTING}/detector_box_500/detector_audit_pairs.csv",
               "--pairs", f"{SUPPORTING}/detector_lama_500/detector_audit_pairs.csv",
               "--pairs", f"{SUPPORTING}/detector_telea_500/detector_audit_pairs.csv", "--out-dir", f"{SUPPORTING}/detector_combined"]],
             [f"{SUPPORTING}/detector_combined/*"]),
    Analysis("selection_rules", "appendix: held-out selection and simple rules",
             [["analyze_selection_rules.py", "--source-scores", f"{BOX2000}/scores.jsonl", "--heldout-score", f"{QWEN3_500}/scores.jsonl",
               "--heldout-score", f"{INTERNVL500}/scores.jsonl", "--ann-file", ANN, "--out-dir", f"{SUPPORTING}/selection_rules"]],
             [f"{SUPPORTING}/selection_rules/*"], needs_annotations=True),
    Analysis("target_context_factorial", "tab:fusion",
             [["attribute_target_context_factorial.py", "--out-dir", f"{SUPPORTING}/factorial_500", "--analyze-only"]],
             [f"{SUPPORTING}/factorial_500/fusion_decomposition_*.csv"]),
    Analysis("multiple_controls", "tab:multicontrol",
             [["attribute_multiple_controls.py", "--source-scores", f"{BOX2000}/scores.jsonl",
               "--out-dir", f"{SUPPORTING}/multiple_controls_500", "--analyze-only"]],
             [f"{SUPPORTING}/multiple_controls_500/multicontrol_row_sensitivity.csv",
              f"{SUPPORTING}/multiple_controls_500/multicontrol_scores_tidy.csv",
              f"{SUPPORTING}/multiple_controls_500/multicontrol_sensitivity_curve.csv",
              f"{SUPPORTING}/multiple_controls_500/multicontrol_summary.csv"]),
    Analysis("automatic_pipeline", "tab:replication",
             [["analyze_automatic_pipeline.py", "--automatic-rows", f"{AUTOMATIC}/views/automatic_rows.jsonl",
               "--automatic-manifest", f"{AUTOMATIC}/views/automatic_manifest.json", "--scores", f"{AUTOMATIC}/qwen25vl7b/scores.jsonl",
               "--multiplicity-audit", f"{AUTOMATIC}/views/multiplicity_audit/automatic_detector_multiplicity_audit.jsonl",
               "--out-dir", f"{AUTOMATIC}/analysis"]],
             [f"{AUTOMATIC}/analysis/*"]),
    Analysis("visual_genome_1000", "fig:persistence",
             [["analyze_target_removal.py", *_two_operator_scores(VG1000), "--out-dir", f"{VG1000}/analysis"],
              ["analyze_target_removal.py", *_two_operator_scores(VG1000), "--rows-file", VG_ROWS, "--out-dir", f"{VG1000}/analysis_verified"]],
             [f"{VG1000}/analysis/*", f"{VG1000}/analysis_verified/*"]),
    Analysis("categories", "tab:semantic",
             [["analyze_target_removal.py", *_two_operator_scores(STRATIFIED), "--rows-file", STRATIFIED_ROWS,
               "--out-dir", f"{STRATIFIED}/analysis_verified"],
              ["analyze_categories.py", *_two_operator_scores(STRATIFIED), "--rows-file", STRATIFIED_ROWS, "--ann-file", ANN,
               "--out-dir", f"{STRATIFIED}/categories_verified"]],
             [f"{STRATIFIED}/analysis_verified/*", f"{STRATIFIED}/categories_verified/*"], needs_annotations=True),
]


# ---------------------------------------------------------------------------------------------------------
# comparison

def _flatten(value, prefix: str = "") -> dict:
    out: dict = {}
    if isinstance(value, dict):
        for key, item in value.items():
            out.update(_flatten(item, f"{prefix}{key}/"))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            out.update(_flatten(item, f"{prefix}{index}/"))
    else:
        out[prefix.rstrip("/")] = value
    return out


def _cell(text: str):
    """A CSV cell as a number, a parsed list or mapping, or the text itself."""
    stripped = text.strip()
    if stripped[:1] in "[{":
        try:
            return json.loads(stripped)
        except ValueError:
            return text
    try:
        return float(stripped)
    except ValueError:
        return text


def read_values(path: Path) -> dict:
    """Every value of a JSON, JSON-lines or CSV file under a key that names its place in the file."""
    name = path.name
    with open(path, encoding="utf-8", newline="") as handle:
        if name.endswith(".json"):
            return _flatten(json.load(handle))
        if name.endswith(".jsonl"):
            return _flatten([json.loads(line) for line in handle if line.strip()])
        if name.endswith(".csv"):
            rows = list(csv.reader(handle))
            header = rows[0] if rows else []
            return _flatten([{column: _cell(cell) for column, cell in zip(header, row)} for row in rows[1:]])
        return {"text": handle.read()}


def _same_file(a: str, b: str) -> bool:
    """Two paths that name the same file of a run: folder and file name agree."""
    return "/" in a and "/" in b and a.rstrip("/").split("/")[-2:] == b.rstrip("/").split("/")[-2:]


def same(a, b, tolerance: float = 1e-9) -> bool:
    if a == b:
        return True
    if isinstance(a, str) and isinstance(b, str):
        return _same_file(a, b)
    if isinstance(a, bool) or isinstance(b, bool):
        return False
    try:
        x, y = float(a), float(b)
    except (TypeError, ValueError):
        return False
    if math.isnan(x) and math.isnan(y):
        return True
    return abs(x - y) <= tolerance * max(1.0, abs(x), abs(y))


def compare_files(recomputed: Path, released: Path, tolerance: float = 1e-9) -> tuple[int, list[str]]:
    new, old = read_values(recomputed), read_values(released)
    keys = sorted(set(new) | set(old))
    absent = "<absent>"
    return len(keys), [key for key in keys if not same(new.get(key, absent), old.get(key, absent), tolerance)]


# ---------------------------------------------------------------------------------------------------------
# mirror of data/

def _is_output(relative: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatchcase(relative, pattern) for pattern in patterns)


def build_mirror(data: Path, work: Path, analyses: list[Analysis], annotations: Path | None = None) -> None:
    """Link every released file that no selected analysis writes; real folders, so that outputs land in the mirror."""
    if annotations is not None:
        (work / ANN).parent.mkdir(parents=True, exist_ok=True)
        (work / ANN).symlink_to(annotations)
    patterns = [pattern for analysis in analyses for pattern in analysis.outputs]
    for folder, _, files in os.walk(data):
        relative_folder = Path(folder).relative_to(data)
        (work / relative_folder).mkdir(parents=True, exist_ok=True)
        for name in files:
            relative = (relative_folder / name).as_posix()
            if name.endswith(".gz") or _is_output(relative, patterns):
                continue
            target = work / relative
            if not target.exists():
                target.symlink_to(Path(folder) / name)
    for analysis in analyses:
        for source, place in analysis.links:
            target = work / place
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.symlink_to(data / source, target_is_directory=True)


def snapshot(data: Path) -> dict:
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in data.rglob("*") if p.is_file()}


# ---------------------------------------------------------------------------------------------------------

def run_analysis(analysis: Analysis, data: Path, work: Path, log_dir: Path) -> dict:
    started = time.time()
    log = log_dir / f"{analysis.name}.log"
    with open(log, "w", encoding="utf-8") as handle:
        for command in analysis.commands:
            argv = [sys.executable, str(SCRIPTS / command[0])] + command[1:]
            handle.write("$ " + " ".join(argv) + "\n")
            handle.flush()
            done = subprocess.run(argv, cwd=work, stdout=handle, stderr=subprocess.STDOUT)
            if done.returncode != 0:
                return {"name": analysis.name, "status": "failed", "log": str(log), "seconds": round(time.time() - started, 1)}
    released = sorted(p.relative_to(data).as_posix() for p in data.rglob("*")
                      if p.is_file() and _is_output(p.relative_to(data).as_posix(), analysis.outputs))
    produced = sorted(p.relative_to(work).as_posix() for p in work.rglob("*")
                      if p.is_file() and not p.is_symlink() and _is_output(p.relative_to(work).as_posix(), analysis.outputs))
    values = 0
    differing: dict[str, list[str]] = {}
    for relative in sorted(set(released) & set(produced)):
        count, keys = compare_files(work / relative, data / relative, analysis.tolerance)
        values += count
        if keys:
            differing[relative] = keys
    result = {
        "name": analysis.name, "paper_items": analysis.paper_items, "files": len(set(released) & set(produced)),
        "values": values, "differing_values": sum(len(keys) for keys in differing.values()),
        "differing_files": {relative: keys[:20] for relative, keys in differing.items()},
        "released_not_recomputed": sorted(set(released) - set(produced)),
        "recomputed_not_released": sorted(set(produced) - set(released)),
        "seconds": round(time.time() - started, 1),
    }
    clean = not (differing or result["released_not_recomputed"] or result["recomputed_not_released"])
    result["status"] = "reproduced" if clean else "differs"
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", default=str(REPO / "data"), help="the released data, expanded by unpack_data.py")
    parser.add_argument("--work", default=None, help="scratch folder (default: $RESIDUAL_BELIEF_WORK/reproduction or ./reproduction)")
    parser.add_argument("--coco-annotations", default=None, help="instances_val2017.json; analyses that need it are skipped without it")
    parser.add_argument("--only", nargs="+", default=None, metavar="NAME")
    parser.add_argument("--list", action="store_true", help="list the analyses and exit")
    args = parser.parse_args(argv)
    if args.list:
        for analysis in ANALYSES:
            print(f"{analysis.name:34s} {analysis.paper_items}")
        return 0
    data = Path(args.data).resolve()
    base = os.environ.get("RESIDUAL_BELIEF_WORK")
    work = Path(args.work).resolve() if args.work else (Path(base) if base else Path.cwd()) / "reproduction"
    if data == work or data in work.parents:
        parser.error("--work must lie outside data/")
    selected = [a for a in ANALYSES if args.only is None or a.name in args.only]
    unknown = set(args.only or []) - {a.name for a in ANALYSES}
    if unknown:
        parser.error("unknown analyses: " + ", ".join(sorted(unknown)))
    if not any(data.rglob("scores.jsonl")):
        parser.error("no expanded score files under data/: run scripts/unpack_data.py first")
    if work.exists():
        shutil.rmtree(work)
    mirror, logs = work / "data", work / "logs"
    logs.mkdir(parents=True)
    before = snapshot(data)
    build_mirror(data, mirror, selected, Path(args.coco_annotations).resolve() if args.coco_annotations else None)
    results = []
    for analysis in selected:
        if analysis.needs_annotations and not args.coco_annotations:
            results.append({"name": analysis.name, "status": "skipped (needs --coco-annotations)"})
        else:
            results.append(run_analysis(analysis, data, mirror, logs))
        latest = results[-1]
        print(f"{latest['name']:34s} {latest['status']:12s} files {latest.get('files', 0):4d}  values {latest.get('values', 0):8d}"
              f"  differing {latest.get('differing_values', 0):6d}  {latest.get('seconds', 0):7.1f} s", flush=True)
    if snapshot(data) != before:
        print("ERROR: a file under data/ changed during the run", file=sys.stderr)
        return 2
    report = {"analyses": results, "values": sum(r.get("values", 0) for r in results),
              "differing_values": sum(r.get("differing_values", 0) for r in results)}
    (work / "reproduction_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    reproduced = sum(r["status"] == "reproduced" for r in results)
    print(f"{reproduced} of {len(results)} analyses reproduced; {report['values']} values compared, "
          f"{report['differing_values']} differ; report: {work / 'reproduction_report.json'}")
    return 0 if reproduced == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
