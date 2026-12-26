# Reproducing the results

Three levels are distinguished, in increasing cost. The first two need no GPU and no image.

## 1. Tables and figures from the released summaries (seconds)

```bash
python -m pip install -r environment/requirements-analysis.txt
python scripts/unpack_data.py                      # expands the compressed score files of data/ (about 1 GB)
python scripts/make_paper_tables.py --out work/tables
python scripts/make_paper_figures.py --out work/figures
python scripts/make_paper_statements.py --out work/statements.json
```

`make_paper_tables.py` writes the rows of twenty tables of the paper as LaTeX (`tab_<name>_rows.tex`); the rows
are those printed in the article. `make_paper_figures.py` draws the figures of persistence, of the region query,
of matched specificity, of held-out transfer and of the regression on object properties; the two figures that
show photographs are described in `docs/FIGURES.md`. `make_paper_statements.py` computes the estimates that the
running text quotes and that stand in no table.

## 2. Summaries from the image-level scores (about ten minutes on one core)

```bash
python scripts/reproduce_summaries.py --coco-annotations $COCO_ROOT/annotations/instances_val2017.json
```

Each analysis below is run on a scratch mirror of `data/` in which the released scores are links and the summaries
are absent; what the analysis writes is then compared with the released summary value by value. Numbers must agree
to a relative tolerance of 1e-9 (1e-6 for `edit_outline`, whose logistic models are fitted iteratively), every other
value exactly. The run ends with

```
42 of 42 analyses reproduced; 9366039 values compared, 0 differ
```

Analyses that read COCO annotations (categories, boxes of the removed targets) are skipped when
`--coco-annotations` is not given; no image is read. `--list` prints the analyses and `--only NAME ...` runs a
selection. Bootstrap and permutation draws are seeded, so the intervals are reproduced as well as the estimates.

| Analysis | Paper item | Scripts | Recomputed under |
|---|---|---|---|
| `persistence` | tab:persistence; tab:operators; tab:operators-full | `analyze_persistence.py` | `measurement/coco_verified_286/` |
| `persistence_rorem` | tab:operators-full | `analyze_persistence.py` | `measurement/coco_verified_286_rorem/` |
| `persistence_qwen3vl32b` | tab:persistence | `analyze_persistence.py` | `measurement/coco_verified_286_qwen3vl32b/` |
| `consensus` | tab:persistence; tab:ladder; tab:verification | `measure_consensus.py` | `measurement/coco_verified_286/` |
| `consensus_rorem` | tab:operators-full | `measure_consensus.py` | `measurement/coco_verified_286_rorem/` |
| `consensus_qwen3vl32b` | tab:persistence; tab:ladder | `measure_consensus.py` | `measurement/coco_verified_286_qwen3vl32b/` |
| `verifier_selection` | tab:verification | `analyze_verifier_selection.py` | `verification/removals/` |
| `region_query` | tab:region; fig:region | `measure_region_query.py` | `region_query/` |
| `two_queries` | tab:two-queries | `analyze_two_queries.py` | `region_query/` |
| `controls_question_only` | tab:controls | `measure_question_only_controls.py` | `controls_question_only/` |
| `judges_edited_view` | tab:judges | `judge_edited_view.py` | `judges/edited_view/` |
| `judges_observed_and_edited` | tab:judges-pair | `judge_with_observed_image.py` | `judges/observed_and_edited/` |
| `calibration` | appendix: calibration | `analyze_calibration.py` | `calibration/` |
| `edit_outline` | appendix: outline of the edit | `analyze_edit_outline.py` | `edit_outline/` |
| `protocol_components` | appendix: protocol components | `analyze_protocol_components.py` | `protocol_components/` |
| `attribution_statistics_controls` | tab:strata; fig:specificity | `analyze_attribution.py` | `attribution/coco_2000/qwen25vl7b__box__statistics_controls/` |
| `attribution_500_box` | tab:matrix; tab:strata-models; fig:specificity | `analyze_attribution.py` | `attribution/coco_500/box/` |
| `attribution_500_lama` | tab:matrix; tab:strata-models; fig:specificity | `analyze_attribution.py` | `attribution/coco_500/lama/` |
| `attribution_500_telea` | tab:matrix; tab:strata-models; fig:specificity | `analyze_attribution.py` | `attribution/coco_500/telea/` |
| `adjacent_controls` | tab:adjacent | `attribute_adjacent_controls.py`, `analyze_adjacent_controls_by_overlap.py`, `analyze_adjacent_controls_beyond_target.py` | `attribution/coco_2000/box__adjacent_controls/` |
| `drivers` | tab:knowndriver | `attribute_driver_test.py` | `drivers/*/` |
| `specificity_coco_2000_box` | fig:specificity; tab:strata; fig:mechanism | `analyze_object_removal.py` | `attribution/coco_2000/qwen25vl7b__box/analysis/` |
| `specificity_coco_2000_lama` | fig:specificity | `analyze_object_removal.py` | `attribution/coco_2000/qwen25vl7b__lama/analysis/` |
| `specificity_coco_2000_telea` | fig:specificity | `analyze_object_removal.py` | `attribution/coco_2000/qwen25vl7b__telea_1000/analysis/` |
| `specificity_coco_disjoint_424` | fig:specificity | `analyze_object_removal.py` | `attribution/coco_disjoint_424/qwen25vl7b__box/analysis/` |
| `specificity_visual_genome_500` | fig:specificity | `analyze_object_removal.py` | `attribution/visual_genome_500/qwen25vl7b__box/analysis/` |
| `specificity_internvl35_8b_500` | fig:transfer | `analyze_object_removal.py` | `attribution/supporting/internvl35_8b__box_500/analysis/` |
| `specificity_qwen3vl32b_500` | fig:transfer | `analyze_object_removal.py` | `attribution/supporting/qwen3vl32b__box_500/analysis/` |
| `object_properties_coco_2000_box` | fig:mechanism | `analyze_object_properties.py` | `attribution/coco_2000/qwen25vl7b__box/mechanisms/` |
| `object_properties_coco_2000_lama` | fig:mechanism | `analyze_object_properties.py` | `attribution/coco_2000/qwen25vl7b__lama/mechanisms/` |
| `object_properties_coco_2000_telea` | fig:mechanism | `analyze_object_properties.py` | `attribution/coco_2000/qwen25vl7b__telea_1000/mechanisms/` |
| `object_properties_internvl35_8b_500` | fig:mechanism | `analyze_object_properties.py` | `attribution/supporting/internvl35_8b__box_500/mechanisms/` |
| `object_properties_qwen3vl32b_500` | fig:mechanism | `analyze_object_properties.py` | `attribution/supporting/qwen3vl32b__box_500/mechanisms/` |
| `transfer_across_operators` | fig:transfer | `analyze_transfer_across_operators.py` | `attribution/supporting/cross_operator/` |
| `transfer_across_models` | fig:transfer | `analyze_transfer_across_models.py` | `attribution/supporting/cross_model_500/` |
| `removal_detector_check` | appendix: completeness of removal | `analyze_removal_detector_check.py` | `attribution/supporting/detector_combined/` |
| `selection_rules` | appendix: held-out selection and simple rules | `analyze_selection_rules.py` | `attribution/supporting/selection_rules/` |
| `target_context_factorial` | tab:fusion | `attribute_target_context_factorial.py` | `attribution/supporting/factorial_500/` |
| `multiple_controls` | tab:multicontrol | `attribute_multiple_controls.py` | `attribution/supporting/multiple_controls_500/` |
| `automatic_pipeline` | tab:replication | `analyze_automatic_pipeline.py` | `measurement/coco_automatic_1500/analysis/` |
| `visual_genome_1000` | fig:persistence | `analyze_target_removal.py` | `measurement/visual_genome_1000/analysis/`, `measurement/visual_genome_1000/analysis_verified/` |
| `categories` | tab:semantic | `analyze_target_removal.py`, `analyze_categories.py` | `measurement/coco_stratified_1000/analysis_verified/`, `measurement/coco_stratified_1000/categories_verified/` |

Two inputs of these analyses are frozen draws rather than computed values: the locations of the controls
(`data/placements/`) and the random candidate of the transfer across models
(`data/attribution/supporting/cross_model_500/random_candidates.csv`).

Summaries that the scoring scripts write in the same run as the scores are distributed as they were written and
are not recomputed at this level, because they need images or models: the verification of removals
(`data/verification/`), the detector checks of the attribution stage, the saliency validation on 100 images, the
metrics of Causal-HalBench and BEAF, and the checks of target uniqueness and of view integrity under
`data/cohorts/selection/` and `data/measurement/coco_automatic_1500/views/`.

## 3. Scores from images (GPU)

The scripts under `scripts/` render every view from the public images with the frozen selections of
`data/cohorts/` and placements of `data/placements/`, and score it. `docs/DATASETS.md` and `docs/MODELS.md` give
the sources; `environment/` records the package versions of the reported runs and the SHA-256 of the model
weights (`scripts/verify_weights.py`). Paths are read from the environment:

```bash
export COCO_ROOT=/path/to/coco2017          # annotations/ and val2017/
export MODELS_DIR=/path/to/models           # local copies of the weights
export RESIDUAL_BELIEF_WORK=/path/to/work   # where runs are written
python -m pip install -r requirements.txt   # after torch and torchvision for your CUDA version
```

```bash
ANN=$COCO_ROOT/annotations/instances_val2017.json; IMG=$COCO_ROOT/val2017; WORK=$RESIDUAL_BELIEF_WORK
```

**Measurement stage.** One run per model and operator; the operator ids are listed in `docs/MODELS.md`. For the
photorealistic removers add `--objectclear-repo`, or nothing for RORem:

```bash
python scripts/measure_operators.py --operator bbox_mean \
    --rows-file data/cohorts/coco_verified_286.jsonl --ann-file $ANN --image-dir $IMG \
    --out-dir $WORK/measurement/qwen25vl7b__bbox_mean --model-id $MODELS_DIR/Qwen2.5-VL-7B-Instruct \
    --max-residuals 0 --batch-size 4 --max-pixels 262144 --generation-audit-fraction 0.02 --local-files-only
python scripts/verify_removals.py --views $WORK/measurement/qwen25vl7b__bbox_mean/views.jsonl \
    --rows-file data/cohorts/coco_verified_286.jsonl --out-dir $WORK/verification \
    --damoyolo-dir $MODELS_DIR/cv_tinynas_object-detection_damoyolo
python scripts/measure_consensus.py --measurement-dir $WORK/measurement --verified $WORK/verification/verified_removals.jsonl
```

`scripts/measure_region_query.py`, `measure_question_only_controls.py`, `judge_edited_view.py` and
`judge_with_observed_image.py` put the further questions of this stage to the same views.

**Attribution stage.** Geometric controls alone, or geometric and statistics-matched controls at the frozen
locations; the adjacency-matched controls and the test of sufficiency are separate runs:

```bash
python scripts/attribute_object_removal.py --erasure bbox_mean --rows-file data/cohorts/coco_2000.jsonl \
    --ann-file $ANN --image-dir $IMG --out-dir $WORK/attribution/qwen25vl7b__box \
    --model-id $MODELS_DIR/Qwen2.5-VL-7B-Instruct --local-files-only
python scripts/attribute_with_controls.py render --rows-file data/cohorts/coco_2000.jsonl \
    --row-ids data/cohorts/coco_2000_rows.txt --placements data/placements/controls_statistics/placements.jsonl \
    --ann-file $ANN --image-dir $IMG --out-dir $WORK/attribution/qwen25vl7b__box__statistics_controls
python scripts/attribute_with_controls.py score --out-dir $WORK/attribution/qwen25vl7b__box__statistics_controls \
    --model-id $MODELS_DIR/Qwen2.5-VL-7B-Instruct --prompt neutral --batch-size 4 --local-files-only
python scripts/attribute_adjacent_controls.py render --rows-file data/cohorts/coco_2000.jsonl \
    --placements data/placements/controls_adjacent/placements.jsonl --ann-file $ANN --image-dir $IMG --out-dir $WORK/adjacent
python scripts/attribute_adjacent_controls.py score --out-dir $WORK/adjacent --model-key qwen25vl7b --prompt neutral
```

The header of every script states its purpose, and `--help` its arguments.

Every scoring script resumes from the records already present in its output folder, and each writes a manifest
with its settings beside the scores. First-token scores depend on the library versions and on the GPU at the level
of the last decimals; the released scores are the ones behind the article.

## Tests

```bash
python -m pytest tests
```

The tests check the released data against `data/MANIFEST.csv` and exercise the statistics, the benchmark metrics,
the placement of controls and the rendering of target views on synthetic inputs.

`docs/PAPER_ITEMS.md` lists every table and figure of the article with the command that produces it.
