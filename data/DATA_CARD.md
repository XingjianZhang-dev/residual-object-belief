# Data card

Image-level outputs behind every table and figure of *Residual Object Belief after Visual Deletion: Measurement
and Attribution in Vision–Language Models*. `MANIFEST.csv` lists every file with its size, SHA-256, and the
tables or figures that use it. Licence: CC BY 4.0 (see `LICENSE-DATA`).

## What a record is

Every score file is JSON Lines (gzip-compressed where large). One record is one question put to one model about
one view of one image:

| Field | Meaning |
|---|---|
| `row_id` | image and target, `<COCO image id>_<annotation id>` (Visual Genome rows use their own ids) |
| `target_category` | category named in the question |
| `erasure` | removal operator: `bbox_mean` (box replacement), `telea`, `lama_modelscope` (LaMa), `photoreal_objectclear` (ObjectClear), `photoreal_rorem` (RORem) |
| `view_id`, `view_type` | which view of the image was shown (observed image, target-removed view, matched-area edit, crop, removal of a surviving object, its control, ...) |
| `prompt_id` | `evidence_strict` (evidence-only prompt), `neutral`, `visible_strict` (visible-only prompt) |
| `p_yes` | probability of *yes* at the first answer token, renormalized over the yes and no spellings of the tokenizer |
| `yes_no_log_odds` | `logit(p_yes)`; all contrasts of the paper are differences of this quantity |
| `yes_logit_group`, `no_logit_group`, `answer_token_ids` | the two pooled logits and the token ids they pool |
| `path` | relative name of the rendered view; images are not distributed (see below) |

Model keys: `qwen25vl7b` (Qwen2.5-VL-7B-Instruct), `llava_ov7b` (LLaVA-OneVision-7B), `internvl35_8b`
(InternVL3.5-8B), `qwen3vl32b` (Qwen3-VL-32B). Revisions and file hashes are in `docs/MODELS.md`.

## Directories

| Directory | Content | Used by |
|---|---|---|
| `cohorts/` | target selections: `coco_verified_286`, `coco_500`, `coco_2000` (with its row lists and 500-image subset), `coco_disjoint_424`, `coco_pilot_50`, `visual_genome_500`, `visual_genome_1000`; `selection/` holds the selection manifests and the detector checks of target uniqueness | cohort table |
| `measurement/coco_verified_286/` | the measurement stage on the 286 detector-verified COCO targets: one directory `<model>__<operator>` of views and scores for each of three models and four operators (`<operator>` is the operator id of the `erasure` field), the consensus across operators (`consensus_all_operators.json`), the report by operator and the per-model analyses | persistence tables, strength of belief |
| `measurement/coco_verified_286_rorem/` | the same targets under the second photorealistic remover | operator table |
| `measurement/coco_verified_286_qwen3vl32b/` | the same targets and operators for Qwen3-VL-32B | persistence tables |
| `measurement/coco_500/` | box replacement and Telea on the 500-image cohort for two models | appendix |
| `measurement/operator_pilot/` | outcome of the pilot on 50 images that fixed the photorealistic operators | appendix |
| `measurement/coco_automatic_1500/` | the annotation-free pipeline: views, scores, detector checks and analysis | replication table |
| `measurement/coco_stratified_1000/` | box replacement and Telea on 1,000 category-stratified COCO images for Qwen2.5-VL-7B; the analyses take the 584 detector-verified ones | category table |
| `measurement/visual_genome_1000/` | box replacement and Telea on 1,000 Visual Genome images for Qwen2.5-VL-7B, with the analyses of all images and of the 442 detector-verified ones | persistence figure |
| `region_query/` | the edited region shown alone: views, scores, `summary.json`, and the verification by two queries (`two_queries.json`) | region table and figure, two-query table |
| `controls_question_only/` | question-only and background-only controls | controls table |
| `verification/` | outputs of the three removal verifiers and the verified removals | verification tables |
| `calibration/`, `protocol_components/`, `edit_outline/` | summaries of calibration, of the protocol's components, and of the outline of the edit | appendix |
| `attribution/coco_2000/` | removal of surviving objects and matched controls for Qwen2.5-VL-7B (box, LaMa, Telea), statistics-matched controls, adjacency-matched controls for four models | specificity figure and tables |
| `attribution/coco_500/` | four models under box, LaMa and Telea on the 500-image subset | model and operator tables |
| `attribution/coco_disjoint_424/`, `attribution/visual_genome_500/` | image-disjoint cohort and Visual Genome | specificity figure |
| `attribution/supporting/` | multiple controls, target–context factorial, transfer across operators and models (with the random candidate of every comparison, `cross_model_500/random_candidates.csv`), selection rules, saliency baseline, detector checks | appendix tables, transfer figure |
| `placements/` | frozen locations of the statistics-matched and adjacency-matched controls | control tables |
| `drivers/` | the sufficiency test that defines a driver object and the audit's ranking of it | driver table |
| `judges/` | verdicts of vision–language judges on verified removals, from the edited view alone and with the observed image | judge tables |
| `external/` | scores on Causal-HalBench and BEAF | replication table |

## Paths and checksums inside the files

Paths recorded in the files are relative to `data/`, to the dataset folder (`datasets/`) or to the model folder
(`models/`). The rendered views that they name can be regenerated and are not part of the release. A SHA-256
recorded in a manifest refers to the uncompressed file (`scripts/unpack_data.py`) where that file is released
here; the others identify inputs that are not redistributed. `MANIFEST.csv` holds the SHA-256 of every file as
distributed.

## What is not here

No image of COCO or Visual Genome, no rendered view, no model weight and no benchmark file is redistributed.
`docs/DATASETS.md` gives the sources; `scripts/` regenerate every view from the public images with the frozen
selections and placements in this folder.
