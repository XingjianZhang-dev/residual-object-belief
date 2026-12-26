# Figures

`scripts/make_paper_figures.py` draws the five data figures of the article from the released summaries:

| Figure | File | Data |
|---|---|---|
| Persistence across models, prompts and datasets | `strict_persistence.pdf` | `consensus_all_operators.json` of the verified cohort; `measurement/visual_genome_1000/analysis_verified/` |
| Decomposition by the region query | `fig_region_decomposition.pdf` | `region_query/summary.json` |
| Matched specificity | `fig_specificity_forest.pdf` | `analysis/ablation_summary.csv` of the five runs of Qwen2.5-VL-7B; summaries of the statistics-matched controls and of the 500-image cohort |
| Held-out transfer | `fig_driver_transfer.pdf` | `attribution/supporting/cross_operator/`, `attribution/supporting/cross_model_500/` |
| Properties of sustaining objects | `fig_mechanism_coefficients.pdf` | `attribution/coco_2000/qwen25vl7b__box/mechanisms/mechanism_regression.csv` |

## Figures that show photographs

Two figures are assembled from COCO val2017 images, which this repository does not redistribute. Both show only
images under a CC BY 2.0 licence, chosen by the rules stated below.

**The audit of one image.** Among the images under a CC BY licence whose removed target Qwen2.5-VL-7B still
affirms (box replacement, neutral prompt), the pair of target and surviving object with the largest matched
specificity: image 190007, target annotation 651195 (surfboard), surviving object annotation 191121 (person);
matched specificity 8.90. The four views are the observed image, the target-removed view, the view from which the
surviving object is removed as well, and the view with the matched control edit; they are rendered by
`residual_belief/render/object_views.py` as in `scripts/attribute_object_removal.py`, and their scores are the
records of `row_id` `190007_651195` in `data/attribution/coco_2000/qwen25vl7b__box/scores.jsonl`.

**Three verified removals that a model still affirms.** For each of the three 7–8B models, among the ObjectClear
removals of the verified cohort that pass every verifier and whose image is under a CC BY licence, the removal
that the model affirms with the highest probability under the evidence-only prompt: `248631_1107163` (mouse,
Qwen2.5-VL-7B), `352760_473214` (person, LLaVA-OneVision-7B), `563349_438675` (person, InternVL3.5-8B). Of the 39
removals that meet the two conditions, 28 are affirmed by no model and 11 by exactly one. The scores are in
`data/measurement/coco_verified_286/<model>__photoreal_objectclear/scores.jsonl` and
`data/region_query/<model>/scores.jsonl`; the views are rendered by `scripts/measure_operators.py`.
