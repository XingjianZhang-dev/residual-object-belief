# Datasets

No image and no benchmark file is redistributed. The selections of this repository refer to the public data by
identifier.

| Dataset | Use | Source | Identifiers here |
|---|---|---|---|
| COCO 2017, validation split | every COCO cohort | https://cocodataset.org (images `val2017`, annotations `instances_val2017.json`) | `row_id` = `<image id>_<annotation id>` of the target; surviving objects by annotation id |
| Visual Genome | replications on another vocabulary | https://visualgenome.org | `data/cohorts/visual_genome_1000/`, `data/cohorts/visual_genome_500/` (rows, boxes and source records) |
| Causal-HalBench | external counterfactual benchmark | Hugging Face dataset `MM-Hallu/Causal-HalBench`, split `train` | record ids in `data/external/causal_halbench/` |
| BEAF v1 | external before–after benchmark | the benchmark's public release (questions and edited images) | question ids in `data/external/beaf/` |

Set `COCO_ROOT` to a folder that holds `annotations/instances_val2017.json` and `val2017/`. The annotations of
COCO are distributed under CC BY 4.0; each image carries the licence recorded for it in the annotation file, and
the terms of each dataset govern any use of its images.

## Cohorts

`data/cohorts/` holds one JSON Lines file per cohort, one target per image, with the selection manifests under
`data/cohorts/selection/`:

| File | Images | Selection |
|---|---|---|
| `coco_500.jsonl` | 500 | drawn from the population sample of 1,500 targets by a seeded ranking, without any model output |
| `coco_verified_286.jsonl` | 286 | the targets of `coco_500` for which an independent detector finds no second instance of the category |
| `coco_2000.jsonl` | 2,000 | population sample for the attribution stage, with the surviving objects of each image; `coco_2000_subset_500.txt` lists the common cohort of the four models |
| `coco_disjoint_424.jsonl` | 424 | category-stratified sample, disjoint in images from `coco_2000` |
| `coco_pilot_50.jsonl` | 50 | images outside the verified cohort, used once to fix the photorealistic operators |
| `selection/uniqueness_stratified_1000/` | 1,000 (584 verified) | category-stratified sample and its detector check |
| `selection/uniqueness_population_1500/` | 1,500 | population sample of val2017 targets and its checks of target uniqueness; the annotation-free pipeline starts from the same images |
| `visual_genome_1000/`, `visual_genome_500/` | 1,000 (442 verified); 500 | Visual Genome targets with their boxes |
