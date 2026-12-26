# Residual Object Belief after Visual Deletion

Code and data for the article *Residual Object Belief after Visual Deletion: Measurement and Attribution in
Vision–Language Models* (Xingjian Zhang and Jiangnan Wang).

A vision–language model that affirms an object may go on affirming it after the object has been removed from the
image. The audit released here measures that residual belief and attributes it. The **measurement stage** removes
a recognized target with several operators, verifies the removal with independent detectors, and asks the model
again. The **attribution stage** removes each surviving object in turn and sets the change in belief against a
matched control edit, which yields the matched specificity of the object.

## Contents

| Path | Content |
|---|---|
| `residual_belief/` | library: first-token scoring, rendering of views, placement of controls, statistics |
| `scripts/` | one script per step of the two stages and per analysis; `reproduce_summaries.py`, `make_paper_tables.py`, `make_paper_figures.py`, `make_paper_statements.py` |
| `data/` | image-level scores of every run of the article, cohorts, control placements and summaries (`data/DATA_CARD.md`, `data/MANIFEST.csv`) |
| `docs/` | datasets, models, figures, and the list of the article's tables and figures |
| `environment/` | package versions of the reported runs and SHA-256 of the model weights |
| `tests/` | tests of the statistics, of the rendering and of the released data |

## Quick start

No GPU and no image is needed to recompute the results from the released scores:

```bash
python -m pip install -r environment/requirements-analysis.txt
python scripts/unpack_data.py
python scripts/reproduce_summaries.py --coco-annotations /path/to/instances_val2017.json
python scripts/make_paper_tables.py --out work/tables
python scripts/make_paper_figures.py --out work/figures
python scripts/make_paper_statements.py --out work/statements.json
```

`reproduce_summaries.py` recomputes 42 analyses from the image-level scores and compares them with the released
summaries value by value. `REPRODUCE.md` describes the three levels of reproduction, down to the scoring of the
models from the public images.

## Data

`data/` holds some 700 files (about 230 MB compressed): one record per question put to a model about a view of an
image, for four models, five removal operators and three prompts, with the selections and placements that fix
every view. Images of COCO and Visual Genome, rendered views, model weights and benchmark files are not
redistributed; `docs/DATASETS.md` and `docs/MODELS.md` give their sources.

## Licence and citation

The code is released under the MIT licence (`LICENSE`) and the data under CC BY 4.0 (`LICENSE-DATA`). Please cite
the article; `CITATION.cff` carries the reference. Version 1.0.0 is archived at Zenodo:
[doi.org/10.5281/zenodo.25652212](https://doi.org/10.5281/zenodo.25652212).
