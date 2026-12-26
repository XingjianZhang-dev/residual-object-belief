# Tables and figures of the article

Items are named by their labels in the article's source, which `data/MANIFEST.csv` and `REPRODUCE.md` use as well.
The third column gives the command that produces the item from the released data; the fourth, the analyses of
`scripts/reproduce_summaries.py` that recompute the summaries behind it.

| Label | Title | Produced by | Recomputed by |
|---|---|---|---|
| `fig:example` | A target-removed image in which a surviving object sustains the belief | photographs; see `docs/FIGURES.md` | — |
| `tab:notation` | Notation | notation, no data | — |
| `tab:cohorts` | Cohorts and their roles | counts of `data/cohorts/` and of the analyses | — |
| `tab:persistence` | Persistence rate under the consensus of removal operators (%) | `make_paper_tables.py --only persistence` | `persistence`, `persistence_qwen3vl32b`, `consensus`, `consensus_qwen3vl32b` |
| `fig:persistence` | Residual object belief across models, prompts and datasets | `make_paper_figures.py --only persistence` | `visual_genome_1000` |
| `tab:operators` | Persistence by removal operator (%) | `make_paper_tables.py --only operators` | `persistence` |
| `tab:region` | Decomposition of persistence by the edited region | `make_paper_tables.py --only region` | `region_query` |
| `fig:region` | Context-driven and region-supported persistence | `make_paper_figures.py --only region` | `region_query` |
| `fig:examples` | Verified removals that a model continues to affirm | photographs; see `docs/FIGURES.md` | — |
| `tab:ladder` | Persistence of recognized targets under successively stricter criteria | `make_paper_tables.py --only ladder` | `consensus`, `consensus_qwen3vl32b` |
| `fig:specificity` | Population specificity of surviving objects | `make_paper_figures.py --only specificity` | `attribution_statistics_controls`, `attribution_500_box`, `attribution_500_lama`, `attribution_500_telea`, `specificity_coco_2000_box`, `specificity_coco_2000_lama`, `specificity_coco_2000_telea`, `specificity_coco_disjoint_424`, `specificity_visual_genome_500` |
| `tab:strata` | Matched specificity by the position of the surviving object and the fate of the belief | `make_paper_tables.py --only strata` | `attribution_statistics_controls`, `specificity_coco_2000_box` |
| `tab:strata-models` | Matched specificity for four models, by the fate of the belief and the position of the surviving object | `make_paper_tables.py --only strata_models` | `attribution_500_box`, `attribution_500_lama`, `attribution_500_telea` |
| `fig:transfer` | Held-out transfer of identified objects | `make_paper_figures.py --only transfer` | `specificity_internvl35_8b_500`, `specificity_qwen3vl32b_500`, `transfer_across_operators`, `transfer_across_models` |
| `tab:knowndriver` | Identification of an independently defined driver | `make_paper_tables.py --only knowndriver` | `drivers` |
| `tab:judges` | Verdicts of vision–language judges on verified removals | `make_paper_tables.py --only judges` | `judges_edited_view` |
| `tab:operators-full` | Persistence by model, removal operator and prompt | `make_paper_tables.py --only operators_full` | `persistence`, `persistence_rorem`, `consensus_rorem` |
| `tab:continuous` | Strength of the belief after removal | `make_paper_tables.py --only continuous` | — |
| `tab:verification` | Independent verification of removal | `make_paper_tables.py --only verification` | `consensus`, `verifier_selection` |
| `tab:controls` | Question-only and background-only controls | `make_paper_tables.py --only controls` | `controls_question_only` |
| `tab:replication` | Replication without annotation and on external benchmarks | `make_paper_tables.py --only replication` | `automatic_pipeline` |
| `tab:semantic` | Persistence by object category | `make_paper_tables.py --only semantic` | `categories` |
| `tab:fusion` | Target–context factorial | `make_paper_tables.py --only fusion` | `target_context_factorial` |
| `tab:multicontrol` | Specificity against multiple controls | `make_paper_tables.py --only multicontrol` | `multiple_controls` |
| `tab:adjacent` | Matched specificity against adjacency-matched controls | `make_paper_tables.py --only adjacent` | `adjacent_controls` |
| `tab:matrix` | Matched specificity across models and operators | `make_paper_tables.py --only matrix` | `attribution_500_box`, `attribution_500_lama`, `attribution_500_telea` |
| `fig:mechanism` | Properties of sustaining objects | `make_paper_figures.py --only properties` | `specificity_coco_2000_box`, `object_properties_coco_2000_box`, `object_properties_coco_2000_lama`, `object_properties_coco_2000_telea`, `object_properties_internvl35_8b_500`, `object_properties_qwen3vl32b_500` |
| `tab:two-queries` | Verification of a removal by the scene, by the edited region and by both | `make_paper_tables.py --only two_queries` | `two_queries` |
| `tab:judges-pair` | Verdicts with and without the observed image | `make_paper_tables.py --only judges_pair` | `judges_observed_and_edited` |
