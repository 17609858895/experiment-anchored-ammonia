# Experiment-anchored estimates of ammonia mitigation from fertilizer management

Core analysis code for "Field experiments reveal that machine-learning scenarios can understate ammonia mitigation from fertilizer management".

The code compares the effect of nine fertilizer practices predicted by machine-learning models with the effect measured in paired treatments of studies that were withheld from training. It then estimates practice effects from differences within sites (EXACT) and applies them to global emission maps of rice, wheat and maize.

## Main results

| Quantity | Value |
|---|---|
| Effect recovery of the replicated random forest, withheld studies | 29% (95% CI 18–44%) |
| Effect recovery of the same forest, random folds | 63% |
| Effect recovery of EXACT (paired) | 77% (60–105%) |
| Predicted share of the measured reduction in summed emission, practices of the global scenario, withheld studies: replicated forest / LightGBM / crop-specific EXACT | 58% (46–74%) / 91% (76–110%) / 105% (90–127%) |
| Correlation of predicted and measured study means, replicated forest / LightGBM / EXACT (paired) | 0.25 / 0.41 / 0.50 |
| Abatement credited by the replicated forest, enhanced-efficiency fertilizer with deep placement | 2.09 Tg N per year (1.63–2.31) |
| Abatement based on measured effects | 2.93 Tg N per year (2.58–3.20) |
| Abatement missed by the replicated forest | 0.83 Tg N per year (0.55–1.28) |
| Abatement missed by LightGBM | 0.42 Tg N per year (0.18–0.83) |

The numerical results behind the figures are in `tables/Supplementary_Tables.xlsx`, and summary tables are in `results/`.

## Run the analysis

Use Python 3.12, install the packages with `python -m pip install -r requirements.txt`, and download the input files listed in [data/README.md](data/README.md). Run every script from the `scripts` folder, for example

    cd scripts
    python 14_contrast_graph.py

| Script | Content |
|---|---|
| `common.py`, `pairs.py` | Data loading, study-grouped folds, paired comparisons |
| `14_contrast_graph.py` | EXACT (network): within-site contrasts, weighted least squares, withheld-study predictions |
| `12_effect_layer_conformal.py` | EXACT (paired): mean effects, heterogeneity weight, conformal intervals |
| `10_replicate_xu_rf.py` | Replication of the published random forest and its input-swap predictions |
| `01_benchmark_20models.py`, `09_fewshot_anchor.py` | Emission-level learners, stacking, correction with local observations |
| `03_contrast_benchmark.py`, `06_effect_learner_variants.py`, `11_fair_dml.py` | Other learners, varying-coefficient boosting and double machine learning |
| `13_additivity.py`, `15_extra_diagnostics.py`, `17_extra_panels_data.py` | Additivity, learning curves, choice among practices, transfer in time |
| `16_figure_data.py` | Mean effects, crop-specific effects, urease inhibitors and soil pH, trial siting |
| `18_map_data.py`, `19_abatement_bootstrap.py`, `20_area_totals.py` | Global abatement and its confidence intervals |
| `21_optimal_potential.py` | Lowest-emitting combination of practices by crop |
| `ppml.py`, `30_emission_scale.py` | Practice effects on the scale of summed emission (Poisson pseudo-maximum likelihood within sites), test on withheld studies, and the effects, potentials and variants used for all totals |
| `22_robustness.py`, `23_scenario_checks.py`, `24_same_pairs_check.py` | Alternative weightings and scenario sensitivity |
| `26_confounding_test.py` | Learners with and without study means of the inputs |
| `27_lightgbm_scenario.py` | Global scenario with other learners |
| `28_accuracy_and_sensitivity.py` | Accuracy for individual studies, test of crop-specific effects, differences among studies, additivity subsets |
| `29_scenario_intervals.py` | Confidence intervals of the forest scenario and of the credited share of abatement |
| `31_variant_intervals.py` | Confidence intervals of all alternative global estimates and of the direct comparisons |
| `25_supplementary_tables.py` | Supplementary tables |
| `generate_paper_figures.py` | Figures 1–7 at printed size, with `figkit.py`, `mainkit.py`, `figs_extra.py`, `strips.py` and `isoicons.py`; written to `figures/` |
| `generate_supplementary_figures.py` | Figures S1–S12, with the same layout tools |

Run scripts 10, 14, 03, 11 and 01 first, because the later scripts read their output. Run `30_emission_scale.py` after 16, 17, 19, 21 and 27 and before 18, 20, 23, 29, 31 and 25; it replaces the estimates based on mean log ratios in the tables of 16, 17, 19 and 21 by estimates on the emission scale and keeps the former in columns named `exactlog`. `19_abatement_bootstrap.py` refits the forest 1,000 times and takes several hours. The strength of the shrinkage in `06_effect_learner_variants.py` can be varied with `python 06_effect_learner_variants.py 4 "zero|0.025,zero|0.1,zero|1.0" shrinkage`. In file names and columns, `xu_rf` is the replicated random forest, `graph` is EXACT (network) and `anchor` is EXACT (paired).

Run the two figure scripts after all other scripts; `python generate_paper_figures.py Fig04` or `python generate_supplementary_figures.py FigS04` draws a single figure. The figures use the Arial font.

## Data sources

Field observations and emission maps: Xu et al. (2024), https://doi.org/10.1038/s41586-024-07020-z and https://doi.org/10.5281/zenodo.10302502. Harvested areas: CROPGRIDS, https://doi.org/10.1038/s41597-024-03247-7. The input data are not included in this repository.
