# DeepHit vs regression models for competing-risks mortality prediction (NHANES 2005–2018)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24753399.svg)](https://doi.org/10.5281/zenodo.24753399)

Code for a comparison, with a registered analysis plan, of a deep-learning competing-risks model (DeepHit) with Fine-Gray, Fine-Gray with splines, cause-specific Cox and an age + sex model. All five predict the 5- and 10-year risk of cardiovascular and cancer death in 36,773 US adults.

**Analysis plan registered before any model was fitted to the corrected cohort:** [osf.io/ahjt4](https://osf.io/ahjt4) (24 November 2026). Changes after registration are filed there as dated updates (28 November, 1 December and 11 December 2026).

## Data

- **Source:** NHANES 2005–2018 (seven cycles), linked to the NCHS 2019 public-use mortality files, with follow-up to 31 December 2019. Every file is public and downloaded by `01_prepare.py` directly from the CDC.
- **Cohort:** adults aged 18 or older, eligible for mortality linkage, with known vital status and follow-up, who attended the examination and reported no previous cancer.
- **Outcomes:** cardiovascular death (heart disease and cerebrovascular disease), cancer death, and death from other causes as a competing event.
- **Predictors:** 19 standard clinical and demographic variables. Missing values are imputed with MICE (20 datasets).

## How to run

Run the scripts in order from the repository folder. Each script writes into `data/`, which is not tracked by git.

```bash
python  scripts/01_prepare.py      # cohort + predictors from the raw CDC files (needs internet)
Rscript scripts/02_impute.R        # MICE, 20 imputations (~1 h)
Rscript scripts/03_regression.R    # folds + regression models, out-of-fold predictions (~25 min)
Rscript scripts/03c_sample_size.R   # sample-size criteria of Riley et al. (2020) for the regression models (~3 min)
python  scripts/04_deephit.py      # DeepHit: nested tuning, 10 imputations, 10 seeds (GPU, several hours)
Rscript scripts/05_evaluate.R      # IPA, Brier, AUC, C-index, calibration, contrasts, subgroups (~30 min)
python  scripts/06a_temporal_deephit.py   # temporal validation, DeepHit: train 2005-2010, test 2011-2014 (GPU, ~1 h)
Rscript scripts/06b_temporal.R            # temporal validation, all models + scoring at 5 years (~10 min)
python  scripts/07a_sensitivity_deephit.py # sensitivity analyses, DeepHit: complete cases + winsorised predictors (GPU, ~1.5 h)
Rscript scripts/07b_sensitivity.R         # sensitivity analyses, all models: complete cases, winsorised, 20 imputations, age only (~45 min)
Rscript scripts/07c_exploratory.R         # post-hoc / exploratory, not registered: summed fine-gray risks, o/e and ici uncertainty, deephit seed ensemble (~40 min)
Rscript scripts/08a_importance.R          # feature importance, regression models: permutation importance + model export (~30 min)
python  scripts/08b_importance.py         # feature importance, DeepHit permutation importance + KernelSHAP for DeepHit, Fine-Gray, cause-specific Cox (GPU, ~1.5 h)
Rscript scripts/10_reporting.R            # post-hoc reporting additions: full fine-gray and cause-specific cox models (to models/), subgroup results with cis (~20 min)
python  scripts/04_deephit.py --part final # post-hoc: one DeepHit network tuned and fitted on all of imputation 1, to share (to models/; GPU, ~45 min)
python  scripts/09_figures.py            # figures (pdf + png) and tables (csv + markdown) for the article and supplement (~1 min)
```

Options that are not part of the default run:

- `04_deephit.py --cens cycle` and `05_evaluate.R --cens cycle` reproduce the analysis exactly as first registered, with censoring weights stratified by NHANES cycle. Those weights are not valid at 10 years (see the registration updates), so the default is marginal Kaplan-Meier weights.
- `04_deephit.py --part refit_degenerate`, followed by `05_evaluate.R --dh-dir data/v2_04_deephit_km_refit --out v2_05_evaluation_km_refit`, is a post-hoc sensitivity analysis. It refits only the DeepHit fits that stopped learning.
- `04_deephit.py --max-layers 10 --part tune`, then `--max-layers 10 --part primary`, followed by `05_evaluate.R --dh-dir data/v2_04_deephit_km_depth10 --out v2_05_evaluation_km_depth10`, is a post-hoc sensitivity analysis of the search space: the same tuning and fits with networks of up to 10 layers instead of 6 (GPU, about 4–5 hours). It writes to its own folders.
- `12_check_failed_fits.py` applies the failed-fit rule of Table S22 to every DeepHit run (the main run, the registered run, the depth-10 search, temporal validation and the sensitivity analyses) and prints the depth chosen in each outer fold of the depth-10 search (post hoc).
- `13_final_checks.py` holds the last post hoc checks (section S1.16 of the supplement): AUC against age + sex, t instead of normal quantiles in Rubin's rules, AUC within folds, the winsorised analysis without its failed fit, validation loss of every fit, and cancer risk by smoking status. It works on saved predictions and first checks that it reproduces step 5.
- `11_infold_imputation.R`, followed by `05_evaluate.R --reg-dir data/v2_11_infold --no-deephit --imps 1:5 --no-subgroups --out v2_05_evaluation_infold`, is a post-hoc sensitivity analysis of the imputation: the regression models refitted with the imputation done inside each fold, the test part imputed without its outcomes (CPU, about 1–2 hours). It writes to its own folders.

**Stopping and resuming.** Steps 3 and 4 skip work that is already finished, so they can be stopped and restarted. `03b_check_warnings.R` is a diagnostic for convergence warnings and is not part of the main pipeline.

**Pipeline check.** `03_regression.R` starts with a check that its Fine-Gray code reproduces the C-index of the MSc thesis this study grew out of (within 0.01; the recorded run agrees within 0.0002). Running the check needs the thesis files `nhanes_imputed_stacked.csv` and `cv_fold_indices.csv`, which are in the thesis repository (`--thesis-dir <folder with them>`). Without them, the script prints the result recorded before any v2.0 model was fitted, kept in `checks/v2_03_pipeline_check.csv`, and carries on.

### Requirements

The published results were produced with the versions below.

- **R 4.6.2** with `survival` 3.8.12, `riskRegression` 2026.3.11, `prodlim` 2026.3.11, `mice` 3.19.0, `readr` 2.2.0 and `data.table` 1.18.6.1 ([`env/r-versions.txt`](env/r-versions.txt)). `pmsampsize` is optional (a cross-check in step 3c).
- **Python 3.12** with the pinned packages in [`requirements.txt`](requirements.txt); the full environment is in [`env/python-gpu-lock.txt`](env/python-gpu-lock.txt).
- **A GPU** for steps 4, 6a, 7a and 8b. These ran on an AMD Radeon RX 9070 with AMD's ROCm 7.2.1 build of torch 2.9.1 for Windows. On other hardware, install torch 2.9.1 for your platform from pytorch.org.

GPU arithmetic is not bit-for-bit reproducible across hardware or torch builds, even with fixed seeds. On other hardware, expect DeepHit results close to the published ones, not identical. The R steps use no GPU: step 5, rerun on Linux with other builds of the R packages, reproduced the published estimates and standard errors exactly (imputation 1).

All random seeds are fixed (2024, and the imputation or seed number for DeepHit).

## Relation to the MSc thesis

The study started as an MSc thesis (Machado Castro, 2026, Universitat Oberta de Catalunya and University of Barcelona; code at [doi:10.5281/zenodo.23483910](https://doi.org/10.5281/zenodo.23483910)). This repository is a separate, corrected analysis and does not depend on the thesis code. Rebuilding the data from the raw files showed four problems in the thesis data:

- the prior-cancer exclusion was never applied, so 3,620 adults with a previous cancer were included;
- glucose mixed fasting and non-fasting measurements;
- the alcohol variable changed meaning between cycles;
- a diastolic blood pressure of 0 mmHg was treated as a real value.

All four are corrected here.

## License

MIT

## Applying the models

`models/` holds the fitted models, for anyone who wants to compute risks for new people. They were developed to compare methods in NHANES and have not been validated elsewhere, so they are not for clinical use.

- Fine-Gray (linear and with splines) and cause-specific Cox, from step 10: coefficients pooled over the 10 imputations, the reference person, spline knots and baseline hazards. In R:

  ```r
  source("scripts/predict_models.R")
  risk <- predict_models(newdata)   # 5- and 10-year risk of cardiovascular and cancer death
  ```

- DeepHit (`deephit_final.pt` with its settings in `deephit_final.json`), from `04_deephit.py --part final`:

  ```
  python scripts/predict_deephit.py --input people.csv --output risks.csv
  ```

The input needs the 19 predictors, coded as described at the top of `scripts/predict_models.R`, with no missing values. The full Fine-Gray and cause-specific Cox models are also printed as Tables S19–S21 of the article.
