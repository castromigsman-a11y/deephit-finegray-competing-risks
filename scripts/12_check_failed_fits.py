"""Post hoc check: the failed-fit rule of Table S22 applied to every DeepHit run.

A fit fails to learn when the SD of its 10-year predicted risk in the test set is below 10% of the
median SD over all fits of the same run, for either cause (as in 04 --part refit_degenerate). Reads the saved predictions of:
  - the main run (marginal Kaplan-Meier weights): imputations 1-10 and seeds 1-10, 95 distinct fits
  - the registered run (cycle-stratified weights): the same design, 95 distinct fits
  - the search with up to 10 layers (Table S23): imputations 1-10, 50 fits
  - temporal validation: imputations 1-10, 10 fits
  - the sensitivity analyses: winsorised predictors (imputations 1-10, 50 fits) and complete cases (5 fits),
    with one median over the 55 fits, as in 07a_sensitivity_deephit.py
Prints the number of failed fits and the lowest ratio in each run, the seed, fold and imputation of
every failed fit, and the depth chosen in each outer fold of the depth-10 search.
Imputation 1 with seed 1 is in both sets of a run: it enters the median twice, as in Table S22, but is
counted once.
"""
import glob
import json
import os

import pandas as pd

DATA = "data"
CV, CANCER = "deephit_cv_120", "deephit_cancer_120"


def spread(patterns, seeds=None):
    """prediction spread of every distinct fit in a run, relative to the median of the run"""
    if isinstance(patterns, str):
        patterns = [patterns]
    files = [(f, "imputation") for p in patterns for f in sorted(glob.glob(os.path.join(DATA, p)))]
    if seeds:
        files += [(f, "seed") for f in sorted(glob.glob(os.path.join(DATA, seeds)))]
    rows = []
    for path, kind in files:
        d = pd.read_csv(path)
        number = int(os.path.basename(path)[-6:-4])
        folds = d.groupby("fold") if "fold" in d else [(0, d)]
        for k, g in folds:
            rows.append({"set": kind, "imputation": number if kind == "imputation" else 1, "seed": number, "fold": int(k),
                         "sd_cv": g[CV].std(), "sd_cancer": g[CANCER].std()})
    s = pd.DataFrame(rows)
    s["ratio_cv"] = s.sd_cv / s.sd_cv.median()
    s["ratio_cancer"] = s.sd_cancer / s.sd_cancer.median()
    # one row per distinct fit: drop the seed-set copy of imputation 1, seed 1
    return s[~((s.set == "seed") & (s.seed == 1))].reset_index(drop=True)


RUNS = [
    ("main run", "v2_04_deephit_km/oof_imp*.csv", "v2_04_deephit_km/seeds/oof_seed*.csv", 95),
    ("registered run", "v2_04_deephit/oof_imp*.csv", "v2_04_deephit/seeds/oof_seed*.csv", 95),
    ("up to 10 layers", "v2_04_deephit_km_depth10/oof_imp*.csv", None, 50),
    ("temporal validation", "v2_06_temporal/deephit/pred_imp*.csv", None, 10),
    ("sensitivity analyses (winsorised, complete cases)",
     ["v2_07_sensitivity/deephit/winsorised/pred_imp*.csv", "v2_07_sensitivity/deephit/complete_case/pred_imp*.csv"],
     None, 55),
]
for name, imps, seeds, expected in RUNS:
    s = spread(imps, seeds)
    assert len(s) == expected, f"{name}: {len(s)} fits found, {expected} expected"
    failed = s[(s.ratio_cv < 0.1) | (s.ratio_cancer < 0.1)]
    ok = s.drop(failed.index)
    print(f"{name}: {len(failed)} of {len(s)} fits failed; lowest ratio of the others "
          f"{ok[['ratio_cv', 'ratio_cancer']].min().min():.2f}")
    if len(failed):
        print(failed[["imputation", "seed", "fold", "ratio_cv", "ratio_cancer"]].round(3).to_string(index=False))

for k in range(1, 6):
    with open(os.path.join(DATA, "v2_04_deephit_km_depth10", f"best_params_fold{k}.json")) as f:
        print(f"depth-10 search, outer fold {k}: {json.load(f)['num_layers']} layers")
