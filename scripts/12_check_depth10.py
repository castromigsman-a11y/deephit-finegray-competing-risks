"""Post hoc check: the failed-fit rule of Table S22 applied to the DeepHit search with up to 10 layers (Table S23).

A fit fails to learn when the SD of its 10-year predicted risk in the test fold is below 10% of the
median SD over all fits of the main run, for either cause. Reads the out-of-fold predictions of the
main run (data/v2_04_deephit_km) and of the depth-10 run (data/v2_04_deephit_km_depth10), and prints
the number of failed fits in each and the depth chosen in each outer fold of the depth-10 search.
The seed set (imputation 1, seeds 1-10) is not read here; Table S22 covers it.
"""
import json
import os

import pandas as pd

DATA = "data"


def spread(folder):
    rows = []
    for m in range(1, 11):
        oof = pd.read_csv(os.path.join(DATA, folder, f"oof_imp{m:02d}.csv"))
        for k, g in oof.groupby("fold"):
            rows.append({"imp": m, "fold": int(k),
                         "sd_cv": g.deephit_cv_120.std(),
                         "sd_cancer": g.deephit_cancer_120.std()})
    return pd.DataFrame(rows)


main = spread("v2_04_deephit_km")
deep = spread("v2_04_deephit_km_depth10")
for name, d in [("main run (up to 6 layers)", main), ("depth-10 run", deep)]:
    d["ratio_cv"] = d.sd_cv / main.sd_cv.median()
    d["ratio_cancer"] = d.sd_cancer / main.sd_cancer.median()
    d["failed"] = (d.ratio_cv < 0.1) | (d.ratio_cancer < 0.1)
    low = d[["ratio_cv", "ratio_cancer"]].min().min()
    print(f"{name}: {int(d.failed.sum())} of {len(d)} fits failed; lowest ratio {low:.3f}")
    if d.failed.any():
        print(d[d.failed][["imp", "fold", "ratio_cv", "ratio_cancer"]].round(3).to_string(index=False))

for k in range(1, 6):
    with open(os.path.join(DATA, "v2_04_deephit_km_depth10", f"best_params_fold{k}.json")) as f:
        print(f"depth-10 search, outer fold {k}: {json.load(f)['num_layers']} layers")
