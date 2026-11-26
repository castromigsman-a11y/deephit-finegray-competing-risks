# step 7a - sensitivity analyses, deephit part (registered)
#
#   complete_case  only adults with no missing predictor (24,758 of 36,773).
#                  same outer folds as the main analysis, restricted to them;
#                  one fit per fold, seed 1
#   winsorised     continuous predictors clipped at the 0.1st and 99.9th
#                  percentiles of the training part of each fold; imputations
#                  1-10, seed = imputation number
#
# deephit is NOT tuned again: each outer fold uses the hyperparameters chosen
# for that fold in the main analysis (data/v2_04_deephit_km/best_params_foldK.json),
# so any change comes from the data, not from a different tuning result.
# the registered retry rule applies (non-finite loss -> seed + 100). fits that
# stop learning are flagged with the post-hoc 10% rule and listed in the report.
#
# usage (from the project folder; about 30 minutes on a gpu):
#   python scripts/07a_sensitivity_deephit.py
#   python scripts/07a_sensitivity_deephit.py --quick      smoke test
# then:
#   Rscript scripts/07b_sensitivity.R
#
# writes data/v2_07_sensitivity/deephit/{complete_case,winsorised}/pred_impXX.csv
# (columns SEQN, fold, deephit_{cv,cancer}_{60,120}) and v2_07a_report.txt

import argparse
import importlib.util
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("dh", os.path.join(HERE, "04_deephit.py"))
dh = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dh)

PREDICTORS = dh.CONT + dh.BIN + list(dh.CATS)
LOG = []

def say(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    LOG.append(msg)


def winsorise(train, test):
    """clip continuous predictors at the training part's 0.1st / 99.9th percentiles"""
    train, test = train.copy(), test.copy()
    for v in dh.CONT:
        lo, hi = train[v].quantile([0.001, 0.999])
        train[v] = train[v].clip(lo, hi)
        test[v] = test[v].clip(lo, hi)
    return train, test


def main():
    root = os.path.dirname(HERE)
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=root)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    max_epochs, patience, n_imps = dh.MAX_EPOCHS, dh.PATIENCE, dh.N_IMPS
    if args.quick:
        max_epochs, patience, n_imps = 3, 2, 1

    data_dir = os.path.join(args.root, "data")
    base = os.path.join(data_dir, "v2_07_sensitivity" + ("_QUICK" if args.quick else ""))
    os.makedirs(base, exist_ok=True)
    say("07a_sensitivity_deephit |", time.strftime("%Y-%m-%d %H:%M"), "| QUICK TEST" if args.quick else "")
    say("gpu:", dh.torch.cuda.get_device_name(0) if dh.torch.cuda.is_available() else "none (cpu)")

    params = {}
    for k in range(1, 6):
        with open(os.path.join(data_dir, "v2_04_deephit_km", f"best_params_fold{k}.json")) as f:
            p = json.load(f)
        params[k] = {x: p[x] for x in ["num_layers", "num_nodes", "dropout", "lr", "batch_size", "alpha", "sigma"]}

    folds = pd.read_csv(os.path.join(data_dir, "v2_cv_folds.csv"))
    stacked = pd.read_csv(os.path.join(data_dir, "nhanes_v2_imputed_stacked.csv"))
    pre = pd.read_csv(os.path.join(data_dir, "nhanes_v2_preimpute.csv"))
    cc = pre.dropna(subset=PREDICTORS).merge(folds, on="SEQN")
    for v in dh.BIN:
        cc[v] = cc[v].astype(int)
    say(f"complete cases: {len(cc):,} of {len(pre):,}")

    jobs = [("complete_case", 1, lambda: cc.copy(), 1)]
    for m in range(1, n_imps + 1):
        def get(m=m):
            d = stacked[stacked[".imp"] == m].merge(folds, on="SEQN")
            return d
        jobs.append(("winsorised", m, get, m))

    all_sd = []
    for name, m, getter, seed in jobs:
        out = os.path.join(base, "deephit", name)
        os.makedirs(out, exist_ok=True)
        path = os.path.join(out, f"pred_imp{m:02d}.csv")
        if os.path.exists(path):
            say(f"{name} imputation {m}: already done, skipped")
            r = pd.read_csv(path)
        else:
            t0 = time.time()
            d = getter()
            res = []
            for k in range(1, 6):
                tr, te = d[d.fold != k], d[d.fold == k]
                if name == "winsorised":
                    tr, te = winsorise(tr, te)
                lt = dh.make_labtrans(tr)
                sc = dh.Scaler().fit(dh.one_hot(tr))
                i_t, i_v = train_test_split(np.arange(len(tr)), test_size=dh.REFIT_VAL,
                                            stratify=tr.event.values, random_state=seed + k)
                a, b = tr.iloc[i_t], tr.iloc[i_v]
                model = None
                for attempt in range(3):
                    model, ep, vl = dh.train_deephit(sc.transform(dh.one_hot(a)), dh.labels(lt, a),
                                                     sc.transform(dh.one_hot(b)), dh.labels(lt, b),
                                                     params[k], lt.cuts, seed + 100 * attempt,
                                                     max_epochs, patience)
                    if model is not None:
                        break
                    say(f"   !! {name} imp {m} fold {k}: non-finite loss, retrying")
                rr = pd.DataFrame({"SEQN": te.SEQN.values, "fold": k})
                c = dh.cif_at(model, sc.transform(dh.one_hot(te)), lt.cuts) if model is not None else {}
                for col in ["deephit_cv_60", "deephit_cv_120", "deephit_cancer_60", "deephit_cancer_120"]:
                    rr[col] = c.get(col, np.nan)
                res.append(rr)
            r = pd.concat(res)
            r.to_csv(path, index=False)
            say(f"{name} imputation {m}: {(time.time() - t0) / 60:.1f} min")
        for k, g in r.groupby("fold"):
            all_sd.append({"analysis": name, "imp": m, "fold": k,
                           "sd_cv": g.deephit_cv_120.std(), "sd_ca": g.deephit_cancer_120.std()})

    sd = pd.DataFrame(all_sd)
    ref_cv, ref_ca = sd.sd_cv.median(), sd.sd_ca.median()
    bad = sd[(sd.sd_cv < 0.1 * ref_cv) | (sd.sd_ca < 0.1 * ref_ca)]
    say(f"\nfits that stopped learning (post-hoc 10% rule): {len(bad)} of {len(sd)}")
    if len(bad):
        say(bad.to_string(index=False))
    say("done |", time.strftime("%Y-%m-%d %H:%M"))
    with open(os.path.join(base, "v2_07a_report.txt"), "a") as f:
        f.write("\n".join(LOG) + "\n\n")


if __name__ == "__main__":
    main()
