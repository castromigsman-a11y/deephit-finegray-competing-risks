# step 6a - temporal validation, deephit part (registered, h6)
#
# train on the 2005-2010 cycles, test on 2011-2014, scored at 5 years.
# deephit is tuned with the same nested scheme as the main analysis, but inside
# the training cycles only: an 80/20 split (stratified by event type) of the
# 2005-2010 adults, 60 optuna trials, score = mean 10-year ipcw brier (marginal
# kaplan-meier) for cv and cancer death. the chosen setting is then refitted on
# all 2005-2010 adults (10% held out for early stopping) for each imputation
# 1-10, seed = imputation number, and predicts the 2011-2014 adults.
#
# fits that stop learning are flagged with the same rule as the post-hoc check
# of the main analysis (sd of the test predictions below 10% of the median sd).
# the predictions are kept as they are (registered); if any fit is flagged, a
# second copy with only those fits refitted (seed + 100) is written to
# deephit_refit/, for the same post-hoc sensitivity analysis.
#
# usage (from the project folder; takes about 1 hour on a gpu):
#   python scripts/06a_temporal_deephit.py
#   python scripts/06a_temporal_deephit.py --quick     smoke test
# then:
#   Rscript scripts/06b_temporal.R
#
# writes into data/v2_06_temporal/:
#   deephit/tuning.csv, deephit/best_params.json
#   deephit/pred_imp01.csv ... pred_imp10.csv    SEQN + deephit_{cv,cancer}_{60,120}
#   deephit/fit_log.csv
#   deephit_refit/...                            only if a fit stopped learning
#   v2_06a_report.txt

import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import optuna
from sklearn.model_selection import train_test_split

# reuse the model code of step 4, so both analyses train deephit the same way
HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("dh", os.path.join(HERE, "04_deephit.py"))
dh = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dh)

TRAIN_CYCLES = ["2005-2006", "2007-2008", "2009-2010"]
TEST_CYCLES = ["2011-2012", "2013-2014"]

LOG = []

def say(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    LOG.append(msg)


def main():
    root = os.path.dirname(HERE)
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=root)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    n_trials, max_epochs, patience, n_imps = dh.N_TRIALS, dh.MAX_EPOCHS, dh.PATIENCE, dh.N_IMPS
    if args.quick:
        n_trials, max_epochs, patience, n_imps = 2, 3, 2, 2

    data_dir = os.path.join(args.root, "data")
    out = os.path.join(data_dir, "v2_06_temporal" + ("_QUICK" if args.quick else ""), "deephit")
    os.makedirs(out, exist_ok=True)

    say("06a_temporal_deephit |", time.strftime("%Y-%m-%d %H:%M"), "| QUICK TEST" if args.quick else "")
    say("gpu:", dh.torch.cuda.get_device_name(0) if dh.torch.cuda.is_available() else "none (cpu)")

    data = pd.read_csv(os.path.join(data_dir, "nhanes_v2_imputed_stacked.csv"))

    def split(m):
        d = data[data[".imp"] == m]
        tr = d[d.cycle.isin(TRAIN_CYCLES)].reset_index(drop=True)
        te = d[d.cycle.isin(TEST_CYCLES)].reset_index(drop=True)
        return tr, te

    tr1, te1 = split(1)
    say(f"train 2005-2010: {len(tr1):,} adults | test 2011-2014: {len(te1):,} adults")
    for c, n in dh.CAUSES.items():
        say(f"  {c}: {int((tr1.event == n).sum())} deaths in training (all follow-up), "
            f"{int(((te1.event == n) & (te1.followup_months <= 60)).sum())} within 5 y in test")

    # --- tuning, nested inside the training cycles (imputation 1) ---------------
    bp_path = os.path.join(out, "best_params.json")
    if os.path.exists(bp_path):
        say("\ntuning: already done, skipped")
    else:
        t0 = time.time()
        i_tr, i_va = train_test_split(np.arange(len(tr1)), test_size=dh.INNER_VAL,
                                      stratify=tr1.event.values, random_state=dh.SEED)
        in_tr, in_va = tr1.iloc[i_tr], tr1.iloc[i_va]
        lt = dh.make_labtrans(in_tr)
        sc = dh.Scaler().fit(dh.one_hot(in_tr))
        Xit, yit = sc.transform(dh.one_hot(in_tr)), dh.labels(lt, in_tr)
        Xiv, yiv = sc.transform(dh.one_hot(in_va)), dh.labels(lt, in_va)
        t_va, e_va = in_va.followup_months.values, in_va.event.values
        km = np.zeros(len(in_va))   # marginal kaplan-meier weights

        def objective(trial):
            p = {
                "num_layers": trial.suggest_int("num_layers", 1, 6),
                "num_nodes": trial.suggest_categorical("num_nodes", [16, 32, 64, 128, 256]),
                "dropout": trial.suggest_float("dropout", 0.0, 0.7),
                "lr": trial.suggest_float("lr", 1e-4, 5e-2, log=True),
                "batch_size": trial.suggest_categorical("batch_size", [128, 256, 512, 1024]),
                "alpha": trial.suggest_float("alpha", 0.0, 1.0),
                "sigma": trial.suggest_float("sigma", 0.05, 2.0, log=True),
            }
            model, ep, vl = dh.train_deephit(Xit, yit, Xiv, yiv, p, lt.cuts,
                                             dh.SEED + trial.number, max_epochs, patience)
            trial.set_user_attr("epochs", ep)
            if model is None:
                return float("inf")
            c = dh.cif_at(model, Xiv, lt.cuts, times=(120,))
            score = np.mean([dh.ipcw_brier(c[f"deephit_{cn}_120"], t_va, e_va, km, ci, 120)
                             for cn, ci in dh.CAUSES.items()])
            return score if np.isfinite(score) else float("inf")

        study = optuna.create_study(direction="minimize",
                                    sampler=optuna.samplers.TPESampler(seed=dh.SEED))
        study.optimize(objective, n_trials=n_trials)
        study.trials_dataframe().to_csv(os.path.join(out, "tuning.csv"), index=False)
        if not np.isfinite(study.best_value):
            sys.exit("every tuning trial failed, stopping")
        with open(bp_path, "w") as f:
            json.dump({**study.best_params, "score": study.best_value,
                       "epochs": study.best_trial.user_attrs.get("epochs")}, f, indent=2)
        say(f"\ntuning: best 10-y ipcw brier {study.best_value:.5f} | "
            f"{(time.time() - t0) / 60:.1f} min")
        say("   " + json.dumps(study.best_params))

    with open(bp_path) as f:
        bp = json.load(f)
    params = {k: bp[k] for k in ["num_layers", "num_nodes", "dropout", "lr", "batch_size", "alpha", "sigma"]}

    # --- fits: imputations 1-10, seed = imputation number --------------------------
    def fit_predict(tr, te, seed, split_seed):
        lt = dh.make_labtrans(tr)
        sc = dh.Scaler().fit(dh.one_hot(tr))
        i_t, i_v = train_test_split(np.arange(len(tr)), test_size=dh.REFIT_VAL,
                                    stratify=tr.event.values, random_state=split_seed)
        a, b = tr.iloc[i_t], tr.iloc[i_v]
        model, ep, vl = dh.train_deephit(sc.transform(dh.one_hot(a)), dh.labels(lt, a),
                                         sc.transform(dh.one_hot(b)), dh.labels(lt, b),
                                         params, lt.cuts, seed, max_epochs, patience)
        if model is None:
            return None, ep, vl
        return dh.cif_at(model, sc.transform(dh.one_hot(te)), lt.cuts), ep, vl

    say(f"\nfits: imputations 1-{n_imps}")
    log, preds = [], {}
    for m in range(1, n_imps + 1):
        path = os.path.join(out, f"pred_imp{m:02d}.csv")
        tr, te = split(m)
        if os.path.exists(path):
            preds[m] = pd.read_csv(path)
            say(f"imputation {m}: already done, skipped")
            continue
        t0 = time.time()
        res, used = None, None
        for attempt in range(3):          # registered rule: non-finite loss -> next seed
            s = m + 100 * attempt
            res, ep, vl = fit_predict(tr, te, s, dh.SEED + m)
            log.append({"imp": m, "seed_used": s, "epochs": ep, "best_val_loss": vl, "ok": res is not None})
            if res is not None:
                used = s
                break
        r = pd.DataFrame({"SEQN": te.SEQN.values})
        for col in ["deephit_cv_60", "deephit_cv_120", "deephit_cancer_60", "deephit_cancer_120"]:
            r[col] = res[col] if res is not None else np.nan
        r.to_csv(path, index=False)
        preds[m] = r
        say(f"imputation {m}: seed {used}, {ep} epochs, {(time.time() - t0) / 60:.1f} min")
    if log:
        old = os.path.join(out, "fit_log.csv")
        prev = pd.read_csv(old) if os.path.exists(old) else pd.DataFrame()
        pd.concat([prev, pd.DataFrame(log)]).to_csv(old, index=False)

    # --- flag fits that stopped learning (post-hoc rule) ----------------------------
    sds = pd.DataFrame([{"imp": m, "sd_cv": p.deephit_cv_60.std(), "sd_ca": p.deephit_cancer_60.std()}
                        for m, p in preds.items()])
    ref_cv, ref_ca = sds.sd_cv.median(), sds.sd_ca.median()
    bad = sds[(sds.sd_cv < 0.1 * ref_cv) | (sds.sd_ca < 0.1 * ref_ca)]
    say(f"\nfits that stopped learning: {len(bad)} of {len(sds)}")
    if len(bad):
        dst = os.path.join(os.path.dirname(out), "deephit_refit")
        os.makedirs(dst, exist_ok=True)
        for m, p in preds.items():
            p.to_csv(os.path.join(dst, f"pred_imp{m:02d}.csv"), index=False)
        for m in bad.imp:
            tr, te = split(int(m))
            for attempt in range(1, 4):
                res, ep, vl = fit_predict(tr, te, int(m) + 100 * attempt, dh.SEED + int(m))
                ok = res is not None and not (np.std(res["deephit_cv_60"], ddof=1) < 0.1 * ref_cv or
                                              np.std(res["deephit_cancer_60"], ddof=1) < 0.1 * ref_ca)
                say(f"  imputation {int(m)}: seed {int(m) + 100 * attempt} -> "
                    f"{'ok' if ok else 'still degenerate'}")
                if ok:
                    r = pd.DataFrame({"SEQN": te.SEQN.values, **res})
                    r.to_csv(os.path.join(dst, f"pred_imp{int(m):02d}.csv"), index=False)
                    break
        say(f"refitted copy written to {dst}")

    say("done |", time.strftime("%Y-%m-%d %H:%M"))
    with open(os.path.join(os.path.dirname(out), "v2_06a_report.txt"), "a") as f:
        f.write("\n".join(LOG) + "\n\n")


if __name__ == "__main__":
    main()
