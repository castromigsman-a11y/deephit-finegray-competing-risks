# step 4 - deephit with nested tuning, imputations 1-10 and 10 seeds
#
# what changed from part 5 of the thesis, all as registered:
#   - tuning is NESTED: inside each outer training fold, an 80/20 split
#     (stratified by event type). the outer test fold is never used for
#     tuning or early stopping. part 5 tuned on fold 1 and then also tested on it
#   - the tuning score is the mean of the 10-year IPCW brier scores for cv and
#     cancer death on the inner validation part (part 5 used cv c-index only)
#   - categoricals are one-hot (all levels). part 5 used LabelEncoder, which
#     gives the categories an arbitrary order the network treats as a scale
#   - the time grid (100 equidistant cuts) and the scaling are fitted on the
#     training part only
#   - wider search ranges, 60 trials per outer fold
#   - primary run: imputations 1-10, seed = imputation number, using the
#     hyperparameters tuned on imputation 1 for that fold
#   - training-noise run: imputation 1, seeds 1-10
#   - a run whose loss goes non-finite is redone with the next seed (+100),
#     and every retry is logged
#
# usage (from the project folder; v2_03_regression.R must have run first,
# because the folds come from data/v2_cv_folds.csv):
#   python scripts/04_deephit.py                 everything (tune, primary, seeds)
#   python scripts/04_deephit.py --cens cycle    the registered cycle-stratified tuning score
#                                                (writes to data/v2_04_deephit instead of v2_04_deephit_km)
#   python scripts/04_deephit.py --part tune     only the tuning
#   python scripts/04_deephit.py --part primary  only the 50 primary fits (needs tuning done)
#   python scripts/04_deephit.py --part seeds    only the 50 seed fits (needs tuning done)
#   python scripts/04_deephit.py --quick         tiny smoke test (2 trials, 3 epochs, 1 imputation)
#   python scripts/04_deephit.py --part refit_degenerate
#       post-hoc sensitivity analysis (not registered). finds fits that stopped
#       learning (the sd of their predictions in the test fold is below 10% of the
#       median sd over all fits, for either cause), refits only those with seed
#       + 100 (up to 3 tries) and writes a full copy of the predictions with those
#       folds replaced to <out>_refit/. the original files are not touched.
#   python scripts/04_deephit.py --max-layers 10 --part tune
#   python scripts/04_deephit.py --max-layers 10 --part primary
#       post-hoc sensitivity analysis (not registered; reviewer question about the
#       search space): the same tuning and primary fits with network depth allowed up
#       to 10 layers instead of 6. writes to data/v2_04_deephit_km_depth10/, so the
#       registered results are not touched. then evaluate with
#       Rscript scripts/05_evaluate.R --dh-dir data/v2_04_deephit_km_depth10 --out v2_05_evaluation_km_depth10
#   python scripts/04_deephit.py --part final
#       post-hoc (not registered), for sharing the model: tunes (60 trials) and
#       fits one network on all of imputation 1, and writes models/deephit_final.pt
#       (weights) and models/deephit_final.json (settings, scaling, time grid).
#       apply it with scripts/predict_deephit.py. about 45 min on a gpu.
# finished folds / imputations / seeds are skipped on a rerun, so it can be
# stopped and started again.
#
# writes into data/v2_04_deephit_km/ (or data/v2_04_deephit/ with --cens cycle):
#   tuning_fold1.csv ... tuning_fold5.csv     every optuna trial
#   best_params_fold1.json ...                chosen hyperparameters per fold
#   oof_imp01.csv ... oof_imp10.csv           out-of-fold cifs, same columns as v2_03
#   seeds/oof_seed01.csv ... oof_seed10.csv   imputation 1, one file per seed
#   fit_log.csv                               epochs, best val loss, retries per fit
#   v2_04_report.txt

import argparse
import json
import os
import random
import shutil
import sys
import tempfile
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torchtuples as tt
import optuna
from pycox.models import DeepHit
from pycox.preprocessing.label_transforms import LabTransDiscreteTime
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

# --- settings (registered values) -------------------------------------------
N_TRIALS      = 60
MAX_EPOCHS    = 300
PATIENCE      = 20
NUM_DURATIONS = 100
INNER_VAL     = 0.20     # inner split for tuning
REFIT_VAL     = 0.10     # early-stopping split when refitting on the outer training part
SEED          = 2024
TIMES         = (60, 120)
CAUSES        = {"cv": 1, "cancer": 2}
N_IMPS        = 10
N_SEEDS       = 10

CONT = ["age", "poverty_ratio", "bmi", "systolic_bp", "diastolic_bp", "hba1c",
        "total_cholesterol", "hdl_cholesterol", "serum_creatinine", "serum_glucose"]
BIN  = ["sex", "alcohol_past_year", "hypertension", "chd", "stroke"]
CATS = {
    "race_ethnicity": ["NH White", "Mexican American", "Other Hispanic", "NH Black", "Other/Multi"],
    "education": ["College+", "Some college", "High school/GED", "Less than HS"],
    "smoking_status": ["Never", "Former", "Current"],
    "diabetes": ["No", "Borderline", "Yes"],
}

LOG = []

def say(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    LOG.append(msg)


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# --- features -----------------------------------------------------------------
def one_hot(df):
    """binary as 0/1, every categorical level its own column, continuous raw.
    scaling happens later, with training-part statistics only"""
    out = df[CONT + BIN].astype("float32").copy()
    for var, levels in CATS.items():
        for lev in levels:
            out[f"{var}={lev}"] = (df[var] == lev).astype("float32")
    return out


class Scaler:
    """standardise the continuous columns with training means and sds"""
    def fit(self, X):
        self.mu = X[CONT].mean()
        self.sd = X[CONT].std().replace(0, 1)
        return self

    def transform(self, X):
        X = X.copy()
        X[CONT] = (X[CONT] - self.mu) / self.sd
        return X.values.astype("float32")


# --- labels: discrete time grid from the training part --------------------------
class LabTransform(LabTransDiscreteTime):
    """pycox's competing-risks label transform: keeps the cause code (1, 2, 3)
    instead of collapsing it to event yes/no"""
    def transform(self, durations, events):
        durations, is_event = super().transform(durations, events > 0)
        events = events.copy()
        events[is_event == 0] = 0
        return durations, events.astype("int64")


def make_labtrans(train):
    lt = LabTransform(NUM_DURATIONS)
    lt.fit(train.followup_months.values.astype("float32"), train.event.values.astype("int64"))
    return lt


def labels(lt, d):
    return lt.transform(d.followup_months.values.astype("float32"), d.event.values.astype("int64"))


# --- network --------------------------------------------------------------------
class Reshape3D(torch.nn.Module):
    def __init__(self, k, t):
        super().__init__()
        self.k, self.t = k, t

    def forward(self, x):
        return x.view(-1, self.k, self.t)


def build_net(n_in, p, n_dur):
    layers, prev = [], n_in
    for _ in range(p["num_layers"]):
        layers += [torch.nn.Linear(prev, p["num_nodes"]), torch.nn.BatchNorm1d(p["num_nodes"]),
                   torch.nn.ReLU(), torch.nn.Dropout(p["dropout"])]
        prev = p["num_nodes"]
    layers += [torch.nn.Linear(prev, 3 * n_dur), Reshape3D(3, n_dur)]
    return torch.nn.Sequential(*layers)


def drop_lonely_row(X, y, bs, seed):
    """batchnorm can't handle a last batch of size 1, so drop one random row if needed"""
    if len(X) % bs == 1:
        i = np.random.RandomState(seed).randint(len(X))
        keep = np.ones(len(X), bool)
        keep[i] = False
        return X[keep], (y[0][keep], y[1][keep])
    return X, y


def train_deephit(Xtr, ytr, Xva, yva, p, cuts, seed, max_epochs, patience):
    """one deephit fit with early stopping on the validation loss.
    returns (model, epochs, best_val_loss), or (None, ...) if the loss went non-finite"""
    set_seed(seed)
    Xtr, ytr = drop_lonely_row(Xtr, ytr, p["batch_size"], seed)
    net = build_net(Xtr.shape[1], p, len(cuts))
    model = DeepHit(net, tt.optim.Adam, alpha=p["alpha"], sigma=p["sigma"], duration_index=cuts)
    model.optimizer.set_lr(p["lr"])
    # early stopping saves the best weights to a file; keep those out of the project folder
    tmp = tempfile.mkdtemp()
    try:
        es = tt.callbacks.EarlyStopping(patience=patience, file_path=os.path.join(tmp, "best.pt"))
        log = model.fit(Xtr, ytr, batch_size=p["batch_size"], epochs=max_epochs,
                        callbacks=[es], val_data=(Xva, yva), verbose=False)
        val = log.to_pandas()["val_loss"]
    except Exception:
        return None, 0, np.nan
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if not np.all(np.isfinite(val.values)):
        return None, len(val), np.nan
    return model, len(val), float(val.min())


def cif_at(model, X, cuts, times=TIMES):
    """cif for causes 1 and 2 at each horizon: value at the last grid point <= t"""
    cif = model.predict_cif(X)          # shape (3 causes, n_grid, n)
    out = {}
    for cn, c in CAUSES.items():
        for t in times:
            j = max(np.searchsorted(cuts, t, side="right") - 1, 0)
            out[f"deephit_{cn}_{t}"] = cif[c - 1, j, :]
    return out


# --- ipcw brier for the tuning score --------------------------------------------
def _km(times, ind):
    """kaplan-meier for 'ind' events. returns jump times and survival after each"""
    ut = np.unique(times[ind == 1])
    if len(ut) == 0:
        return ut, ut
    srt = np.sort(times)
    at_risk = len(times) - np.searchsorted(srt, ut, side="left")
    d = np.array([np.sum((times == u) & (ind == 1)) for u in ut])
    return ut, np.cumprod(1 - d / at_risk)


def _surv(ut, S, t, strictly_before=False):
    i = np.searchsorted(ut, t, side="left" if strictly_before else "right") - 1
    return np.where(i >= 0, S[np.clip(i, 0, None)] if len(S) else 1.0, 1.0)


def ipcw_brier(pred, time_, event, cycle, cause, t):
    """brier score for one cause at time t. deaths from the other causes before t
    count as non-events (they stay in, outcome 0). censored before t get weight 0;
    everyone else is weighted by 1 / censoring survival (kaplan-meier). 'cycle' gives
    the strata of that kaplan-meier; pass one value for everyone for the marginal
    version. NOTE: stratifying by nhanes cycle breaks at 10 years, because cycles from
    2011 on are never followed that long (censoring survival 0 at the horizon), so
    their survivors drop out of the score. the weights then sum to ~47% of n at
    10 years. that is why the default here is the marginal kaplan-meier."""
    w = np.zeros(len(time_))
    for c in np.unique(cycle):
        m = cycle == c
        ut, S = _km(time_[m], (event[m] == 0).astype(int))
        G_tminus = _surv(ut, S, time_[m], strictly_before=True)
        G_t = _surv(ut, S, np.array([t]))[0]
        wm = np.zeros(m.sum())
        died = (time_[m] <= t) & (event[m] != 0)
        alive = time_[m] > t
        wm[died] = 1 / np.clip(G_tminus[died], 1e-12, None)
        wm[alive] = 1 / max(G_t, 1e-12)
        w[m] = wm
    y = ((time_ <= t) & (event == cause)).astype(float)
    return float(np.mean(w * (y - pred) ** 2))


# --- main ------------------------------------------------------------------------
def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["all", "tune", "primary", "seeds", "refit_degenerate", "final"],
                    default="all")
    ap.add_argument("--root", default=root)
    ap.add_argument("--quick", action="store_true", help="smoke test only")
    ap.add_argument("--max-layers", type=int, default=6,
                    help="largest network depth in the tuning search (registered: 6). any other "
                         "value is a post-hoc sensitivity analysis and writes to <out>_depth<N>")
    ap.add_argument("--cens", choices=["km", "cycle"], default="km",
                    help="censoring weights in the tuning score: km (default, marginal "
                         "kaplan-meier) or cycle (the registered cycle-stratified version)")
    args = ap.parse_args()

    global N_TRIALS, MAX_EPOCHS, PATIENCE, N_IMPS, N_SEEDS
    v2 = os.path.join(args.root, "data")
    # km run and the registered cycle run go to different folders, so neither overwrites the other
    name = "v2_04_deephit_km" if args.cens == "km" else "v2_04_deephit"
    if args.max_layers != 6:
        if args.part not in ("tune", "primary"):
            sys.exit("--max-layers is only for --part tune and --part primary (the depth sensitivity analysis)")
        name += f"_depth{args.max_layers}"
    out = os.path.join(v2, name + "_QUICK" if args.quick else name)
    if args.quick:
        N_TRIALS, MAX_EPOCHS, PATIENCE, N_IMPS, N_SEEDS = 2, 3, 2, 1, 2
    os.makedirs(os.path.join(out, "seeds"), exist_ok=True)

    say("v2_04_deephit |", time.strftime("%Y-%m-%d %H:%M"), "| part:", args.part,
        "| censoring weights:", args.cens,
        f"| max layers: {args.max_layers}" + (" (POST-HOC SENSITIVITY)" if args.max_layers != 6 else ""),
        "| QUICK TEST" if args.quick else "")
    say("torch", torch.__version__, "| gpu:",
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (cpu)")

    data = pd.read_csv(os.path.join(v2, "nhanes_v2_imputed_stacked.csv"))
    folds = pd.read_csv(os.path.join(v2, "v2_cv_folds.csv"))
    say(f"data: {data['.imp'].nunique()} imputations x {len(folds):,} adults")

    def get_imp(m):
        d = data[data[".imp"] == m].reset_index(drop=True)
        if not np.array_equal(d.SEQN.values, folds.SEQN.values):
            sys.exit("row order differs from v2_cv_folds.csv; rerun v2_03 on the same data")
        d["fold"] = folds.fold.values
        return d

    fit_log_path = os.path.join(out, "fit_log.csv")
    fit_log = pd.read_csv(fit_log_path).to_dict("records") if os.path.exists(fit_log_path) else []

    def fit_with_retries(Xtr, ytr, Xva, yva, p, cuts, seed, tag):
        """registered rule: non-finite loss -> rerun with the next seed"""
        for attempt in range(3):
            s = seed + 100 * attempt
            model, ep, vl = train_deephit(Xtr, ytr, Xva, yva, p, cuts, s, MAX_EPOCHS, PATIENCE)
            fit_log.append({**tag, "seed_used": s, "attempt": attempt + 1, "epochs": ep,
                            "best_val_loss": vl, "ok": model is not None})
            if model is not None:
                return model
            say(f"    !! non-finite loss ({tag}), retrying with seed {s + 100}")
        return None

    def prepared(train, test, val_frac, split_seed):
        """scaler + time grid from the training part; stratified early-stopping split"""
        lt = make_labtrans(train)
        sc = Scaler().fit(one_hot(train))
        tr_i, va_i = train_test_split(np.arange(len(train)), test_size=val_frac,
                                      stratify=train.event.values, random_state=split_seed)
        tr, va = train.iloc[tr_i], train.iloc[va_i]
        return (sc.transform(one_hot(tr)), labels(lt, tr),
                sc.transform(one_hot(va)), labels(lt, va),
                sc.transform(one_hot(test)), lt.cuts)

    # --- tuning: nested, on imputation 1 ----------------------------------------
    if args.part in ("all", "tune"):
        say(f"\n--- tuning: {N_TRIALS} trials per outer fold, imputation 1 ---")
        d1 = get_imp(1)
        for k in range(1, 6):
            bp_path = os.path.join(out, f"best_params_fold{k}.json")
            if os.path.exists(bp_path):
                say(f"fold {k}: already tuned, skipped")
                continue
            t0 = time.time()
            outer_tr = d1[d1.fold != k].reset_index(drop=True)
            # inner split: tuning never sees the outer test fold
            in_tr_i, in_va_i = train_test_split(np.arange(len(outer_tr)), test_size=INNER_VAL,
                                                stratify=outer_tr.event.values, random_state=SEED + k)
            in_tr, in_va = outer_tr.iloc[in_tr_i], outer_tr.iloc[in_va_i]
            lt = make_labtrans(in_tr)
            sc = Scaler().fit(one_hot(in_tr))
            Xit, yit = sc.transform(one_hot(in_tr)), labels(lt, in_tr)
            Xiv, yiv = sc.transform(one_hot(in_va)), labels(lt, in_va)
            t_va, e_va = in_va.followup_months.values, in_va.event.values
            c_va = in_va.cycle.values if args.cens == "cycle" else np.zeros(len(in_va))

            def objective(trial):
                p = {
                    "num_layers": trial.suggest_int("num_layers", 1, args.max_layers),
                    "num_nodes": trial.suggest_categorical("num_nodes", [16, 32, 64, 128, 256]),
                    "dropout": trial.suggest_float("dropout", 0.0, 0.7),
                    "lr": trial.suggest_float("lr", 1e-4, 5e-2, log=True),
                    "batch_size": trial.suggest_categorical("batch_size", [128, 256, 512, 1024]),
                    "alpha": trial.suggest_float("alpha", 0.0, 1.0),
                    "sigma": trial.suggest_float("sigma", 0.05, 2.0, log=True),
                }
                model, ep, vl = train_deephit(Xit, yit, Xiv, yiv, p, lt.cuts,
                                              SEED + trial.number, MAX_EPOCHS, PATIENCE)
                trial.set_user_attr("epochs", ep)
                if model is None:
                    return float("inf")
                c = cif_at(model, Xiv, lt.cuts, times=(120,))
                score = np.mean([ipcw_brier(c[f"deephit_{cn}_120"], t_va, e_va, c_va, ci, 120)
                                 for cn, ci in CAUSES.items()])
                return score if np.isfinite(score) else float("inf")

            study = optuna.create_study(direction="minimize",
                                        sampler=optuna.samplers.TPESampler(seed=SEED + k))
            study.optimize(objective, n_trials=N_TRIALS)
            study.trials_dataframe().to_csv(os.path.join(out, f"tuning_fold{k}.csv"), index=False)
            if not np.isfinite(study.best_value):
                sys.exit(f"fold {k}: every trial failed, stopping")
            with open(bp_path, "w") as f:
                json.dump({**study.best_params, "score": study.best_value,
                           "epochs": study.best_trial.user_attrs.get("epochs")}, f, indent=2)
            n_fail = sum(1 for t in study.trials if not np.isfinite(t.value))
            say(f"fold {k}: best 10-y ipcw brier (mean of 2 causes) {study.best_value:.5f} | "
                f"{n_fail} failed trials | {(time.time() - t0) / 60:.1f} min")
            say("   " + json.dumps(study.best_params))

    def load_bp(k):
        with open(os.path.join(out, f"best_params_fold{k}.json")) as f:
            p = json.load(f)
        return {key: p[key] for key in ["num_layers", "num_nodes", "dropout", "lr",
                                        "batch_size", "alpha", "sigma"]}

    def run_one(d, seed, tag):
        """refit on each outer training fold with that fold's params, predict its test fold"""
        res = []
        for k in range(1, 6):
            tr, te = d[d.fold != k], d[d.fold == k]
            Xt, yt, Xv, yv, Xte, cuts = prepared(tr, te, REFIT_VAL, seed + k)
            model = fit_with_retries(Xt, yt, Xv, yv, load_bp(k), cuts, seed, {**tag, "fold": k})
            r = pd.DataFrame({"SEQN": te.SEQN.values, "fold": k})
            if model is None:
                for cn in CAUSES:
                    for t in TIMES:
                        r[f"deephit_{cn}_{t}"] = np.nan
            else:
                for col, v in cif_at(model, Xte, cuts).items():
                    r[col] = v
            res.append(r)
        res = pd.concat(res).set_index("SEQN").loc[d.SEQN].reset_index()
        pd.DataFrame(fit_log).to_csv(fit_log_path, index=False)
        return res

    # --- primary: imputations 1-10, seed = imputation number --------------------
    if args.part in ("all", "primary"):
        say(f"\n--- primary fits: imputations 1-{N_IMPS} x 5 folds ---")
        for m in range(1, N_IMPS + 1):
            path = os.path.join(out, f"oof_imp{m:02d}.csv")
            if os.path.exists(path):
                say(f"imputation {m}: already done, skipped")
                continue
            t0 = time.time()
            r = run_one(get_imp(m), seed=m, tag={"run": "primary", "imp": m})
            r.insert(1, "imp", m)
            r.to_csv(path, index=False)
            say(f"imputation {m}: {(time.time() - t0) / 60:.1f} min")

    # --- training noise: imputation 1, seeds 1-10 --------------------------------
    if args.part in ("all", "seeds"):
        say(f"\n--- seed fits: imputation 1, seeds 1-{N_SEEDS} x 5 folds ---")
        d1 = get_imp(1)
        for s in range(1, N_SEEDS + 1):
            path = os.path.join(out, "seeds", f"oof_seed{s:02d}.csv")
            if os.path.exists(path):
                say(f"seed {s}: already done, skipped")
                continue
            t0 = time.time()
            r = run_one(d1, seed=s, tag={"run": "seeds", "imp": 1, "seed": s})
            r.insert(1, "seed", s)
            r.to_csv(path, index=False)
            say(f"seed {s}: {(time.time() - t0) / 60:.1f} min")


    # --- post-hoc: refit fits that stopped learning --------------------------------
    if args.part == "refit_degenerate":
        dst = out + "_refit"
        os.makedirs(os.path.join(dst, "seeds"), exist_ok=True)
        jobs = []  # (relative file, seed used, imputation)
        for m in range(1, N_IMPS + 1):
            jobs.append((f"oof_imp{m:02d}.csv", m, m))
        for sd in range(1, N_SEEDS + 1):
            jobs.append((os.path.join("seeds", f"oof_seed{sd:02d}.csv"), sd, 1))
        frames = {rel: pd.read_csv(os.path.join(out, rel)) for rel, _, _ in jobs}
        spread = []
        for rel, sd, m in jobs:
            for k, g in frames[rel].groupby("fold"):
                spread.append({"file": rel, "seed": sd, "imp": m, "fold": k,
                               "sd_cv": g.deephit_cv_120.std(), "sd_cancer": g.deephit_cancer_120.std()})
        spread = pd.DataFrame(spread)
        ref_cv, ref_ca = spread.sd_cv.median(), spread.sd_cancer.median()
        def degenerate(sd_cv, sd_ca):
            return sd_cv < 0.1 * ref_cv or sd_ca < 0.1 * ref_ca
        bad = spread[[degenerate(a, b) for a, b in zip(spread.sd_cv, spread.sd_cancer)]]
        say(f"\n--- post-hoc refit of degenerate fits ---")
        say(f"median prediction sd per fit: cv {ref_cv:.4f}, cancer {ref_ca:.4f}; "
            f"threshold 10% of that")
        say(f"degenerate fits: {len(bad)} of {len(spread)}")
        log = []
        for _, b in bad.iterrows():
            d = get_imp(int(b.imp))
            k = int(b.fold)
            tr, te = d[d.fold != k], d[d.fold == k]
            # same early-stopping split as the original fit, only the training seed changes
            Xt, yt, Xv, yv, Xte, cuts = prepared(tr, te, REFIT_VAL, int(b.seed) + k)
            new = None
            for attempt in range(1, 4):
                s_new = int(b.seed) + 100 * attempt
                model, ep, vl = train_deephit(Xt, yt, Xv, yv, load_bp(k), cuts, s_new, MAX_EPOCHS, PATIENCE)
                if model is None:
                    continue
                c = cif_at(model, Xte, cuts)
                ok = not degenerate(np.std(c["deephit_cv_120"], ddof=1), np.std(c["deephit_cancer_120"], ddof=1))
                log.append({"file": b.file, "fold": k, "old_sd_cv": b.sd_cv, "seed_tried": s_new,
                            "epochs": ep, "best_val_loss": vl, "ok": ok})
                say(f"  {b.file} fold {k}: seed {s_new} -> {ep} epochs, val loss {vl:.4f}, "
                    f"{'ok' if ok else 'still degenerate'}")
                if ok:
                    new = c
                    break
            if new is not None:
                f = frames[b.file]
                rows = (f.fold == k).values
                order = f.loc[rows, "SEQN"].values
                pos = pd.Series(np.arange(len(te)), index=te.SEQN.values).loc[order].values
                for col, v in new.items():
                    f.loc[rows, col] = v[pos]
        for rel, f in frames.items():
            f.to_csv(os.path.join(dst, rel), index=False)
        pd.DataFrame(log).to_csv(os.path.join(dst, "refit_log.csv"), index=False)
        say(f"wrote all prediction files to {dst} (degenerate folds replaced where a refit worked)")

    # --- post-hoc: one final model on the full cohort, to share (tripod+ai item 22) --
    if args.part == "final":
        # the cross-validated fits are what the article evaluates; this network is
        # what someone else can apply. it is built the same way as one outer fold:
        # optuna on an 80/20 split of the whole of imputation 1 (same search space
        # and score), then a refit on all of imputation 1 with 10% for early
        # stopping. a fit that stops learning (prediction sd below 10% of the
        # median of the cross-validation fits) is redone with seed + 100.
        fdir = os.path.join(out, "final")
        os.makedirs(fdir, exist_ok=True)
        mdir = os.path.join(args.root, "models" + ("_QUICK" if args.quick else ""))
        os.makedirs(mdir, exist_ok=True)
        d1 = get_imp(1)
        bp_path = os.path.join(fdir, "best_params_final.json")
        if os.path.exists(bp_path):
            say("\n--- final model: tuning already done, skipped ---")
        else:
            say(f"\n--- final model: tuning, {N_TRIALS} trials on all of imputation 1 ---")
            t0 = time.time()
            in_tr_i, in_va_i = train_test_split(np.arange(len(d1)), test_size=INNER_VAL,
                                                stratify=d1.event.values, random_state=SEED)
            in_tr, in_va = d1.iloc[in_tr_i], d1.iloc[in_va_i]
            lt = make_labtrans(in_tr)
            sc = Scaler().fit(one_hot(in_tr))
            Xit, yit = sc.transform(one_hot(in_tr)), labels(lt, in_tr)
            Xiv, yiv = sc.transform(one_hot(in_va)), labels(lt, in_va)
            t_va, e_va = in_va.followup_months.values, in_va.event.values
            c_va = in_va.cycle.values if args.cens == "cycle" else np.zeros(len(in_va))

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
                model, ep, vl = train_deephit(Xit, yit, Xiv, yiv, p, lt.cuts,
                                              SEED + trial.number, MAX_EPOCHS, PATIENCE)
                trial.set_user_attr("epochs", ep)
                if model is None:
                    return float("inf")
                c = cif_at(model, Xiv, lt.cuts, times=(120,))
                score = np.mean([ipcw_brier(c[f"deephit_{cn}_120"], t_va, e_va, c_va, ci, 120)
                                 for cn, ci in CAUSES.items()])
                return score if np.isfinite(score) else float("inf")

            study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
            study.optimize(objective, n_trials=N_TRIALS)
            study.trials_dataframe().to_csv(os.path.join(fdir, "tuning_final.csv"), index=False)
            if not np.isfinite(study.best_value):
                sys.exit("final model: every trial failed, stopping")
            with open(bp_path, "w") as f:
                json.dump({**study.best_params, "score": study.best_value,
                           "epochs": study.best_trial.user_attrs.get("epochs")}, f, indent=2)
            say(f"best 10-y ipcw brier (mean of 2 causes) {study.best_value:.5f} | "
                f"{(time.time() - t0) / 60:.1f} min")
            say("   " + json.dumps(study.best_params))
        with open(bp_path) as f:
            bp = json.load(f)
        p = {key: bp[key] for key in ["num_layers", "num_nodes", "dropout", "lr", "batch_size", "alpha", "sigma"]}

        # reference spread: median prediction sd of the cross-validation fits
        sds = []
        for m in range(1, N_IMPS + 1):
            path = os.path.join(out, f"oof_imp{m:02d}.csv")
            if os.path.exists(path):
                o = pd.read_csv(path)
                sds += [(g.deephit_cv_120.std(), g.deephit_cancer_120.std()) for _, g in o.groupby("fold")]
        ref_cv, ref_ca = (np.median([a for a, _ in sds]), np.median([b for _, b in sds])) if sds else (0.0, 0.0)

        say("\n--- final model: refit on all of imputation 1 ---")
        lt = make_labtrans(d1)
        sc = Scaler().fit(one_hot(d1))
        tr_i, va_i = train_test_split(np.arange(len(d1)), test_size=REFIT_VAL,
                                      stratify=d1.event.values, random_state=SEED)
        tr, va = d1.iloc[tr_i], d1.iloc[va_i]
        Xt, yt = sc.transform(one_hot(tr)), labels(lt, tr)
        Xv, yv = sc.transform(one_hot(va)), labels(lt, va)
        Xall = sc.transform(one_hot(d1))
        model = None
        for attempt in range(3):
            s = 1 + 100 * attempt
            mdl, ep, vl = train_deephit(Xt, yt, Xv, yv, p, lt.cuts, s, MAX_EPOCHS, PATIENCE)
            if mdl is None:
                say(f"  seed {s}: non-finite loss")
                continue
            c = cif_at(mdl, Xall, lt.cuts)
            sd_cv, sd_ca = np.std(c["deephit_cv_120"], ddof=1), np.std(c["deephit_cancer_120"], ddof=1)
            ok = sd_cv >= 0.1 * ref_cv and sd_ca >= 0.1 * ref_ca
            say(f"  seed {s}: {ep} epochs, val loss {vl:.4f}, prediction sd cv {sd_cv:.4f} / cancer {sd_ca:.4f} "
                f"(cross-validation median {ref_cv:.4f} / {ref_ca:.4f}) -> {'ok' if ok else 'stopped learning'}")
            if ok:
                model, seed_used, epochs, val_loss = mdl, s, ep, vl
                break
        if model is None:
            sys.exit("final model: no fit learned, stopping")

        torch.save({k: v.detach().cpu() for k, v in model.net.state_dict().items()},
                   os.path.join(mdir, "deephit_final.pt"))
        cols = list(one_hot(d1.head(1)).columns)
        spec = {
            "description": "DeepHit final model (post hoc, for sharing): tuned and fitted on all of "
                           "imputation 1 of the NHANES 2005-2018 cohort (n = %d). Outputs the cumulative "
                           "incidence of cardiovascular (cause 1), cancer (cause 2) and other death (cause 3). "
                           "Not validated outside NHANES; not for clinical use. Apply with "
                           "scripts/predict_deephit.py." % len(d1),
            "hyperparameters": p, "seed": seed_used, "epochs": epochs, "best_val_loss": val_loss,
            "tuning_score": bp["score"],
            "features": cols, "continuous": CONT, "binary": BIN, "categorical_levels": CATS,
            "scaler_mean": {k: float(v) for k, v in sc.mu.items()},
            "scaler_sd": {k: float(v) for k, v in sc.sd.items()},
            "time_grid_months": [float(x) for x in lt.cuts],
            "n_train": int(len(tr)), "n_early_stopping": int(len(va)),
            "versions": {"torch": torch.__version__, "pycox": __import__("pycox").__version__,
                         "torchtuples": getattr(tt, "__version__", "unknown"), "numpy": np.__version__},
        }
        with open(os.path.join(mdir, "deephit_final.json"), "w") as f:
            json.dump(spec, f, indent=2)
        mean = {k: float(np.mean(v)) for k, v in c.items()}
        say("mean predicted risk on imputation 1 (%): " +
            ", ".join(f"{k.replace('deephit_', '')} {100 * v:.2f}" for k, v in mean.items()))
        say(f"wrote {os.path.relpath(mdir, args.root)}/deephit_final.pt and deephit_final.json")

    fl = pd.DataFrame(fit_log)
    if len(fl):
        fl.to_csv(fit_log_path, index=False)
        say(f"\nfits: {int(fl.ok.sum())} ok, {int((~fl.ok).sum())} retried/failed; "
            f"median epochs {fl.epochs.median():.0f}")
    say("done |", time.strftime("%Y-%m-%d %H:%M"))
    with open(os.path.join(out, "v2_04_report.txt"), "a") as f:
        f.write("\n".join(LOG) + "\n\n")


if __name__ == "__main__":
    main()
