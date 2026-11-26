# step 8b - feature importance: deephit permutation importance, and KernelSHAP for
# deephit, fine-gray and cause-specific cox (registered: interpretability)
#
# run after 08a_importance.R. imputation 1, the same 5 folds.
#
#   1. refits deephit on each training part (seed 1, the fold's tuned
#      hyperparameters, as in the primary run of step 4) and compares the test-fold
#      predictions with step 4. a fit that stops learning (post-hoc 10% rule) is
#      refitted with seed + 100, because explaining a flat model says nothing
#   2. permutation importance for deephit with the SAME shuffles and the same
#      10-year ipcw weights as the regression models in 08a; all models together
#      in one table
#   3. KernelSHAP (shap.KernelExplainer) on the 10-year cif of each cause, for
#      deephit, fine-gray and cause-specific cox. one implementation for all three:
#      fine-gray and cause-specific cox are rebuilt from the coefficients and
#      baseline hazards exported by 08a and checked against R's predictions first.
#      background: 100 k-means centroids of each training part (weighted by
#      cluster size); explained: 2,000 random people, each with the model of
#      their own fold. every categorical predictor is one player (its one-hot
#      columns move together). a second run treats hba1c + glucose as one
#      "glycaemia" player. the same random coalitions are used for every model
#
# usage (from the project folder; about 1.5 hours with a gpu):
#   python scripts/08b_importance.py
#   python scripts/08b_importance.py --quick     smoke test (writes to quick/)
# finished pieces are saved, so a stopped run picks up where it was.
#
# writes into data/v2_08_importance/:
#   deephit_predictions.csv, permutation_all.csv, permutation_summary.csv,
#   explained_sample.csv, background_foldK.csv, shap_<model>_<players>.csv,
#   shap_summary.csv, v2_08b_report.txt

import argparse
import importlib.util
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("dh", os.path.join(HERE, "04_deephit.py"))
dh = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dh)

import shap  # noqa: E402  (after 04 so its warning filters apply)
from shap.utils._legacy import DenseData  # noqa: E402

warnings.filterwarnings("ignore")
PRED = dh.CONT + dh.BIN + list(dh.CATS)          # the 19 predictors, same order as R
CAT_IDX = {v: PRED.index(v) for v in dh.CATS}
CAUSE_NAMES = ["cv", "cancer"]
SEED = 2024
LOG = []


def say(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    LOG.append(msg)


# --- raw representation: 19 numeric columns, categoricals as level codes ----------
def to_raw(df):
    X = np.empty((len(df), len(PRED)))
    for j, v in enumerate(PRED):
        if v in dh.CATS:
            codes = pd.Categorical(df[v], categories=dh.CATS[v]).codes
            if (codes < 0).any():
                raise SystemExit(f"unknown level in {v}")
            X[:, j] = codes
        else:
            X[:, j] = df[v].values
    return X


def from_raw(X):
    out = {}
    for j, v in enumerate(PRED):
        if v in dh.CATS:
            out[v] = np.array(dh.CATS[v], dtype=object)[np.rint(X[:, j]).astype(int)]
        else:
            out[v] = X[:, j]
    return pd.DataFrame(out)


# --- the three models as functions of the raw matrix -> (n, 2) 10-year cifs -------
class DeepHitF:
    def __init__(self, model, scaler, cuts):
        self.model, self.sc, self.j = model, scaler, max(np.searchsorted(cuts, 120, side="right") - 1, 0)

    def __call__(self, X):
        Z = self.sc.transform(dh.one_hot(from_raw(X)))
        cif = self.model.predict_cif(Z, batch_size=65536)
        return np.column_stack([cif[0, self.j, :], cif[1, self.j, :]])


def design(terms):
    """map each coefficient name to (column, level code or None)"""
    spec = []
    for t in terms:
        if t in PRED:
            spec.append((PRED.index(t), None))
            continue
        hit = [(v, lev) for v in dh.CATS for lev in dh.CATS[v] if t == v + lev]
        if len(hit) != 1:
            raise SystemExit(f"can't map coefficient {t}")
        v, lev = hit[0]
        spec.append((CAT_IDX[v], dh.CATS[v].index(lev)))
    return spec


def linpred(X, spec, beta):
    lp = np.zeros(len(X))
    for (j, lev), b in zip(spec, beta):
        lp += b * (X[:, j] if lev is None else (np.rint(X[:, j]) == lev))
    return lp


class FineGrayF:
    def __init__(self, coef, H0):
        self.parts = []
        for cn in CAUSE_NAMES:
            c = coef[coef.cause == cn]
            self.parts.append((design(c.term), c.coef.values, float(H0[H0.cause == cn].H0_120.iloc[0])))

    def __call__(self, X):
        return np.column_stack([1 - np.exp(-H * np.exp(linpred(X, s, b))) for s, b, H in self.parts])


class CSCF:
    """cif_k(120) = sum over event times s <= 120 of h0_k(s) e^lp_k * S(s-),
    S = exp(-sum_c H0_c e^lp_c): riskRegression's product.limit = FALSE form"""
    def __init__(self, coef, h0):
        self.parts = []
        for c in (1, 2, 3):
            cc = coef[coef.cause == c]
            self.parts.append((design(cc.term), cc.coef.values))
        self.h0 = h0[["h0_1", "h0_2", "h0_3"]].values

    def __call__(self, X, chunk=20000):
        out = np.empty((len(X), 2))
        for a in range(0, len(X), chunk):
            Xc = X[a:a + chunk]
            e = [np.exp(linpred(Xc, s, b)) for s, b in self.parts]
            cum = sum(np.cumsum(np.outer(e[c], self.h0[:, c]), axis=1) for c in range(3))
            S_minus = np.exp(-np.hstack([np.zeros((len(Xc), 1)), cum[:, :-1]]))
            for k in (0, 1):
                out[a:a + chunk, k] = (np.outer(e[k], self.h0[:, k]) * S_minus).sum(axis=1)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(HERE))
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    data_dir = os.path.join(args.root, "data")
    src = os.path.join(data_dir, "v2_08_importance")
    out = os.path.join(src, "quick") if args.quick else src
    os.makedirs(out, exist_ok=True)
    if not os.path.exists(os.path.join(src, "permutation_regression.csv")):
        raise SystemExit("run scripts/08a_importance.R first")
    max_epochs, patience = (3, 2) if args.quick else (dh.MAX_EPOCHS, dh.PATIENCE)
    n_shap, n_bg, n_reps = (40, 10, 1) if args.quick else (2000, 100, None)
    say("08b_importance |", time.strftime("%Y-%m-%d %H:%M"), "| QUICK TEST" if args.quick else "")
    say("shap", shap.__version__, "| gpu:", dh.torch.cuda.get_device_name(0) if dh.torch.cuda.is_available() else "none (cpu)")

    folds = pd.read_csv(os.path.join(data_dir, "v2_cv_folds.csv"))
    st = pd.read_csv(os.path.join(data_dir, "nhanes_v2_imputed_stacked.csv"))
    d = st[st[".imp"] == 1].reset_index(drop=True)
    del st
    if not np.array_equal(d.SEQN.values, folds.SEQN.values):
        raise SystemExit("row order differs from v2_cv_folds.csv")
    d["fold"] = folds.fold.values
    for v in dh.BIN:
        d[v] = d[v].astype(int)
    X_all = to_raw(d)

    # --- 1. deephit refit -----------------------------------------------------------
    say("\n--- 1. deephit on imputation 1 (seed 1, tuned hyperparameters per fold) ---")
    stored = []
    for f in [os.path.join(data_dir, "v2_04_deephit_km", f"oof_imp{m:02d}.csv") for m in range(1, 11)] + \
             [os.path.join(data_dir, "v2_04_deephit_km", "seeds", f"oof_seed{s:02d}.csv") for s in range(1, 11)]:
        if os.path.exists(f):
            stored.append(pd.read_csv(f))
    sds = pd.concat([g[["deephit_cv_120", "deephit_cancer_120"]].std().to_frame().T
                     for s in stored for _, g in s.groupby("fold")])
    ref_sd = sds.median().values
    say(f"post-hoc rule: prediction sd below 10% of the median over {len(sds)} step-4 fits "
        f"(cv {ref_sd[0]:.4f}, cancer {ref_sd[1]:.4f})")
    primary = pd.read_csv(os.path.join(data_dir, "v2_04_deephit_km", "oof_imp01.csv")).set_index("SEQN")

    funcs = {"deephit": {}, "fg": {}, "csc": {}}
    dh_pred = np.full((len(d), 2), np.nan)
    for k in range(1, 6):
        tr, te = d[d.fold != k], d[d.fold == k]
        with open(os.path.join(data_dir, "v2_04_deephit_km", f"best_params_fold{k}.json")) as fh:
            bp = json.load(fh)
        p = {x: bp[x] for x in ["num_layers", "num_nodes", "dropout", "lr", "batch_size", "alpha", "sigma"]}
        lt = dh.make_labtrans(tr)
        sc = dh.Scaler().fit(dh.one_hot(tr))
        i_t, i_v = train_test_split(np.arange(len(tr)), test_size=dh.REFIT_VAL,
                                    stratify=tr.event.values, random_state=1 + k)
        a, b = tr.iloc[i_t], tr.iloc[i_v]
        args_fit = (sc.transform(dh.one_hot(a)), dh.labels(lt, a), sc.transform(dh.one_hot(b)), dh.labels(lt, b), p, lt.cuts)
        f = None
        for attempt in range(4):
            seed = 1 + 100 * attempt
            model, ep, vl = dh.train_deephit(*args_fit, seed, max_epochs, patience)
            if model is None:
                say(f"  fold {k}: non-finite loss with seed {seed}, next seed")
                continue
            f = DeepHitF(model, sc, lt.cuts)
            pr = f(X_all[te.index])
            sd = pr.std(axis=0)
            if args.quick or np.all(sd >= 0.1 * ref_sd):
                break
            say(f"  fold {k}: seed {seed} stopped learning (sd {sd[0]:.4f} / {sd[1]:.4f}), next seed")
            f = None
        if f is None:
            raise SystemExit(f"fold {k}: no usable deephit fit")
        funcs["deephit"][k] = f
        dh_pred[te.index] = pr
        old = primary.loc[te.SEQN.values, ["deephit_cv_120", "deephit_cancer_120"]].values
        r = [np.corrcoef(old[:, c], pr[:, c])[0, 1] for c in (0, 1)]
        say(f"  fold {k}: seed {seed}, {ep} epochs | correlation with step 4: cv {r[0]:.3f}, cancer {r[1]:.3f}")
    pd.DataFrame({"SEQN": d.SEQN, "fold": d.fold, "deephit_cv": dh_pred[:, 0],
                  "deephit_cancer": dh_pred[:, 1]}).to_csv(os.path.join(out, "deephit_predictions.csv"), index=False)

    # regression models rebuilt from the export, checked against R
    say("\n--- regression models rebuilt from 08a ---")
    m = os.path.join(src, "models")
    fgc, fgh = pd.read_csv(os.path.join(m, "fg_coef.csv")), pd.read_csv(os.path.join(m, "fg_H0.csv"))
    csc, csh = pd.read_csv(os.path.join(m, "csc_coef.csv")), pd.read_csv(os.path.join(m, "csc_h0.csv"))
    ref = pd.read_csv(os.path.join(src, "reference_predictions.csv"))
    assert np.array_equal(ref.SEQN.values, d.SEQN.values)
    for k in range(1, 6):
        funcs["fg"][k] = FineGrayF(fgc[fgc.fold == k], fgh[fgh.fold == k])
        funcs["csc"][k] = CSCF(csc[csc.fold == k], csh[csh.fold == k])
    for mod in ("fg", "csc"):
        worst = 0
        for k in range(1, 6):
            i = np.where(d.fold.values == k)[0]
            worst = max(worst, np.abs(funcs[mod][k](X_all[i]) - ref[[f"{mod}_cv", f"{mod}_cancer"]].values[i]).max())
        say(f"  {mod}: max difference from R's predictions {worst:.1e}")
        if worst > 1e-8:
            raise SystemExit(f"{mod} rebuilt in python does not match R")

    # --- 2. permutation importance ----------------------------------------------------
    say("\n--- 2. permutation importance, 10-year ipcw brier ---")
    W = pd.read_csv(os.path.join(src, "ipcw_weights_120.csv"))
    assert np.array_equal(W.SEQN.values, d.SEQN.values)
    w = W.w.values
    Y = W[["y_cv", "y_cancer"]].values
    null_brier = W[["null_brier_cv", "null_brier_cancer"]].iloc[0].values
    def brier(pred, c):
        return float(np.mean(w * (Y[:, c] - pred) ** 2))
    reg = pd.read_csv(os.path.join(src, "permutation_regression.csv"))
    chk = reg[(reg.model == "fg") & (reg.group == "age") & (reg.rep == 1)].set_index("cause").brier_base
    dif = max(abs(brier(ref.fg_cv.values, 0) - chk["cv"]), abs(brier(ref.fg_cancer.values, 1) - chk["cancer"]))
    say(f"  brier here vs 08a for the same predictions: difference {dif:.1e}")
    if dif > 1e-12:
        raise SystemExit("brier scores differ between R and python")

    perm = pd.read_csv(os.path.join(src, "permutations.csv"))
    pos = pd.Series(np.arange(len(d)), index=d.SEQN.values)
    groups = {g: [g] for g in PRED}
    groups["glycaemia"] = ["hba1c", "serum_glucose"]
    reps = sorted({int(c.split("__r")[1]) for c in perm.columns if "__r" in c})
    if n_reps:
        reps = reps[:n_reps]
    rows = []
    base = [brier(dh_pred[:, c], c) for c in (0, 1)]
    for g, vars_ in groups.items():
        cols = [PRED.index(v) for v in vars_]
        for r in reps:
            donor = pos.loc[perm[f"{g}__r{r}"].values].values
            Xp = X_all.copy()
            Xp[:, cols] = X_all[donor][:, cols]
            pp = np.empty_like(dh_pred)
            for k in range(1, 6):
                i = np.where(d.fold.values == k)[0]
                pp[i] = funcs["deephit"][k](Xp[i])
            for c, cn in enumerate(CAUSE_NAMES):
                rows.append({"model": "deephit", "cause": cn, "group": g, "rep": r, "brier_base": base[c],
                             "brier_perm": brier(pp[:, c], c), "null_brier": null_brier[c]})
    dhp = pd.DataFrame(rows)
    dhp["increase"] = dhp.brier_perm - dhp.brier_base
    allp = pd.concat([reg[reg.rep.isin(reps)], dhp], ignore_index=True)
    allp.to_csv(os.path.join(out, "permutation_all.csv"), index=False)
    summ = allp.groupby(["model", "cause", "group"]).agg(increase=("increase", "mean"), sd=("increase", "std"),
                                                         null_brier=("null_brier", "first")).reset_index()
    summ["ipa_points"] = 100 * summ.increase / summ.null_brier
    summ["rank"] = summ[summ.group != "glycaemia"].groupby(["model", "cause"]).increase.rank(ascending=False)
    summ.to_csv(os.path.join(out, "permutation_summary.csv"), index=False)
    for cn in CAUSE_NAMES:
        say(f"\n{cn} death: loss of 10-year ipa (points) when shuffled, top 10 by fine-gray")
        t = summ[summ.cause == cn].pivot(index="group", columns="model", values="ipa_points")
        t = t[["agesex", "fg", "fg_spline", "csc", "deephit"]].sort_values("fg", ascending=False)
        say(t.head(10).round(2).to_string())
        say(f"  glycaemia (hba1c + glucose together): " +
            ", ".join(f"{mm} {t.loc['glycaemia', mm]:.2f}" for mm in ["fg", "fg_spline", "csc", "deephit"]))
        r1 = t.drop(index="glycaemia")
        say("  spearman rank correlation with fine-gray: " +
            ", ".join(f"{mm} {spearmanr(r1.fg, r1[mm])[0]:.2f}" for mm in ["fg_spline", "csc", "deephit"]))

    # --- 3. KernelSHAP ------------------------------------------------------------------
    say("\n--- 3. KernelSHAP on the 10-year cif ---")
    rng = np.random.default_rng(SEED)
    idx = np.sort(rng.choice(len(d), n_shap, replace=False))
    sample = pd.concat([d.loc[idx, ["SEQN", "fold"]].reset_index(drop=True), from_raw(X_all[idx])], axis=1)
    sample.to_csv(os.path.join(out, "explained_sample.csv"), index=False)
    say(f"explained: {n_shap} people, background: {n_bg} k-means centroids per training part")
    bg = {}
    for k in range(1, 6):
        path = os.path.join(out, f"background_fold{k}.csv")
        if os.path.exists(path):
            b = pd.read_csv(path)
        else:
            tr = d[d.fold != k]
            oh = dh.one_hot(tr)
            sc = dh.Scaler().fit(oh)
            Z = sc.transform(oh)
            km = KMeans(n_clusters=n_bg, n_init=10, random_state=SEED).fit(Z)
            C = pd.DataFrame(km.cluster_centers_, columns=oh.columns)
            C[dh.CONT] = C[dh.CONT] * sc.sd.values + sc.mu.values
            b = pd.DataFrame({v: C[v] for v in dh.CONT})
            for v in dh.BIN:
                b[v] = (C[v] >= 0.5).astype(int)
            for v, levs in dh.CATS.items():
                b[v] = np.array(levs, dtype=object)[C[[f"{v}={l}" for l in levs]].values.argmax(axis=1)]
            b["weight"] = np.bincount(km.labels_, minlength=n_bg) / len(tr)
            b.to_csv(path, index=False)
        bg[k] = (to_raw(b), b.weight.values)

    players = {"single": ([[j] for j in range(len(PRED))], PRED)}
    gl = [PRED.index("hba1c"), PRED.index("serum_glucose")]
    grp = [[j] for j in range(len(PRED)) if j not in gl]
    nm = [PRED[j[0]] for j in grp]
    pos_gl = PRED.index("hba1c")
    grp.insert(pos_gl, gl)
    nm.insert(pos_gl, "glycaemia")
    players["glycaemia"] = (grp, nm)

    for pl, (groups_, names) in players.items():
        nsamples = (200 if args.quick else 2048) + 2 * len(groups_)
        for mod in ("deephit", "fg", "csc"):
            path = os.path.join(out, f"shap_{mod}_{pl}.csv")
            if os.path.exists(path):
                say(f"  {mod:8s} {pl:9s}: already done, skipped")
                continue
            t0 = time.time()
            res = []
            for k in range(1, 6):
                sel = np.where(sample.fold.values == k)[0]
                Xe = X_all[idx[sel]]
                f = funcs[mod][k]
                data = DenseData(bg[k][0], names, [np.array(g) for g in groups_], bg[k][1].copy())
                ex = shap.KernelExplainer(f, data)
                np.random.seed(SEED + k)          # same coalitions for every model
                sv = ex.shap_values(Xe, nsamples=nsamples, l1_reg=False, silent=True)
                sv = np.stack(sv, axis=-1) if isinstance(sv, list) else np.asarray(sv)   # (n, players, 2)
                fx = f(Xe)
                for c, cn in enumerate(CAUSE_NAMES):
                    r = pd.DataFrame(sv[:, :, c], columns=names)
                    r.insert(0, "fx", fx[:, c])
                    r.insert(0, "base", np.asarray(ex.expected_value)[c])
                    r.insert(0, "cause", cn)
                    r.insert(0, "fold", k)
                    r.insert(0, "SEQN", sample.SEQN.values[sel])
                    res.append(r)
            res = pd.concat(res, ignore_index=True)
            res.to_csv(path, index=False)
            err = np.abs(res.base + res[names].sum(axis=1) - res.fx).max()
            say(f"  {mod:8s} {pl:9s}: {(time.time() - t0) / 60:.1f} min | additivity error {err:.1e}")

    summ = []
    for pl, (_, names) in players.items():
        for mod in ("deephit", "fg", "csc"):
            s = pd.read_csv(os.path.join(out, f"shap_{mod}_{pl}.csv"))
            for cn in CAUSE_NAMES:
                a = s[s.cause == cn][names].abs().mean()
                for v in names:
                    summ.append({"players": pl, "model": mod, "cause": cn, "predictor": v,
                                 "mean_abs_shap": a[v], "mean_abs_shap_points": 100 * a[v]})
    summ = pd.DataFrame(summ)
    summ["rank"] = summ.groupby(["players", "model", "cause"]).mean_abs_shap.rank(ascending=False)
    summ.to_csv(os.path.join(out, "shap_summary.csv"), index=False)
    ps = pd.read_csv(os.path.join(out, "permutation_summary.csv"))
    for cn in CAUSE_NAMES:
        t = summ[(summ.players == "single") & (summ.cause == cn)].pivot(index="predictor", columns="model",
                                                                          values="mean_abs_shap_points")
        t = t[["fg", "csc", "deephit"]].sort_values("fg", ascending=False)
        say(f"\n{cn} death: mean |SHAP| on the 10-year cif (percentage points), top 10 by fine-gray")
        say(t.head(10).round(3).to_string())
        say("  spearman between models: " + ", ".join(
            f"{a}-{b} {spearmanr(t[a], t[b])[0]:.2f}" for a, b in [("fg", "csc"), ("fg", "deephit"), ("csc", "deephit")]))
        pi = ps[(ps.cause == cn) & (ps.group != "glycaemia")].pivot(index="group", columns="model", values="increase")
        say("  spearman, shap vs permutation ranking: " + ", ".join(
            f"{mm} {spearmanr(t[mm], pi.loc[t.index, mm])[0]:.2f}" for mm in ["fg", "csc", "deephit"]))

    say("\ndone |", time.strftime("%Y-%m-%d %H:%M"))
    with open(os.path.join(out, "v2_08b_report.txt"), "w") as fh:
        fh.write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
