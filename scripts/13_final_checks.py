"""Post hoc checks before submission (section S1.16 of the supplement). Not registered; no result table changes.

Works only on saved predictions, no model is fitted. It re-implements the IPCW Brier score, IPA and AUC of
step 5 (marginal Kaplan-Meier censoring weights, deaths from other causes as non-events, influence-function
standard errors with the weights treated as known) and first checks that they reproduce step 5. Then:
  1. AUC of every model against age + sex (H4 covers IPA only)
  2. Rubin's rules with t quantiles next to the normal quantiles used in the article, for Table 3
  3. AUC differences averaged within folds instead of on the pooled out-of-fold predictions
  4. winsorised predictors: DeepHit vs Fine-Gray without imputation 3, which holds a failed fit
  5. validation loss of every main-run fit against the median of its fold
  6. observed and mean predicted 10-year cancer risk by smoking status
  7. size of the NCHS creatinine correction for 2005-2006, which the analysis does not apply

usage (from the project folder, after steps 1-7):  python scripts/13_final_checks.py
prints everything and writes data/v2_13_final_checks/{auc_vs_agesex,t_quantiles,within_fold_auc}.csv
"""
import os

import numpy as np
import pandas as pd
from scipy import stats

DATA = "data"
OUT = os.path.join(DATA, "v2_13_final_checks")
CAUSES = {"cv": 1, "cancer": 2}
TIMES = (60, 120)
IMPS = range(1, 11)
MODELS = ["agesex", "fg", "fg_spline", "csc", "deephit"]
UNIT = {"IPA": 100, "AUC": 1}          # IPA in points

pre = pd.read_csv(os.path.join(DATA, "nhanes_v2_preimpute.csv"))
T, E, N = pre.followup_months.values.astype(float), pre.event.values.astype(int), len(pre)


def by_seqn(*path):
    return pd.read_csv(os.path.join(DATA, *path)).set_index("SEQN").loc[pre.SEQN]


# --- censoring weights and observed risk ------------------------------------------
_ut = np.unique(T)
_at_risk = N - np.searchsorted(np.sort(T), _ut, "left")
_n_cens = np.array([((T == u) & (E == 0)).sum() for u in _ut])
_n_event = np.array([((T == u) & (E != 0)).sum() for u in _ut])
_r = _at_risk - _n_event               # deaths come before censorings in the same month (as in prodlim)
_G = np.cumprod(np.where(_r > 0, 1 - _n_cens / np.maximum(_r, 1), 1.0))


def G_at(t, before=False):
    i = np.searchsorted(_ut, t, "left" if before else "right") - 1
    return np.where(i >= 0, _G[np.clip(i, 0, None)], 1.0)


def weights(t):
    w = np.zeros(N)
    died, alive = (T <= t) & (E != 0), T > t
    w[died] = 1 / G_at(T[died], before=True)
    w[alive] = 1 / G_at(np.array([t]))[0]
    return w


def aalen_johansen(t, cause, keep=None):
    tt, ee = (T, E) if keep is None else (T[keep], E[keep])
    S, F = 1.0, 0.0
    for u in np.unique(tt[(ee != 0) & (tt <= t)]):
        r = (tt >= u).sum()
        F += S * ((tt == u) & (ee == cause)).sum() / r
        S *= 1 - ((tt == u) & (ee != 0)).sum() / r
    return F


def auc(p, w, y):
    """weighted auc, ties one half, and the influence value of each person"""
    ca, co = (y == 1) & (w > 0), (y == 0) & (w > 0)
    pc, wc, po, wo = p[ca], w[ca], p[co], w[co]

    def share_below(x, ref, wref):
        o = np.argsort(ref)
        cum = np.r_[0, np.cumsum(wref[o])]
        lo, hi = (cum[np.searchsorted(ref[o], x, s)] for s in ("left", "right"))
        return (lo + 0.5 * (hi - lo)) / cum[-1]

    g, h = share_below(pc, po, wo), 1 - share_below(po, pc, wc)
    a = (wc * g).sum() / wc.sum()
    infl = np.zeros(len(p))
    infl[ca] = len(p) * wc * (g - a) / wc.sum()
    infl[co] = len(p) * wo * (h - a) / wo.sum()
    return a, infl


def rubin(est, se):
    est, se = np.asarray(est), np.asarray(se)
    m, u, b = len(est), np.mean(se ** 2), np.var(est, ddof=1)
    total = u + (1 + 1 / m) * b
    r = (1 + 1 / m) * b / u
    df = (m - 1) * (1 + 1 / r) ** 2 if r > 1e-12 else np.inf
    q, s, tq = est.mean(), total ** 0.5, stats.t.ppf(0.975, df)
    return dict(est=q, lower=q - 1.96 * s, upper=q + 1.96 * s, df=df, lower_t=q - tq * s, upper_t=q + tq * s)


def classify(lo, hi, thr=0.01):
    if lo > thr or hi < -thr:
        return "meaningful"
    if lo < -thr or hi > thr:
        return "inconclusive"
    return "detectable but negligible" if lo > 0 or hi < 0 else "no relevant difference"


W = {t: weights(t) for t in TIMES}
Y = {(t, c): ((T <= t) & (E == k)).astype(float) for t in TIMES for c, k in CAUSES.items()}
NULL = {(t, c): np.mean(W[t] * (Y[t, c] - aalen_johansen(t, k)) ** 2) for t in TIMES for c, k in CAUSES.items()}


def contrast(p, q, t, c):
    """model p minus reference q: (IPA difference, se), (AUC difference, se)"""
    w, y = W[t], Y[t, c]
    d = (w * (y - q) ** 2 - w * (y - p) ** 2) / NULL[t, c]
    (a1, i1), (a2, i2) = auc(p, w, y), auc(q, w, y)
    return (d.mean(), d.std(ddof=1) / N ** 0.5), (a1 - a2, (i1 - i2).std(ddof=1) / N ** 0.5)


# --- predictions ----------------------------------------------------------------------
pred = {}
for m in IMPS:
    reg = by_seqn("v2_03_oof", f"oof_imp{m:02d}.csv")
    fold = reg.fold.values
    dh = by_seqn("v2_04_deephit_km", f"oof_imp{m:02d}.csv")
    rf = by_seqn("v2_04_deephit_km_refit", f"oof_imp{m:02d}.csv")
    for t in TIMES:
        for c in CAUSES:
            for mod in MODELS[:-1]:
                pred[mod, m, t, c] = reg[f"{mod}_{c}_{t}"].values
            pred["deephit", m, t, c] = dh[f"deephit_{c}_{t}"].values
            pred["deephit_refit", m, t, c] = rf[f"deephit_{c}_{t}"].values

step5 = pd.read_csv(os.path.join(DATA, "v2_05_evaluation_km", "per_imputation.csv")).set_index(
    ["model", "imp", "time", "cause", "metric"]).est
worst = 0
for (mod, m, t, c), p in pred.items():
    if mod != "deephit_refit":
        ipa = 1 - np.mean(W[t] * (Y[t, c] - p) ** 2) / NULL[t, c]
        worst = max(worst, abs(ipa - step5[mod, m, t, c, "IPA"]), abs(auc(p, W[t], Y[t, c])[0] - step5[mod, m, t, c, "AUC"]))
print(f"IPA and AUC reproduce step 5 within {worst:.1e}")
assert worst < 1e-8

# --- 1 and 2 ----------------------------------------------------------------------------
PAIRS = [("deephit", "fg"), ("deephit", "fg_spline"), ("fg", "agesex"), ("fg_spline", "agesex"), ("csc", "agesex"),
         ("deephit", "agesex"), ("csc", "fg"), ("deephit_refit", "fg"), ("deephit_refit", "fg_spline"),
         ("deephit_refit", "agesex")]
rows = []
for a, b in PAIRS:
    for t in TIMES:
        for c in CAUSES:
            both = [contrast(pred[a, m, t, c], pred[b, m, t, c], t, c) for m in IMPS]
            for j, metric in enumerate(("IPA", "AUC")):
                r = rubin([x[j][0] for x in both], [x[j][1] for x in both])
                rows.append({"model": a, "ref": b, "metric": metric, "cause": c, "time": t,
                             **{k: v * (UNIT[metric] if k != "df" else 1) for k, v in r.items()},
                             "class": classify(r["lower"], r["upper"]), "class_t": classify(r["lower_t"], r["upper_t"])})
res = pd.DataFrame(rows)
os.makedirs(OUT, exist_ok=True)
vs = res[(res.ref == "agesex") & (res.metric == "AUC")]
vs.to_csv(os.path.join(OUT, "auc_vs_agesex.csv"), index=False)
print("\n1. AUC, model minus age + sex")
print(vs[["cause", "time", "model", "est", "lower", "upper", "class"]].round(4).to_string(index=False))
# the contrasts of Table 3: AUC against age + sex is not one of them
tab3 = res[~((res.ref == "agesex") & (res.metric == "AUC"))].copy()
tab3["width_ratio"] = (tab3.upper_t - tab3.lower_t) / (tab3.upper - tab3.lower)
tab3.to_csv(os.path.join(OUT, "t_quantiles.csv"), index=False)
kind = tab3.model.where(tab3.model.str.startswith("deephit"), "regression models")
print("\n2. t instead of normal quantiles: classes that change in Table 3:", int((tab3["class"] != tab3.class_t).sum()))
print(tab3.groupby(kind).width_ratio.agg(["min", "max"]).round(3).to_string())
h1 = tab3[(tab3.model == "deephit") & (tab3.ref == "fg") & (tab3.metric == "IPA") & (tab3.time == 120)]
print(h1[["cause", "est", "lower", "upper", "df", "lower_t", "upper_t"]].round(2).to_string(index=False))

# --- 3 ----------------------------------------------------------------------------------
rows = []
for a in ("deephit", "deephit_refit"):
    for t in TIMES:
        for c in CAUSES:
            est, se = [], []
            for m in IMPS:
                d, v = [], []
                for k in range(1, 6):
                    i = fold == k
                    (a1, i1), (a2, i2) = (auc(pred[x, m, t, c][i], W[t][i], Y[t, c][i]) for x in (a, "fg"))
                    d.append(a1 - a2)
                    v.append((i1 - i2).var(ddof=1) / i.sum())
                est.append(np.mean(d))
                se.append(np.sum(v) ** 0.5 / 5)
            r = rubin(est, se)
            rows.append({"model": a, "cause": c, "time": t, "est": r["est"], "lower": r["lower"], "upper": r["upper"],
                         "class": classify(r["lower"], r["upper"])})
wf = pd.DataFrame(rows)
wf.to_csv(os.path.join(OUT, "within_fold_auc.csv"), index=False)
print("\n3. AUC minus Fine-Gray's, mean of the five folds")
print(wf.round(4).to_string(index=False))

# --- 4 ----------------------------------------------------------------------------------
print("\n4. winsorised predictors, 10-year IPA, DeepHit minus Fine-Gray (points)")
win = {m: (by_seqn("v2_07_sensitivity", "deephit", "winsorised", f"pred_imp{m:02d}.csv"),
           by_seqn("v2_07_sensitivity", "regression", f"winsorised_imp{m:02d}.csv")) for m in IMPS}
for c in CAUSES:
    x = {m: contrast(d[f"deephit_{c}_120"].values, r[f"fg_{c}_120"].values, 120, c)[0] for m, (d, r) in win.items()}
    for label, ms in (("all imputations", list(IMPS)), ("without imputation 3", [m for m in IMPS if m != 3])):
        r = rubin([x[m][0] for m in ms], [x[m][1] for m in ms])
        print(f"  {c:6s} {label:21s} {100 * r['est']:.2f} ({100 * r['lower']:.2f} to {100 * r['upper']:.2f})")

# --- 5 ----------------------------------------------------------------------------------
log = pd.read_csv(os.path.join(DATA, "v2_04_deephit_km", "fit_log.csv"))
log["loss_ratio"] = log.best_val_loss / log.groupby("fold").best_val_loss.transform("median")
print("\n5. validation loss / median of the fold, main run: the three highest")
print(log.sort_values("loss_ratio", ascending=False)[["run", "imp", "seed_used", "fold", "epochs", "loss_ratio"]]
      .head(3).round(3).to_string(index=False))
print("  fits stopped at epoch 21, the earliest possible:", int((log.epochs == 21).sum()))

# --- 6 ----------------------------------------------------------------------------------
st = pd.read_csv(os.path.join(DATA, "nhanes_v2_imputed_stacked.csv"), usecols=["SEQN", ".imp", "smoking_status"])
smoke = st[st[".imp"] == 1].set_index("SEQN").loc[pre.SEQN].smoking_status.values
print("\n6. 10-year cancer risk (%) by smoking status (imputation 1): observed, mean predicted over 10 imputations")
for s in ("Never", "Former", "Current"):
    i = smoke == s
    print(f"  {s:8s} n {i.sum():6d}  observed {100 * aalen_johansen(120, 2, i):.2f}  " + "  ".join(
        f"{mod} {100 * np.mean([pred[mod, m, 120, 'cancer'][i].mean() for m in IMPS]):.2f}" for mod in ("fg", "deephit_refit")))

# --- 7 ----------------------------------------------------------------------------------
cr = pre.loc[pre.cycle == "2005-2006", "serum_creatinine"].dropna()
print(f"\n7. creatinine 2005-2006 (n = {len(cr):,}): the correction 0.978 x - 0.016 would lower it by "
      f"{(cr - (0.978 * cr - 0.016)).mean():.3f} mg/dL on average")
