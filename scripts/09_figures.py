# step 9 - figures and tables for the article and its supplement
#
# reads only the result files of steps 1-8 and 10 (no model is refitted), so it runs in
# a minute on any machine. every figure is written as pdf (vector, for the
# journal) and png (300 dpi, for drafts); every table as csv, plus one markdown
# file with all tables for pasting into the manuscript.
#
# usage (from the project folder):
#   python scripts/09_figures.py
#
# writes into data/v2_09_figures/:
#   main/fig1_flow ... fig4_importance            (.pdf + .png)
#   supplement/figS1_cif ... figS9_hr_vs_shap    (.pdf + .png)
# old figures in those two folders are deleted first, so renumbered ones don't linger.
# units: IPA and IPA differences in percentage points everywhere (as in the
# importance figure); AUC on its usual 0-1 scale, AUC differences x 100 where they
# share an axis with IPA differences, so the registered 0.01 threshold is 1 point
#   tables/table1_characteristics.csv ... tableS*.csv, tables.md
#   v2_09_report.txt   (includes the creatinine check for the individual figure)

import argparse
import glob
import os
import re
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = []


def say(*a):
    m = " ".join(str(x) for x in a)
    print(m, flush=True)
    LOG.append(m)


# --- look ---------------------------------------------------------------------------
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"agesex": "#8c8c8c", "fg": "#257de0", "fg_spline": "#257de0", "csc": "#b0287c", "deephit": "#f47230"}
FILLED = {"agesex": True, "fg": True, "fg_spline": False, "csc": True, "deephit": True}
MODELS = ["agesex", "fg", "fg_spline", "csc", "deephit"]
MNAME = {"agesex": "Age + sex", "fg": "Fine-Gray", "fg_spline": "Fine-Gray + splines",
         "csc": "Cause-specific Cox", "deephit": "DeepHit", "ageonly": "Age only", "null": "Null"}
CNAME = {"cv": "Cardiovascular death", "cancer": "Cancer death"}
PNAME = {"age": "Age (years)", "poverty_ratio": "Poverty-income ratio", "bmi": "BMI (kg/m²)",
         "systolic_bp": "Systolic BP (mmHg)", "diastolic_bp": "Diastolic BP (mmHg)", "hba1c": "HbA1c (%)",
         "total_cholesterol": "Total cholesterol (mg/dL)", "hdl_cholesterol": "HDL cholesterol (mg/dL)",
         "serum_creatinine": "Serum creatinine (mg/dL)", "serum_glucose": "Serum glucose (mg/dL)",
         "sex": "Male sex", "alcohol_past_year": "Alcohol in past year", "hypertension": "Hypertension",
         "chd": "Coronary heart disease", "stroke": "Stroke", "race_ethnicity": "Race/ethnicity",
         "education": "Education", "smoking_status": "Smoking status", "diabetes": "Diabetes",
         "glycaemia": "Glycaemia (HbA1c + glucose)"}
CONT = ["age", "poverty_ratio", "bmi", "systolic_bp", "diastolic_bp", "hba1c", "total_cholesterol",
        "hdl_cholesterol", "serum_creatinine", "serum_glucose"]
BIN = ["sex", "alcohol_past_year", "hypertension", "chd", "stroke"]
CATS = ["race_ethnicity", "education", "smoking_status", "diabetes"]
PRED = CONT + BIN + CATS
LEVELS = {"race_ethnicity": ["NH White", "Mexican American", "Other Hispanic", "NH Black", "Other/Multi"],
          "education": ["College+", "Some college", "High school/GED", "Less than HS"],
          "smoking_status": ["Never", "Former", "Current"], "diabetes": ["No", "Borderline", "Yes"]}
W2, W1 = 6.85, 3.31          # double / single column width, inches (174 / 84 mm)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 1.5, "pdf.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.04, "legend.frameon": False})


def save(fig, folder, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(folder, f"{name}.{ext}"), dpi=300)
    plt.close(fig)
    say(f"  {os.path.basename(folder)}/{name}")


def marker(ax, x, y, m, size=5, **kw):
    ax.plot(x, y, "o", ms=size, color=COL[m], mfc=COL[m] if FILLED[m] else "white", mew=1.2, zorder=3, **kw)


def scale_ipa(df, cols):
    """IPA rows to percentage points"""
    df = df.copy()
    i = df.metric == "IPA"
    for c in cols:
        if c in df:
            df.loc[i, c] = df.loc[i, c] * 100
    return df


def dec(met):
    """decimals for differences: 2 for IPA points so a CI near the 1-point threshold
    is not rounded onto it; 3 for AUC"""
    return 2 if met == "IPA" else 3


def fmt_ci(e, lo, hi, d=3):
    f = lambda x: f"{x:.{d}f}".replace("-" + "0." + "0" * d, "0." + "0" * d)
    return f"{f(e)} ({f(lo)} to {f(hi)})"


def model_legend(ax, models, loc="lower center", ncol=5, **kw):
    h = [Line2D([], [], marker="o", ls="", color=COL[m], mfc=COL[m] if FILLED[m] else "white", mew=1.2,
                ms=5, label=MNAME[m]) for m in models]
    return ax.legend(handles=h, loc=loc, ncol=ncol, **kw)


# --- small computations -------------------------------------------------------------
def aalen_johansen(t, e, causes=(1, 2, 3)):
    ut = np.unique(t[e > 0])
    n_at = np.array([(t >= u).sum() for u in ut])
    d_any = np.array([((t == u) & (e > 0)).sum() for u in ut])
    s_prev = np.concatenate([[1.0], np.cumprod(1 - d_any / n_at)[:-1]])
    out = {}
    for c in causes:
        dk = np.array([((t == u) & (e == c)).sum() for u in ut])
        out[c] = np.cumsum(s_prev * dk / n_at)
    return ut, out


def median_followup(t, e):
    """reverse kaplan-meier median"""
    cens = (e == 0).astype(int)
    ut = np.unique(t)
    s = 1.0
    for u in ut:
        n = (t >= u).sum()
        d = ((t == u) & (cens == 1)).sum()
        s *= 1 - d / n
        if s <= 0.5:
            return u
    return np.nan


# --- figures ------------------------------------------------------------------------
def fig_flow(D, out):
    rep = open(os.path.join(D, "v2_01_report.txt"), encoding="utf-8", errors="replace").read()
    steps = re.findall(r"^\s{2}(\S[^\n]*?)\s{2,}([\d,]+)(?:\s+\(-([\d,]+)\))?\s*$",
                       rep.split("eligibility")[1].split("cohort:")[0], flags=re.M)
    steps = [(a.strip(), b, c) for a, b, c in steps]
    pre = pd.read_csv(os.path.join(D, "nhanes_v2_preimpute.csv"))
    ev = pre.event.value_counts()
    tr = pre.cycle.isin(["2005-2006", "2007-2008", "2009-2010"])
    te = pre.cycle.isin(["2011-2012", "2013-2014"])
    cc = pre[PRED].notna().all(axis=1).sum()
    fig, ax = plt.subplots(figsize=(W2, 3.9))
    ax.set_axis_off(); ax.set_xlim(0, 10); ax.set_ylim(3.3, 10)

    def box(x, y, w, h, txt, bold=False):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc="white", ec=INK2, lw=0.8))
        ax.text(x, y, txt, ha="center", va="center", fontsize=7, fontweight="bold" if bold else "normal")

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.8, shrinkA=0, shrinkB=0))

    first = steps[0]
    box(3.2, 9.5, 4.2, 0.55, f"NHANES participants 2005–2018\nn = {first[1]}")
    excl = [(s, d) for s, _, d in steps[1:] if d and d != "0"]
    label = {"age 18 or older": "Younger than 18 years", "eligible for mortality linkage": "Not eligible for mortality linkage",
             "follow-up from exam > 0": "Not examined or no exam follow-up",
             "no previous cancer (MCQ220 != 1)": "Previous cancer diagnosis"}
    y = 8.55
    for s, d in excl:
        ax.plot([3.2, 3.2], [y + 0.5, y - 0.1], color=INK2, lw=0.8)
        arrow(3.2, y + 0.2, 5.2, y + 0.2)
        box(7.5, y + 0.2, 4.8, 0.42, f"{label.get(s, s)}: n = {d}")
        y -= 0.62
    arrow(3.2, y + 0.5, 3.2, y - 0.05)
    box(3.2, y - 0.45, 5.2, 0.9,
        f"Analysis cohort: n = {len(pre):,}\nCardiovascular deaths {ev.get(1, 0):,} · cancer deaths {ev.get(2, 0):,}\n"
        f"other deaths {ev.get(3, 0):,} · censored {ev.get(0, 0):,}", bold=False)
    yb = y - 2.0
    arrow(2.2, y - 0.9, 2.2, yb + 0.6)
    arrow(4.6, y - 0.9, 7.0, yb + 0.6)
    box(2.2, yb, 4.2, 1.1, f"Internal validation\n5-fold cross-validation, all cycles\nn = {len(pre):,} (10 imputations)\n"
        f"complete cases (sensitivity): n = {cc:,}")
    box(7.4, yb, 4.2, 1.1, f"Temporal validation (5 years)\nfitted on 2005–2010: n = {tr.sum():,}\n"
        f"scored on 2011–2014: n = {te.sum():,}")
    save(fig, out, "fig1_flow")
    return pre


def fig_cif(pre, out):
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.4), sharey=True)
    for ax, (title, d) in zip(axs, [("All cycles (2005–2018)", pre),
                                     ("Temporal split", None)]):
        if d is not None:
            ut, cif = aalen_johansen(d.followup_months.values, d.event.values)
            for c, nm, col in [(1, "Cardiovascular", COL["fg"]), (2, "Cancer", COL["deephit"]), (3, "Other", COL["agesex"])]:
                ax.step(ut / 12, 100 * cif[c], where="post", color=col, label=nm)
                ax.text(ut[-1] / 12 + 0.2, 100 * cif[c][-1], nm, va="center", fontsize=7, color=INK)
        else:
            for cyc, ls, nm in [(["2005-2006", "2007-2008", "2009-2010"], "-", "2005–2010"),
                                (["2011-2012", "2013-2014"], "--", "2011–2014")]:
                s = pre[pre.cycle.isin(cyc)]
                ut, cif = aalen_johansen(s.followup_months.values, s.event.values)
                for c, col in [(1, COL["fg"]), (2, COL["deephit"])]:
                    ax.step(ut / 12, 100 * cif[c], where="post", color=col, ls=ls)
            ax.legend(handles=[Line2D([], [], color=COL["fg"], label="Cardiovascular"),
                               Line2D([], [], color=COL["deephit"], label="Cancer"),
                               Line2D([], [], color=INK2, ls="-", label="2005–2010"),
                               Line2D([], [], color=INK2, ls="--", label="2011–2014")], loc="upper left")
        ax.set_title(title, loc="left")
        ax.set_xlabel("Years since examination")
        for v in (5, 10):
            ax.axvline(v, color=INK2, lw=0.6, ls=":")
    axs[0].set_ylabel("Cumulative incidence (%)")
    axs[0].set_xlim(0, 19)
    axs[1].set_xticks([0, 5, 10, 15])
    save(fig, out, "figS1_cif")


def fig_performance(perf, out, time_, name, title_extra=""):
    p = perf[(perf.time == time_) & perf.metric.isin(["IPA", "AUC"])]
    fig, axs = plt.subplots(2, 2, figsize=(W2, 3.4))
    for i, met in enumerate(["IPA", "AUC"]):
        for j, cn in enumerate(["cv", "cancer"]):
            ax = axs[i, j]
            for k, m in enumerate(MODELS[::-1]):
                r = p[(p.model == m) & (p.cause == cn) & (p.metric == met)].iloc[0]
                ax.plot([r.lower, r.upper], [k, k], color=COL[m], lw=1.5, solid_capstyle="round")
                marker(ax, r.est, k, m)
            ax.set_yticks(range(len(MODELS)))
            ax.set_yticklabels([MNAME[m] for m in MODELS[::-1]] if j == 0 else [])
            ax.grid(axis="y", visible=False)
            if i == 0:
                ax.set_title(CNAME[cn], loc="left")
            ax.set_xlabel("Index of prediction accuracy, IPA (%)" if met == "IPA" else "Time-dependent AUC")
    fig.suptitle(f"{title_extra}", x=0.01, ha="left", fontsize=8) if title_extra else None
    fig.tight_layout(h_pad=1.2)
    save(fig, out, name)


CONTRAST_ROWS = [("H1", "deephit", "fg", "IPA"), ("H2", "deephit", "fg_spline", "IPA"),
                 ("H3", "deephit", "fg", "AUC"), ("H3", "deephit", "fg_spline", "AUC"),
                 ("H4", "fg", "agesex", "IPA"), ("H4", "fg_spline", "agesex", "IPA"),
                 ("H4", "csc", "agesex", "IPA"), ("H4", "deephit", "agesex", "IPA"),
                 ("H5", "csc", "fg", "IPA"), ("H5", "csc", "fg", "AUC")]


def row_label(h, m, r, met):
    return f"{h}  {MNAME[m]} vs {MNAME[r]} ({met})"


def fig_contrasts(con, out, name):
    fig, axs = plt.subplots(1, 2, figsize=(W2, 3.9), sharey=True, sharex=True)
    fig.subplots_adjust(left=0.33, right=0.99, wspace=0.08, bottom=0.14, top=0.86)
    n = len(CONTRAST_ROWS)
    for j, cn in enumerate(["cv", "cancer"]):
        ax = axs[j]
        ax.axvspan(-1, 1, color="#f2f2f2", zorder=0)
        ax.axvline(0, color=INK2, lw=0.7)
        for i, (h, m, r, met) in enumerate(CONTRAST_ROWS):
            y = n - 1 - i
            for t, dy, filled in [(120, 0.15, True), (60, -0.15, False)]:
                x = con[(con.cause == cn) & (con.time == t) & (con.h == h) & (con.model == m) & (con.ref == r) & (con.metric == met)]
                if not len(x):
                    continue
                x = x.iloc[0]
                k = 100 if met == "AUC" else 1
                ax.plot([k * x.lower, k * x.upper], [y + dy, y + dy], color=INK, lw=1.2)
                ax.plot(k * x.est, y + dy, "o", ms=4.5, color=INK, mfc=INK if filled else "white", mew=1.1, zorder=3)
        ax.set_yticks(range(n))
        ax.set_yticklabels([row_label(*c) for c in CONTRAST_ROWS][::-1])
        ax.grid(axis="y", visible=False)
        ax.set_title(CNAME[cn], loc="left")
        ax.set_xlabel("Difference, model minus reference\n(IPA points; AUC × 100)")
    axs[1].legend(handles=[Line2D([], [], marker="o", ls="", color=INK, ms=4.5, label="10 years (primary)"),
                           Line2D([], [], marker="o", ls="", color=INK, mfc="white", ms=4.5, label="5 years"),
                           plt.Rectangle((0, 0), 1, 1, fc="#f2f2f2", label="±1 point (no practical difference)")],
                  loc="lower right", bbox_to_anchor=(1, 1.07), ncol=3)
    save(fig, out, name)


def lower_half_deaths(D, pre, time_):
    """deaths by the horizon among people below the median fine-gray predicted risk
    (imputation 1): how much evidence the shaded part of the calibration plot rests on"""
    o = pd.read_csv(os.path.join(D, "v2_03_oof", "oof_imp01.csv")).merge(
        pre[["SEQN", "event", "followup_months"]], on="SEQN")
    out = {}
    for cn, c in (("cv", 1), ("cancer", 2)):
        p = o[f"fg_{cn}_{time_}"]
        out[cn] = int(((p <= p.median()) & (o.event == c) & (o.followup_months <= time_)).sum())
    return out


def fig_calibration(cal, cs, out, time_, name, low=None):
    """log axes: half of the cohort sits below 1% predicted risk, which a linear axis
    squeezes into the corner. the ticks on the x axis mark the deciles of predicted risk.
    the bottom decile holds 0-3 deaths per cause, so the curve starts at the 10th
    percentile, and the lower half of predictions (about 25 deaths) is shaded so the
    log scale does not make that sparse region look as solid as the rest"""
    fig, axs = plt.subplots(2, 5, figsize=(W2, 3.7))
    ticks = [0.1, 0.3, 1, 3, 10, 30]
    for i, cn in enumerate(["cv", "cancer"]):
        sub = cal[(cal.cause == cn) & (cal.time == time_)]
        lo = 0.05
        hi = 100 * max(sub.predicted.max(), sub.observed.max()) * 1.3
        for j, m in enumerate(MODELS):
            ax = axs[i, j]
            c = sub[sub.model == m].sort_values("pct")
            med = 100 * c[c.pct == 50].predicted.iloc[0]
            ax.axvspan(lo, med, color="#f2f2f2", zorder=0, lw=0)
            ax.plot([lo, hi], [lo, hi], color=INK2, lw=0.7, ls="--")
            c = c[c.pct >= 10]
            ax.plot(100 * c.predicted, 100 * c.observed, color=COL[m], ls="-" if FILLED[m] else (0, (3, 1.5)))
            s = cs[(cs.model == m) & (cs.cause == cn) & (cs.time == time_)].iloc[0]
            ax.text(0.04, 0.96, f"O/E {s.OE:.2f}\nICI {100 * s.ICI:.2f}", transform=ax.transAxes, va="top", fontsize=6.5)
            dec = c[c.pct.isin(range(10, 100, 10))].predicted * 100
            ax.plot(dec, np.full(len(dec), lo * 1.15), "|", color=INK2, ms=5, mew=0.8)
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
            t = [x for x in ticks if lo <= x <= hi]
            ax.set_xticks(t); ax.set_xticklabels([f"{x:g}" for x in t])
            ax.set_yticks(t); ax.set_yticklabels([f"{x:g}" for x in t] if j == 0 else [])
            ax.minorticks_off()
            if i == 0:
                ax.set_title(MNAME[m], fontsize=7.5)
            if j == 0:
                ax.set_ylabel(f"{CNAME[cn]}\nobserved (%)")
            if i == 1:
                ax.set_xlabel("Predicted (%)")
    fig.tight_layout(w_pad=0.4, h_pad=1.6, rect=(0, 0.07, 1, 1))
    note = (f" ({low['cv']} cardiovascular and {low['cancer']} cancer deaths there, Fine-Gray, imputation 1)"
            if low else "")
    fig.text(0.01, 0.0, f"Shaded: lower half of predicted risks{note}.\n"
             "Ticks: deciles of predicted risk. Curves start at the 10th percentile. ICI in percentage points (ICI × 100).",
             fontsize=6.5, color=INK2)
    save(fig, out, name)


def fig_importance(ps, out):
    """age is 10-20 times larger than anything else, so it gets its own narrow axis
    to the right of each panel; everything else shares one linear scale.
    each predictor is a band (alternate bands shaded) and the five models sit on
    their own line inside it, always in the same order, so no two points overlap"""
    keep = ps[ps.model.isin(MODELS)]
    fig = plt.figure(figsize=(W2, 5.2))
    gs = fig.add_gridspec(1, 5, width_ratios=[3.2, 0.9, 1.25, 3.2, 0.9], wspace=0.08,
                          left=0.205, right=0.975, bottom=0.09, top=0.89)
    step = 0.16                       # vertical gap between models inside a band
    for col, cn in [(0, "cv"), (3, "cancer")]:
        ax, axa = fig.add_subplot(gs[0, col]), fig.add_subplot(gs[0, col + 1])
        s = keep[keep.cause == cn]
        order = s[s.model == "fg"].set_index("group").ipa_points.drop(["glycaemia", "age"]).sort_values(ascending=False).index.tolist()
        order = order[:11] + ["glycaemia"]
        n = len(order) + 1
        for a_ in (ax, axa):
            for j in range(n):
                if j % 2 == (n - 1) % 2:          # shade age's band and every other one
                    a_.axhspan(j - 0.5, j + 0.5, color="#f3f3f3", lw=0, zorder=0)
        for k, m in enumerate(MODELS):
            off = (2 - k) * step              # first model at the top of each band
            r = s[(s.model == m) & (s.group == "age")]
            axa.plot([0, r.ipa_points.iloc[0]], [n - 1 + off] * 2, color=COL[m], lw=0.6, alpha=0.5, zorder=2)
            marker(axa, r.ipa_points.iloc[0], n - 1 + off, m, size=3.6)
            for i, g in enumerate(order):
                r = s[(s.model == m) & (s.group == g)]
                if len(r) and not (m == "agesex" and g != "sex"):
                    v, y = r.ipa_points.iloc[0], n - 2 - i + off
                    ax.plot([0, v], [y, y], color=COL[m], lw=0.6, alpha=0.5, zorder=2)
                    marker(ax, v, y, m, size=3.6)
        labels = [PNAME[g].split(" (")[0] for g in ["age"] + order]
        for a_ in (ax, axa):
            a_.set_ylim(-0.5, n - 0.5)
            a_.set_yticks(range(n))
            a_.tick_params(axis="y", length=0)
            a_.grid(axis="y", visible=False)
            a_.axvline(0, color=INK2, lw=0.7)
        ax.set_yticklabels(labels[::-1])
        axa.set_yticklabels([])
        axa.set_xlim(0, 24); axa.set_xticks([0, 10, 20])
        axa.spines["left"].set_linestyle((0, (2, 2)))
        ax.axvline(1, color=INK2, lw=0.6, ls=":")
        ax.set_xlim(-0.3, 3.6)
        ax.set_title(CNAME[cn], loc="left")
        ax.set_xlabel("10-year IPA lost when shuffled (points)")
        axa.set_title("age, own scale", fontsize=6.5, color=INK2)
    h = [Line2D([], [], marker="o", ls="", color=COL[m], mfc=COL[m] if FILLED[m] else "white", mew=1.2,
                ms=5, label=MNAME[m]) for m in MODELS]
    fig.legend(handles=h, loc="upper left", ncol=5, bbox_to_anchor=(0.0, 1.0), columnspacing=1.0, handletextpad=0.3)
    save(fig, out, "fig4_importance")


def load_shap(D, players="single"):
    S = {m: pd.read_csv(os.path.join(D, "v2_08_importance", f"shap_{m}_{players}.csv")) for m in ("fg", "csc", "deephit")}
    X = pd.read_csv(os.path.join(D, "v2_08_importance", "explained_sample.csv"))
    return S, X


def fig_beeswarm(S, X, out):
    xs = X.set_index("SEQN")
    fig, axs = plt.subplots(2, 3, figsize=(W2, 5.6), sharex="row")
    fig.subplots_adjust(left=0.2, right=0.88, wspace=0.12, hspace=0.25, bottom=0.08, top=0.93)
    rng = np.random.default_rng(1)
    cmap = plt.get_cmap("Blues")
    for i, cn in enumerate(["cv", "cancer"]):
        order = S["fg"][S["fg"].cause == cn][PRED].abs().mean().sort_values(ascending=False).index[:10].tolist()
        for j, m in enumerate(["fg", "csc", "deephit"]):
            ax = axs[i, j]
            s = S[m][S[m].cause == cn]
            xv = xs.loc[s.SEQN]
            for k, v in enumerate(order):
                y = len(order) - 1 - k
                val = 100 * s[v].values
                if v == "race_ethnicity":           # nominal: no order to colour by
                    c = "#9e9e9e"
                elif v in CATS:
                    codes = pd.Categorical(xv[v], categories=LEVELS[v]).codes
                    c = cmap(0.35 + 0.6 * codes / max(1, len(LEVELS[v]) - 1))
                else:
                    r = pd.Series(xv[v].values).rank(pct=True).values
                    c = cmap(0.25 + 0.75 * r)
                ax.scatter(val, y + rng.uniform(-0.3, 0.3, len(val)), s=2, c=c, lw=0, rasterized=True)
            ax.axvline(0, color=INK2, lw=0.6)
            ax.set_yticks(range(len(order)))
            ax.set_yticklabels([PNAME[v].split(" (")[0] for v in order][::-1] if j == 0 else [])
            ax.grid(axis="y", visible=False)
            ax.set_title(f"{CNAME[cn]}" if j == 0 else "", loc="left", fontweight="bold")
            if i == 0:
                ax.text(0.5, 1.13, MNAME[m], transform=ax.transAxes, ha="center", fontsize=8)
    fig.supxlabel("SHAP value (percentage points of 10-year risk)", fontsize=7.5, y=0.015)
    sm = plt.cm.ScalarMappable(cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", [cmap(0.25), cmap(1.0)]))
    cb = fig.colorbar(sm, cax=fig.add_axes([0.9, 0.4, 0.015, 0.2]), ticks=[0, 1])
    cb.ax.set_yticklabels(["low", "high"])
    cb.set_label("Predictor value (rank; ordered categories in listed order;\nrace/ethnicity in gray, no order)", fontsize=6)
    save(fig, out, "figS5_shap_beeswarm")


def fig_dependence(S, X, out):
    xs = X.set_index("SEQN")
    vars_ = ["age", "serum_creatinine", "poverty_ratio", "systolic_bp", "bmi", "hba1c"]
    fig, axs = plt.subplots(2, len(vars_), figsize=(W2, 3.8))
    fig.subplots_adjust(left=0.09, right=0.99, wspace=0.55, hspace=0.3, bottom=0.12, top=0.9)
    short = {"age": "Age (years)", "serum_creatinine": "Creatinine (mg/dL)", "poverty_ratio": "Poverty-income ratio",
             "systolic_bp": "Systolic BP (mmHg)", "bmi": "BMI (kg/m²)", "hba1c": "HbA1c (%)"}
    for i, cn in enumerate(["cv", "cancer"]):
        for j, v in enumerate(vars_):
            ax = axs[i, j]
            hi = np.nanpercentile(xs[v], 99.5)
            for m in ("fg", "csc", "deephit"):
                s = S[m][S[m].cause == cn]
                x = xs.loc[s.SEQN, v].values
                ok = x <= hi
                ax.scatter(x[ok], 100 * s[v].values[ok], s=1.5, color=COL[m], lw=0, alpha=0.5, rasterized=True)
            ax.axhline(0, color=INK2, lw=0.6)
            if i == 1:
                ax.set_xlabel(short[v], fontsize=6.5)
            if j == 0:
                ax.set_ylabel(f"{CNAME[cn].split()[0]}\nSHAP (points)")
    model_legend(axs[0, 0], ["fg", "csc", "deephit"], loc="lower left", ncol=3, bbox_to_anchor=(0, 1.04))
    save(fig, out, "figS6_shap_dependence")


def fig_individual(S, X, pre, out):
    """one person, the three models, 10-year cardiovascular risk. the person is chosen by
    rule (not by eye): creatinine 0.6-1.3 mg/dL, every continuous predictor inside the
    cohort's 1st-99th percentile, fine-gray risk closest to the sample's 90th percentile"""
    xs = X.set_index("SEQN")
    fg = S["fg"][S["fg"].cause == "cv"].set_index("SEQN")
    ok = xs.serum_creatinine.between(0.6, 1.3)
    for v in CONT:
        lo, hi = np.nanpercentile(pre[v], [1, 99])
        ok &= xs[v].between(lo, hi)
    cand = fg.loc[xs.index[ok]]
    target = np.percentile(fg.fx, 90)
    seqn = (cand.fx - target).abs().idxmin()
    p = xs.loc[seqn]
    say(f"individual figure: SEQN {seqn}, serum creatinine {p.serum_creatinine:.2f} mg/dL "
        f"(rule: 0.6-1.3 and all continuous predictors within the 1st-99th percentile) -- check passed")
    rows = []
    for m in ("fg", "csc", "deephit"):
        r = S[m][(S[m].cause == "cv") & (S[m].SEQN == seqn)].iloc[0]
        rows.append(r)
    order = pd.Series({v: abs(rows[0][v]) for v in PRED}).sort_values(ascending=False).index[:10].tolist()

    def val(v):
        x = p[v]
        if v in CONT:
            return f"{x:.1f}" if v != "serum_creatinine" else f"{x:.2f}"
        if v in BIN:
            return "yes" if int(round(x)) == 1 else "no"
        return str(x)
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.9), sharey=True, sharex=True)
    for ax, m, r in zip(axs, ("fg", "csc", "deephit"), rows):
        vals = [100 * r[v] for v in order]
        y = np.arange(len(order))[::-1]
        ax.barh(y, vals, height=0.62, color=[COL[m] if v > 0 else "#bdbdbd" for v in vals],
                edgecolor="white", lw=1)
        ax.axvline(0, color=INK2, lw=0.6)
        ax.set_title(f"{MNAME[m]}\nbaseline {100 * r.base:.1f}% → this person {100 * r.fx:.1f}%", loc="left", fontsize=7)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Contribution (percentage points)")
    axs[0].set_yticks(np.arange(len(order))[::-1])
    axs[0].set_yticklabels([f"{PNAME[v].split(' (')[0]} = {val(v)}" for v in order])
    fig.tight_layout()
    save(fig, out, "figS7_individual")
    return seqn


def fig_sensitivity(sens, main, out):
    an = [("main", "Main analysis", "o", True), ("complete_case", "Complete cases", "o", False),
          ("winsorised", "Winsorised predictors", "s", False), ("imp20", "20 imputations (regression models)", "^", False)]
    fig, axs = plt.subplots(1, 2, figsize=(W2, 4.2), sharey=True, sharex=True)
    fig.subplots_adjust(left=0.33, right=0.99, wspace=0.08, bottom=0.13, top=0.86)
    n = len(CONTRAST_ROWS)
    for j, cn in enumerate(["cv", "cancer"]):
        ax = axs[j]
        ax.axvspan(-1, 1, color="#f2f2f2", zorder=0)
        ax.axvline(0, color=INK2, lw=0.7)
        for i, (h, m, r, met) in enumerate(CONTRAST_ROWS):
            y = n - 1 - i
            for k, (a, _, mk, filled) in enumerate(an):
                src = main if a == "main" else sens[sens.analysis == a]
                x = src[(src.cause == cn) & (src.time == 120) & (src.h == h) & (src.model == m) & (src.ref == r) & (src.metric == met)]
                if not len(x):
                    continue
                x = x.iloc[0]
                yy = y + 0.3 - 0.2 * k
                sc = 100 if met == "AUC" else 1
                ax.plot([sc * x.lower, sc * x.upper], [yy, yy], color=INK if a == "main" else INK2, lw=1)
                ax.plot(sc * x.est, yy, mk, ms=4, color=INK, mfc=INK if filled else "white", mew=1, zorder=3)
        ax.set_yticks(range(n))
        ax.set_yticklabels([row_label(*c) for c in CONTRAST_ROWS][::-1])
        ax.grid(axis="y", visible=False)
        ax.set_title(CNAME[cn], loc="left")
        ax.set_xlabel("Difference at 10 years\n(IPA points; AUC × 100)")
    axs[1].legend(handles=[Line2D([], [], marker=mk, ls="", color=INK, mfc=INK if f else "white", ms=4, label=l)
                           for _, l, mk, f in an], loc="lower right", bbox_to_anchor=(1, 1.07), ncol=4)
    save(fig, out, "figS4_sensitivity")


def fig_temporal(tp, h6, out):
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.6), gridspec_kw={"width_ratios": [1, 1, 1.5]})
    for ax, cn in zip(axs[:2], ["cv", "cancer"]):
        for k, m in enumerate(MODELS[::-1]):
            r = tp[(tp.model == m) & (tp.cause == cn) & (tp.metric == "AUC")].iloc[0]
            ax.plot([r.lower, r.upper], [k, k], color=COL[m], lw=1.5)
            marker(ax, r.est, k, m)
        ax.set_yticks(range(len(MODELS)))
        ax.set_yticklabels([MNAME[m] for m in MODELS[::-1]] if cn == "cv" else [])
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{CNAME[cn]}\nscored on 2011–2014", loc="left")
        ax.set_xlabel("5-year AUC")
    ax = axs[2]
    ax.axvspan(-1, 1, color="#f2f2f2", zorder=0)
    ax.axhspan(-1, 1, color="#f2f2f2", zorder=0)
    h6 = h6.copy()
    a_ = h6.metric == "AUC"
    h6.loc[a_, ["cv_est", "temporal_est"]] *= 100
    ax.axvline(0, color=INK2, lw=0.6); ax.axhline(0, color=INK2, lw=0.6)
    for cn, mk in [("cv", "o"), ("cancer", "s")]:
        x = h6[h6.cause == cn]
        ax.plot(x.cv_est, x.temporal_est, mk, ms=4, color=INK, mfc="white", mew=1, ls="")
    lim = max(abs(h6.cv_est).max(), abs(h6.temporal_est).max()) * 1.15
    ax.plot([-lim, lim], [-lim, lim], color=INK2, lw=0.6, ls="--")
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.set_xlabel("Cross-validation, 5 years"); ax.set_ylabel("Temporal validation, 5 years")
    ax.text(0.98, 0.02, "IPA points; AUC × 100", transform=ax.transAxes, ha="right", fontsize=6, color=INK2)
    ax.set_title("Registered contrasts (H6)\nmodel minus reference", loc="left")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=INK, mfc="white", label="Cardiovascular"),
                       Line2D([], [], marker="s", ls="", color=INK, mfc="white", label="Cancer")], loc="upper left")
    fig.tight_layout()
    save(fig, out, "figS3_temporal")


def fig_subgroups(sg, out):
    """the registered question for subgroups is calibration, so this shows O/E;
    AUC and IPA by subgroup are in Table S8. same layout as figure 4: one band per
    subgroup level, models on fixed lines inside it, a line from O/E = 1 to each
    point; a rule separates sex, age group and race/ethnicity"""
    sg = sg[(sg.time == 120)]
    levels = [("sex", "Male"), ("sex", "Female"), ("age_group", "<50"), ("age_group", "50-64"), ("age_group", "65+"),
              ("race_ethnicity", "NH White"), ("race_ethnicity", "NH Black"), ("race_ethnicity", "Mexican American"),
              ("race_ethnicity", "Other Hispanic"), ("race_ethnicity", "Other/Multi")]
    n = len(levels)
    step = 0.16
    fig, axs = plt.subplots(1, 2, figsize=(W2, 4.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.40, right=0.98, wspace=0.08, bottom=0.13, top=0.89)
    fig.text(0.40, 0.01, "O/E: observed / predicted risk (point estimates); above 1 = the model underpredicts.",
             fontsize=6.5, color=INK2)
    for ax, cn in zip(axs, ["cv", "cancer"]):
        for i in range(n):
            if i % 2 == 0:
                ax.axhspan(n - 1 - i - 0.5, n - 1 - i + 0.5, color="#f3f3f3", lw=0, zorder=0)
        for i in range(1, n):
            if levels[i][0] != levels[i - 1][0]:
                ax.axhline(n - 1 - i + 0.5, color=INK2, lw=0.7, zorder=1)
        for i, (g, l) in enumerate(levels):
            y = n - 1 - i
            for k, m in enumerate(MODELS):
                r = sg[(sg.subgroup == g) & (sg.level == l) & (sg.cause == cn) & (sg.model == m)]
                if len(r):
                    v, yy = r.OE.iloc[0], y + (2 - k) * step
                    ax.plot([1, v], [yy, yy], color=COL[m], lw=0.6, alpha=0.5, zorder=2)
                    marker(ax, v, yy, m, size=3.6)
        lab = []
        for g, l in levels:
            r = sg[(sg.subgroup == g) & (sg.level == l)]
            ev = {c: int(r[r.cause == c].events.iloc[0]) for c in ("cv", "cancer")}
            lab.append(f"{l} (n = {int(r.n.iloc[0]):,}; deaths {ev['cv']} CV / {ev['cancer']} cancer)")
        ax.set_ylim(-0.5, n - 0.5)
        ax.set_yticks(range(n))
        ax.tick_params(axis="y", length=0)
        if cn == "cv":
            ax.set_yticklabels(lab[::-1], fontsize=6.5)
        ax.grid(axis="y", visible=False)
        ax.set_title(CNAME[cn], loc="left")
        ax.axvline(1, color=INK2, lw=0.7)
        ax.set_xscale("log")
        ax.set_xticks([0.5, 0.67, 1, 1.5]); ax.set_xticklabels(["0.5", "0.67", "1", "1.5"]); ax.minorticks_off()
        ax.set_xlabel("10-year O/E")
    h = [Line2D([], [], marker="o", ls="", color=COL[m], mfc=COL[m] if FILLED[m] else "white", mew=1.2,
                ms=5, label=MNAME[m]) for m in MODELS]
    fig.legend(handles=h, loc="upper left", ncol=5, bbox_to_anchor=(0.0, 1.0), columnspacing=1.0, handletextpad=0.3)
    save(fig, out, "figS8_subgroups")


def fig_hr_vs_shap(coef, S, out):
    """the thesis compared deephit shap with fine-gray |HR - 1|. this shows why that
    comparison mixes two things: the ranking changes with the metric even within
    fine-gray itself"""
    fg = coef[(coef.model == "fine_gray")]
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.9))
    for ax, cn in zip(axs, ["cv", "cancer"]):
        c = fg[fg.cause == cn].copy()
        c["pred"] = c.term.apply(lambda t: next(v for v in PRED if t.startswith(v)))
        hr = c.groupby("pred").HR_step.apply(lambda x: (x - 1).abs().max())
        sh_fg = S["fg"][S["fg"].cause == cn][PRED].abs().mean()
        sh_dh = S["deephit"][S["deephit"].cause == cn][PRED].abs().mean()
        r_hr, r_fg, r_dh = hr.rank(ascending=False), sh_fg.rank(ascending=False), sh_dh.rank(ascending=False)
        ax.plot([1, 19], [1, 19], color=INK2, lw=0.6, ls="--")
        ax.plot(r_hr[PRED], r_fg[PRED], "o", ms=4.5, color=COL["fg"], ls="", label="Fine-Gray SHAP")
        ax.plot(r_hr[PRED], r_dh[PRED], "o", ms=4.5, color=COL["deephit"], mfc="white", mew=1.1, ls="", label="DeepHit SHAP")
        for v in r_hr[PRED].sort_values().index[:3]:
            ax.annotate(PNAME[v].split(" (")[0], (r_hr[v], r_fg[v]), xytext=(5, 2), textcoords="offset points", fontsize=6)
        rho1, rho2 = spearmanr(r_hr[PRED], r_fg[PRED])[0], spearmanr(r_hr[PRED], r_dh[PRED])[0]
        ax.text(0, 1.02, f"Spearman with the |HR − 1| ranking:\nFine-Gray SHAP {rho1:.2f}, DeepHit SHAP {rho2:.2f}",
                transform=ax.transAxes, fontsize=6.5, color=INK2)
        ax.set_xlim(0.5, 19.5); ax.set_ylim(19.5, -0.3)
        ax.set_xticks([1, 5, 10, 15, 19]); ax.set_yticks([1, 5, 10, 15, 19])
        ax.set_xlabel("Rank by Fine-Gray |HR − 1| (per step in Table S6)")
        ax.set_ylabel("Rank by mean |SHAP|")
        ax.set_title(CNAME[cn], loc="left", pad=24)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper left", ncol=2, bbox_to_anchor=(0.01, 1.0))
    save(fig, out, "figS9_hr_vs_shap")


# --- tables -------------------------------------------------------------------------
def table1(pre):
    groups = [("All", pre)] + [(n, pre[pre.event == e]) for e, n in
                               [(0, "Alive / censored"), (1, "Cardiovascular death"), (2, "Cancer death"), (3, "Other death")]]
    rows = [{"Characteristic": "Participants, n", **{g: f"{len(d):,}" for g, d in groups}}]
    rows.append({"Characteristic": "Follow-up, months, median (reverse Kaplan-Meier)",
                 "All": f"{median_followup(pre.followup_months.values, pre.event.values):.0f}"})
    rows.append({"Characteristic": "Time to death or censoring, months, median (IQR)",
                 **{g: f"{d.followup_months.median():.0f} ({d.followup_months.quantile(.25):.0f}–{d.followup_months.quantile(.75):.0f})"
                    for g, d in groups}})
    dec = {"poverty_ratio": 2, "serum_creatinine": 2, "serum_glucose": 0, "hba1c": 1}
    for v in CONT:
        skew = v in ("poverty_ratio", "serum_creatinine", "serum_glucose", "hba1c")
        r = {"Characteristic": PNAME[v] + (", median (IQR)" if skew else ", mean (SD)")}
        for g, d in groups:
            x = d[v].dropna()
            k = dec.get(v, 1)
            r[g] = (f"{x.median():.{k}f} ({x.quantile(.25):.{k}f}–{x.quantile(.75):.{k}f})" if skew
                    else f"{x.mean():.1f} ({x.std():.1f})")
        r["Missing, %"] = f"{100 * pre[v].isna().mean():.1f}"
        rows.append(r)
    for v in BIN:
        r = {"Characteristic": PNAME[v] + ", n (%)"}
        for g, d in groups:
            x = d[v].dropna()
            r[g] = f"{int(x.sum()):,} ({100 * x.mean():.1f})"
        r["Missing, %"] = f"{100 * pre[v].isna().mean():.1f}"
        rows.append(r)
    for v in CATS:
        rows.append({"Characteristic": PNAME[v] + ", n (%)", "Missing, %": f"{100 * pre[v].isna().mean():.1f}"})
        for l in LEVELS[v]:
            r = {"Characteristic": "    " + l}
            for g, d in groups:
                x = d[v].dropna()
                r[g] = f"{int((x == l).sum()):,} ({100 * (x == l).mean():.1f})"
            rows.append(r)
    return pd.DataFrame(rows).fillna("")


def table_temporal_sets(pre):
    """table s18: the temporal training and test sets (and the cycles left out), observed values"""
    sets = [("Training, 2005–2010", ["2005-2006", "2007-2008", "2009-2010"]),
            ("Test, 2011–2014", ["2011-2012", "2013-2014"]),
            ("Not used, 2015–2018", ["2015-2016", "2017-2018"])]
    groups = [(n, pre[pre.cycle.isin(c)]) for n, c in sets]
    rows = [{"Characteristic": "Participants, n", **{g: f"{len(d):,}" for g, d in groups}}]
    rows.append({"Characteristic": "Follow-up, months, median (reverse Kaplan-Meier)",
                 **{g: f"{median_followup(d.followup_months.values, d.event.values):.0f}" for g, d in groups}})
    rows.append({"Characteristic": "Followed for 5 years or died before, %",
                 **{g: f"{100 * ((d.followup_months >= 60) | (d.event > 0)).mean():.1f}" for g, d in groups}})
    for e, n in [(1, "Cardiovascular deaths"), (2, "Cancer deaths"), (3, "Other deaths")]:
        rows.append({"Characteristic": n + " within 5 years, n (%)",
                     **{g: f"{int(((d.event == e) & (d.followup_months <= 60)).sum()):,} "
                           f"({100 * ((d.event == e) & (d.followup_months <= 60)).mean():.1f})" for g, d in groups}})
        rows.append({"Characteristic": n + " over all follow-up, n",
                     **{g: f"{int((d.event == e).sum()):,}" for g, d in groups}})
    dec = {"poverty_ratio": 2, "serum_creatinine": 2, "serum_glucose": 0, "hba1c": 1}
    miss = lambda v: " / ".join(f"{100 * d[v].isna().mean():.1f}" for _, d in groups)
    for v in CONT:
        skew = v in ("poverty_ratio", "serum_creatinine", "serum_glucose", "hba1c")
        r = {"Characteristic": PNAME[v] + (", median (IQR)" if skew else ", mean (SD)")}
        for g, d in groups:
            x = d[v].dropna(); k = dec.get(v, 1)
            r[g] = (f"{x.median():.{k}f} ({x.quantile(.25):.{k}f}–{x.quantile(.75):.{k}f})" if skew
                    else f"{x.mean():.1f} ({x.std():.1f})")
        r["Missing, % (training / test / not used)"] = miss(v)
        rows.append(r)
    for v in BIN:
        r = {"Characteristic": PNAME[v] + ", n (%)"}
        for g, d in groups:
            x = d[v].dropna()
            r[g] = f"{int(x.sum()):,} ({100 * x.mean():.1f})"
        r["Missing, % (training / test / not used)"] = miss(v)
        rows.append(r)
    for v in CATS:
        rows.append({"Characteristic": PNAME[v] + ", n (%)", "Missing, % (training / test / not used)": miss(v)})
        for l in LEVELS[v]:
            r = {"Characteristic": "    " + l}
            for g, d in groups:
                x = d[v].dropna()
                r[g] = f"{int((x == l).sum()):,} ({100 * (x == l).mean():.1f})"
            rows.append(r)
    return pd.DataFrame(rows).fillna("")


def term_name(t):
    """readable name of a model-matrix column of step 10"""
    m = re.match(r"ns\((\w+),.*\)(\d)$", t)
    if m:
        return f"{PNAME.get(m.group(1), m.group(1))}, spline basis {m.group(2)}"
    for v in CATS:
        if t.startswith(v) and t != v:
            return f"{PNAME[v]}: {t[len(v):]}"
    return PNAME.get(t, t)


def table_model_spec(rd, model):
    """tables s19 and s20: the full fine-gray model, per cause, relative to the reference person"""
    co = pd.read_csv(os.path.join(rd, "model_coefficients.csv"))
    bl = pd.read_csv(os.path.join(rd, "model_baseline.csv"))
    co = co[co.model == model]
    terms = list(dict.fromkeys(co.term))
    rows = []
    for t in terms:
        r = {"Term": term_name(t)}
        xr = co[co.term == t].x_ref.iloc[0]
        r["Reference value"] = f"{xr:.6g}"
        for cn in ["cv", "cancer"]:
            c = co[(co.term == t) & (co.cause == cn)].iloc[0]
            r[CNAME[cn] + ", coefficient"] = f"{c.coef:.6f}"
            r[CNAME[cn] + ", SE"] = f"{c.se:.6f}"
        rows.append(r)
    for t in (60, 120):
        r = {"Term": f"L_ref({t}): reference person's cumulative subdistribution hazard at {t // 12} years"}
        r2 = {"Term": f"Reference person's {t // 12}-year risk, %"}
        for cn in ["cv", "cancer"]:
            b = bl[(bl.model == model) & (bl.cause == cn) & (bl.time == t)].iloc[0]
            r[CNAME[cn] + ", coefficient"] = f"{b.L_ref:.6f}"
            r2[CNAME[cn] + ", coefficient"] = f"{100 * b.risk_ref:.3f}"
        rows += [r, r2]
    return pd.DataFrame(rows).fillna("")


def table_csc_spec(rd):
    """table s21: the full cause-specific cox model, relative to the reference person"""
    co = pd.read_csv(os.path.join(rd, "csc_coefficients.csv"))
    hz = pd.read_csv(os.path.join(rd, "csc_baseline_hazards.csv")).sort_values("month")
    causes = [("cv", "Cardiovascular death"), ("cancer", "Cancer death"), ("other", "Other death")]
    rows = []
    for t in dict.fromkeys(co.term):
        r = {"Term": term_name(t), "Reference value": f"{co[co.term == t].x_ref.iloc[0]:.6g}"}
        for cn, lab in causes:
            c = co[(co.term == t) & (co.cause == cn)].iloc[0]
            r[lab + ", coefficient"] = f"{c.coef:.6f}"
            r[lab + ", SE"] = f"{c.se:.6f}"
        rows.append(r)
    # reference person's risk from the monthly hazards (exp(-cumulative hazard), as in step 10)
    H = np.vstack([hz[f"H_ref_{cn}"].values for cn, _ in causes])
    dH = np.diff(H, axis=1)
    S_prev = np.exp(-H.sum(axis=0))[:-1]
    F = np.cumsum(S_prev * dH, axis=1)
    for t in (60, 120):
        r = {"Term": f"H_ref({t}): reference person's cumulative cause-specific hazard at {t // 12} years"}
        r2 = {"Term": f"Reference person's {t // 12}-year risk, %"}
        for k, (cn, lab) in enumerate(causes):
            r[lab + ", coefficient"] = f"{hz.loc[hz.month == t, f'H_ref_{cn}'].iloc[0]:.6f}"
            if k < 2:
                r2[lab + ", coefficient"] = f"{100 * F[k, t - 1]:.3f}"
        rows += [r, r2]
    return pd.DataFrame(rows).fillna("")


def table_performance(perf, cs):
    rows = []
    for cn in ["cv", "cancer"]:
        for t in (60, 120):
            for m in MODELS:
                p = perf[(perf.model == m) & (perf.cause == cn) & (perf.time == t)].set_index("metric")
                c = cs[(cs.model == m) & (cs.cause == cn) & (cs.time == t)].iloc[0]
                rows.append({"Cause": CNAME[cn], "Horizon": f"{t // 12} years", "Model": MNAME[m],
                             "IPA, % (95% CI)": fmt_ci(*p.loc["IPA", ["est", "lower", "upper"]], d=1),
                             "AUC (95% CI)": fmt_ci(*p.loc["AUC", ["est", "lower", "upper"]]),
                             "Brier (95% CI)": fmt_ci(*p.loc["Brier", ["est", "lower", "upper"]], d=4),
                             "Wolbers C (point estimate)": f"{p.loc['Cindex', 'est']:.3f}" if "Cindex" in p.index else "",
                             "SD between imputations, IPA (points) / AUC": f"{p.loc['IPA', 'sd_between']:.2f} / {p.loc['AUC', 'sd_between']:.4f}",
                             "O/E": f"{c.OE:.2f}", "ICI (×100)": f"{100 * c.ICI:.2f}"})
    return pd.DataFrame(rows)


def table_rank_agreement(ps, pa, shs):
    """RQ7: spearman correlation between the models' importance rankings.
    primary: permutation importance (fine-gray, fine-gray + splines, cause-specific
    cox, deephit; age + sex has only 2 predictors). secondary: kernelshap rankings
    between models, and shap against permutation within a model"""
    perm_models = ["fg", "fg_spline", "csc", "deephit"]
    shap_models = ["fg", "csc", "deephit"]
    rows = {}

    def put(section, label, cn, value):
        rows.setdefault((section, label), {})[CNAME[cn]] = value

    for cn in ["cv", "cancer"]:
        t = ps[(ps.cause == cn) & (ps.group != "glycaemia")].pivot(index="group", columns="model", values="increase")
        assert len(t) == len(PRED) and set(t.index) == set(PRED)
        for i, a in enumerate(perm_models):
            for b in perm_models[i + 1:]:
                put("Permutation importance, between models", f"{MNAME[a]} vs {MNAME[b]}", cn,
                    f"{spearmanr(t[a], t[b])[0]:.2f}")
        for m in perm_models:
            r = pa[(pa.cause == cn) & (pa.model == m) & (pa.group != "glycaemia")].pivot(index="group", columns="rep", values="increase")
            v = [spearmanr(r[x], r[y])[0] for j, x in enumerate(r.columns) for y in r.columns[j + 1:]]
            put("Permutation importance, between repeats of one model", MNAME[m], cn, f"{np.mean(v):.2f} ({min(v):.2f})")
        s = shs[(shs.cause == cn) & (shs.players == "single")].pivot(index="predictor", columns="model", values="mean_abs_shap")
        assert set(s.index) == set(PRED)
        for i, a in enumerate(shap_models):
            for b in shap_models[i + 1:]:
                put("Mean |SHAP|, between models", f"{MNAME[a]} vs {MNAME[b]}", cn, f"{spearmanr(s[a], s[b])[0]:.2f}")
        for m in shap_models:
            put("Mean |SHAP| vs permutation importance, same model", MNAME[m], cn,
                f"{spearmanr(s[m], t.loc[s.index, m])[0]:.2f}")
        for m in perm_models:
            put("Predictors whose shuffling increases the Brier score (of 19)", MNAME[m], cn, f"{int((t[m] > 0).sum())}")
    out = pd.DataFrame([{"Ranking": sec, "Comparison": lab, **v} for (sec, lab), v in rows.items()])
    return out[["Ranking", "Comparison", CNAME["cv"], CNAME["cancer"]]]


def tables_exploratory(ex):
    """tables S13-S16 from step 7c (post-hoc / exploratory, not registered)"""
    HZ = {60: "5 years", 120: "10 years"}
    out = []
    oe = pd.read_csv(os.path.join(ex, "oe_ci.csv"))
    oe = oe[oe.model.isin(MODELS)]
    rows = []
    for (cn, t), g in oe.groupby(["cause", "time"], sort=False):
        r = {"Cause": CNAME[cn], "Horizon": HZ[t]}
        for m in MODELS:
            x = g[g.model == m].iloc[0]
            r[MNAME[m]] = fmt_ci(x.OE, x.lower, x.upper, 2)
        rows.append(r)
    t13 = pd.DataFrame(rows)
    t13 = t13.iloc[sorted(range(len(t13)), key=lambda i: (t13.Cause[i] != CNAME["cv"], t13.Horizon[i] != "10 years"))]
    out.append(("Table S13. Observed/expected ratio with 95% CI (post-hoc). Standard error of log(O/E) from 500 bootstrap "
                "resamples of participants in each imputation, combined over 10 imputations with Rubin's rules", t13, "tableS13_oe_ci"))

    ic = pd.read_csv(os.path.join(ex, "ici_diff.csv"))
    rows = []
    for _, x in ic.iterrows():
        rows.append({"Cause": CNAME[x.cause], "Model": MNAME[x.model], "ICI (points)": f"{x.ICI:.2f}",
                     "Bootstrap bias of the ICI": f"{x.bootstrap_bias:+.2f}",
                     "Difference from Fine-Gray (95% CI)": "reference" if x.model == "fg"
                     else fmt_ci(x.diff_vs_fg, x.diff_lower, x.diff_upper, 2)})
    out.append(("Table S14. ICI at 10 years, imputation 1, in percentage points (post-hoc). Differences from Fine-Gray with "
                "basic bootstrap 95% CIs from 200 paired resamples. No interval is given for a single ICI: its upward bias "
                "is as large as the ICI itself for well-calibrated models", pd.DataFrame(rows), "tableS14_ici_diff"))

    sr = pd.read_csv(os.path.join(ex, "summed_risk.csv"))
    rows = [{"Model": MNAME[x.model], "Horizon": HZ[x.time],
             "Mean sum": f"{x.mean_sum:.3f}", "99th percentile": f"{x.p99_sum:.3f}", "Maximum": f"{x.max_sum:.2f}",
             "Sum above 1, n (%)": f"{int(x.n_over_1)} ({x.pct_over_1:.2f}%)"} for _, x in sr.iterrows()]
    out.append(("Table S15. Sum of the predicted cumulative incidences of cardiovascular, cancer and other death from "
                "separate Fine-Gray models, imputation 1, 36,773 participants (post-hoc; Bonneville et al. 2024)",
                pd.DataFrame(rows), "tableS15_summed_risk"))

    en = pd.read_csv(os.path.join(ex, "ensemble.csv"))
    ec = pd.read_csv(os.path.join(ex, "ensemble_contrasts.csv"))
    EN = {**MNAME, "deephit": "DeepHit (seed 1, registered fit)", "deephit_ensemble": "DeepHit, mean of 10 seeds",
          "deephit_ensemble_refit": "DeepHit, mean of 10 seeds (degenerate fit refitted)"}
    rows = []
    for (cn, t), g in en.groupby(["cause", "time"], sort=False):
        for _, x in g.iterrows():
            r = {"Cause": CNAME[cn], "Horizon": HZ[t], "Model": EN[x.model],
                 "IPA, %": f"{x.IPA:.2f}", "AUC": f"{x.AUC:.3f}", "O/E": f"{x.OE:.2f}", "ICI (points)": f"{x.ICI:.2f}"}
            if x.model == "deephit":
                r["IPA, %"] += f" (single seeds: mean {x.single_seed_IPA_mean:.2f}, SD {x.single_seed_IPA_sd:.2f})"
            c = ec[(ec.cause == cn) & (ec.time == t) & (ec.model == x.model) & (ec.reference == "fg")]
            for met, lab in [("IPA", "IPA difference from Fine-Gray, points"), ("AUC", "AUC difference from Fine-Gray")]:
                cm = c[c.metric == met]
                r[lab] = ("reference" if x.model == "fg" else "") if cm.empty else f"{fmt_ci(cm['diff'].iloc[0], cm.lower.iloc[0], cm.upper.iloc[0], dec(met) if met == 'AUC' else 2)}; {cm['class'].iloc[0]}"
            rows.append(r)
    t16 = pd.DataFrame(rows)
    t16 = t16.iloc[sorted(range(len(t16)), key=lambda i: (t16.Cause[i] != CNAME["cv"], t16.Horizon[i] != "10 years", i))]
    out.append(("Table S16. DeepHit ensemble, imputation 1 (exploratory): the 10 training seeds averaged per person. "
                "Paired differences from Fine-Gray with 95% CIs and the registered classes; one imputation, so the "
                "intervals leave out between-imputation variation", t16, "tableS16_ensemble"))
    return out


def table_tuning_layers(files):
    rows = []
    for f in files:
        t = pd.read_csv(f)
        t = t[t.state == "COMPLETE"]
        best = t.value.min()
        r = {"Fold": os.path.basename(f).replace("tuning_fold", "").replace(".csv", ""),
             "Best trial": f"{int(t.loc[t.value.idxmin(), 'params_num_layers'])} layers"}
        for L in range(1, 7):
            g = t[t.params_num_layers == L]
            r[f"{L} layer{'s' if L > 1 else ''}"] = "not tried" if g.empty else f"{(g.value.min() - best) * 1e4:.2f} ({len(g)})"
        rows.append(r)
    return pd.DataFrame(rows)


def fit_spread(D):
    """post hoc check (reviewer question): prediction spread of every deephit fit, as used
    by 04 --part refit_degenerate. per fit (imputation or seed file x fold): sd of the
    10-year predicted risk in its test fold, divided by the median sd over all fit records,
    for each cause. the rule flags a fit when either ratio is below 0.1. imputation 1 with
    seed 1 is the same fit in the imputation set and the seed set (identical files), so it
    enters the median as the rule did but is plotted once: 95 distinct fits."""
    dh = os.path.join(D, "v2_04_deephit_km")
    files = [(f"oof_imp{m:02d}.csv", "imputations", m, m) for m in range(1, 11)] + \
            [(os.path.join("seeds", f"oof_seed{s:02d}.csv"), "seeds", 1, s) for s in range(1, 11)]
    rows = []
    for rel, st, m, s in files:
        f = os.path.join(dh, rel)
        if not os.path.exists(f):
            return None
        for k, g in pd.read_csv(f).groupby("fold"):
            rows.append({"set": st, "imp": m, "seed": s, "fold": int(k),
                         "sd_cv": g.deephit_cv_120.std(), "sd_cancer": g.deephit_cancer_120.std()})
    d = pd.DataFrame(rows)
    d["ratio_cv"] = d.sd_cv / d.sd_cv.median()
    d["ratio_cancer"] = d.sd_cancer / d.sd_cancer.median()
    d["failed"] = (d.ratio_cv < 0.1) | (d.ratio_cancer < 0.1)
    # one row per distinct fit: drop the seed-set copy of imputation 1, seed 1
    return d[~((d.set == "seeds") & (d.seed == 1))].reset_index(drop=True)


def fig_fit_spread(sp, out):
    fig, ax = plt.subplots(figsize=(W1, 1.9))
    rng = np.random.RandomState(1)
    for i, (cn, col) in enumerate([("cv", "ratio_cv"), ("cancer", "ratio_cancer")]):
        y = i + rng.uniform(-0.18, 0.18, len(sp))
        ok = ~sp.failed
        ax.plot(sp[col][ok], y[ok], "o", ms=3.2, color=COL["deephit"], alpha=0.6, mec="none")
        ax.plot(sp[col][~ok], y[~ok], "o", ms=5, mfc="white", mec=INK, mew=1.1, zorder=3)
    ax.axvline(0.1, color=INK2, ls="--", lw=0.9)
    ax.text(0.105, 1.42, "rule: 10% of median", fontsize=7, color=INK2, va="center")
    lo = sp.loc[sp.failed, ["ratio_cv", "ratio_cancer"]].min().min()
    ax.set_xscale("log")
    ax.set_xlim(lo / 2, 2)
    ax.set_xticks([0.03, 0.1, 0.3, 1])
    ax.set_xticklabels(["0.03", "0.1", "0.3", "1"])
    ax.set_ylim(-0.5, 1.6)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Cardiovascular", "Cancer"])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("SD of 10-year predicted risk in the test fold / median over all fits")
    ok = (~sp.failed).sum()
    ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=3.2, color=COL["deephit"], alpha=0.6, mec="none",
                              label=f"Fits that learned (n = {ok})"),
                       Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec=INK, mew=1.1,
                              label=f"Failed fits (n = {sp.failed.sum()})")],
              loc="upper left", bbox_to_anchor=(0, -0.33), ncol=2, handletextpad=0.3, columnspacing=1.2)
    ax.set_title("Two DeepHit fits stand apart in prediction spread", loc="left")
    save(fig, out, "figS11_fit_spread")


def table_contrasts(con, hyp, seed, con_rf=None):
    """the seed SD (training noise, imputation 1) goes next to every deephit
    difference, as registered; the regression models do not depend on a seed.
    con_rf (post hoc, optional): the same contrasts with the two deephit fits that
    failed to learn refitted (04 --part refit_degenerate, 05 --dh-dir ..._refit),
    shown next to every deephit difference"""
    rows = []
    for (h, m, r, met) in CONTRAST_ROWS:
        for cn in ["cv", "cancer"]:
            for t in (120, 60):
                x = con[(con.cause == cn) & (con.time == t) & (con.h == h) & (con.model == m) & (con.ref == r) & (con.metric == met)]
                if not len(x):
                    continue
                x = x.iloc[0]
                v = hyp[(hyp.h == h) & (hyp.cause == cn) & (hyp.time == t)].verdict
                rows.append({"Hypothesis": h, "Contrast": f"{MNAME[m]} vs {MNAME[r]}",
                             "Metric": "IPA (points)" if met == "IPA" else "AUC",
                             "Cause": CNAME[cn], "Horizon": f"{t // 12} years",
                             "Difference (95% CI)": fmt_ci(x.est, x.lower, x.upper, d=dec(met)),
                             "DeepHit seed SD": (f"{seed.loc[(cn, t), met]:.{dec(met)}f}" if "deephit" in (m, r) else ""),
                             "Class": x["class"], "Hypothesis verdict": v.iloc[0] if len(v) else ""})
                if con_rf is not None:
                    y = con_rf[(con_rf.cause == cn) & (con_rf.time == t) & (con_rf.h == h) & (con_rf.model == m) & (con_rf.ref == r) & (con_rf.metric == met)]
                    dh = "deephit" in (m, r) and len(y)
                    rows[-1]["Failed fits refitted: difference (95% CI)"] = fmt_ci(y.iloc[0].est, y.iloc[0].lower, y.iloc[0].upper, d=dec(met)) if dh else ""
                    rows[-1]["Failed fits refitted: class"] = y.iloc[0]["class"] if dh else ""
    return pd.DataFrame(rows)


def table_posthoc_contrasts(con, alt, keep, alt_label):
    """post hoc sensitivity analyses next to the main contrasts: the registered
    contrasts in `keep` (a function of model and reference), main analysis vs the
    alternative run (alt), difference and class for each"""
    rows = []
    for (h, m, r, met) in CONTRAST_ROWS:
        if not keep(m, r):
            continue
        for cn in ["cv", "cancer"]:
            for t in (120, 60):
                sel = lambda d: d[(d.cause == cn) & (d.time == t) & (d.h == h) & (d.model == m) & (d.ref == r) & (d.metric == met)]
                x, y = sel(con), sel(alt)
                if not len(x) or not len(y):
                    continue
                x, y = x.iloc[0], y.iloc[0]
                rows.append({"Hypothesis": h, "Contrast": f"{MNAME[m]} vs {MNAME[r]}",
                             "Metric": "IPA (points)" if met == "IPA" else "AUC",
                             "Cause": CNAME[cn], "Horizon": f"{t // 12} years",
                             "Main: difference (95% CI)": fmt_ci(x.est, x.lower, x.upper, d=dec(met)),
                             "Main: class": x["class"],
                             f"{alt_label}: difference (95% CI)": fmt_ci(y.est, y.lower, y.upper, d=dec(met)),
                             f"{alt_label}: class": y["class"]})
    return pd.DataFrame(rows)


def to_md(df, title):
    cols = list(df.columns)
    s = [f"### {title}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        s.append("| " + " | ".join(str(r[c]).replace("|", "/") for c in cols) + " |")
    return "\n".join(s) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(HERE))
    args = ap.parse_args()
    D = os.path.join(args.root, "data")
    base = os.path.join(D, "v2_09_figures")
    F, SUP, T = (os.path.join(base, x) for x in ("main", "supplement", "tables"))
    for p in (F, SUP, T):
        os.makedirs(p, exist_ok=True)
    say("09_figures |", time.strftime("%Y-%m-%d %H:%M"))
    ev = os.path.join(D, "v2_05_evaluation_km")
    perf = pd.read_csv(os.path.join(ev, "performance.csv"))
    con = pd.read_csv(os.path.join(ev, "contrasts.csv"))
    hyp = pd.read_csv(os.path.join(ev, "hypotheses.csv"))
    cal = pd.read_csv(os.path.join(ev, "calibration_curves.csv"))
    cs = pd.read_csv(os.path.join(ev, "calibration_summary.csv"))
    sg = pd.read_csv(os.path.join(ev, "subgroups.csv"))
    seed = pd.read_csv(os.path.join(ev, "seed_sd.csv"))
    tdir = os.path.join(D, "v2_06_temporal", "results")
    tp, tc, tcal, h6 = (pd.read_csv(os.path.join(tdir, f)) for f in ("performance.csv", "contrasts.csv", "calibration.csv", "h6.csv"))
    sens = pd.read_csv(os.path.join(D, "v2_07_sensitivity", "results", "contrasts.csv"))
    ps = pd.read_csv(os.path.join(D, "v2_08_importance", "permutation_summary.csv"))
    shs = pd.read_csv(os.path.join(D, "v2_08_importance", "shap_summary.csv"))
    coef = pd.read_csv(os.path.join(D, "v2_03_coefficients.csv"))
    perf, tp = scale_ipa(perf, ["est", "lower", "upper", "se", "sd_between"]), scale_ipa(tp, ["est", "lower", "upper", "se", "sd_between"])
    con, tc = scale_ipa(con, ["est", "lower", "upper", "se"]), scale_ipa(tc, ["est", "lower", "upper", "se"])
    sens = scale_ipa(sens, ["est", "lower", "upper", "main_est"])
    h6 = scale_ipa(h6, ["cv_est", "temporal_est", "temporal_lower", "temporal_upper"])
    for d_ in (F, SUP):
        for f_ in os.listdir(d_):
            if f_.endswith((".pdf", ".png")):
                os.remove(os.path.join(d_, f_))

    say("\nfigures:")
    pre = fig_flow(D, F)
    fig_contrasts(con, F, "fig2_contrasts")
    fig_calibration(cal, cs, F, 120, "fig3_calibration", lower_half_deaths(D, pre, 120))
    fig_importance(ps, F)
    fig_cif(pre, SUP)
    fig_performance(perf, SUP, 120, "figS2a_performance_10y")
    fig_performance(perf, SUP, 60, "figS2b_performance_5y")
    fig_calibration(cal, cs, SUP, 60, "figS2c_calibration_5y", lower_half_deaths(D, pre, 60))
    fig_temporal(tp, h6, SUP)
    fig_sensitivity(sens, con, SUP)
    S, X = load_shap(D)
    fig_beeswarm(S, X, SUP)
    fig_dependence(S, X, SUP)
    fig_individual(S, X, pre, SUP)
    fig_subgroups(sg, SUP)
    fig_hr_vs_shap(coef, S, SUP)
    sp = fit_spread(D)
    if sp is not None:
        fig_fit_spread(sp, SUP)

    say("\ntables:")
    tabs = []
    t1 = table1(pre); tabs.append(("Table 1. Characteristics of the cohort by outcome at the end of follow-up (observed values, before imputation)", t1, "table1_characteristics"))
    t2 = table_performance(perf, cs); tabs.append(("Table 2. Performance in 5-fold cross-validation, pooled over 10 imputations", t2, "table2_performance"))
    sd_ = seed.set_index(["cause", "time"]).rename(columns={"IPA_seed_sd": "IPA", "AUC_seed_sd": "AUC"})[["IPA", "AUC"]]
    sd_["IPA"] *= 100
    # post hoc: deephit contrasts with the two failed fits refitted, next to the registered ones
    rf_dir = os.path.join(D, "v2_05_evaluation_km_refit")
    con_rf = scale_ipa(pd.read_csv(os.path.join(rf_dir, "contrasts.csv")), ["est", "lower", "upper", "se"]) \
        if os.path.exists(os.path.join(rf_dir, "contrasts.csv")) else None
    t3_title = "Table 3. Registered contrasts and hypothesis verdicts"
    if con_rf is not None:
        t3_title += "; post hoc, DeepHit contrasts with the two fits that failed to learn refitted"
    t3 = table_contrasts(con, hyp, sd_, con_rf); tabs.append((t3_title, t3, "table3_contrasts"))
    tt = []
    for cn in ["cv", "cancer"]:
        for m in MODELS:
            p = tp[(tp.model == m) & (tp.cause == cn)].set_index("metric")
            c = tcal[(tcal.model == m) & (tcal.cause == cn)].iloc[0]
            tt.append({"Cause": CNAME[cn], "Model": MNAME[m], "IPA, % (95% CI)": fmt_ci(*p.loc["IPA", ["est", "lower", "upper"]], d=1),
                       "AUC (95% CI)": fmt_ci(*p.loc["AUC", ["est", "lower", "upper"]]), "O/E": f"{c.OE:.2f}",
                       "ICI (×100)": f"{100 * c.ICI:.2f}"})
    tabs.append(("Table S1. Temporal validation at 5 years (fitted on 2005–2010, scored on 2011–2014)", pd.DataFrame(tt), "tableS1_temporal"))
    h6t = h6.assign(Contrast=lambda x: x.h + " " + x.model.map(MNAME) + " vs " + x.ref.map(MNAME) + " (" + x.metric.replace({"IPA": "IPA, points"}) + ")",
                    Cause=lambda x: x.cause.map(CNAME),
                    **{"Cross-validation": lambda x: [fmt_ci(v, v, v, d=dec(mt)).split(" (")[0] + " " + cl
                                                      for v, mt, cl in zip(x.cv_est, x.metric, x.cv_class)],
                       "Temporal (95% CI)": lambda x: [fmt_ci(a, b, c, d=dec(mt)) for a, b, c, mt in
                                                       zip(x.temporal_est, x.temporal_lower, x.temporal_upper, x.metric)],
                       "Temporal class": lambda x: x.temporal_class, "Reversal": lambda x: x.reversal.map({True: "yes", False: "no"})})
    tabs.append(("Table S2. H6: registered contrasts at 5 years, cross-validation vs temporal validation",
                 h6t[["Contrast", "Cause", "Cross-validation", "Temporal (95% CI)", "Temporal class", "Reversal"]], "tableS2_h6"))
    st = sens[sens.time == 120].copy()
    st["Contrast"] = st.h.replace({"age": "(age)"}) + " " + st.model.map(lambda m: MNAME.get(m, m)) + " vs " + st.ref.map(lambda m: MNAME.get(m, m)) + " (" + st.metric.replace({"IPA": "IPA, points"}) + ")"
    st["Analysis"] = st.analysis.map({"complete_case": "Complete cases", "winsorised": "Winsorised", "imp20": "20 imputations", "age_only": "Age only"})
    st["Difference (95% CI)"] = [fmt_ci(a, b, c, d=dec(mt)) for a, b, c, mt in zip(st.est, st.lower, st.upper, st.metric)]
    st["Main analysis"] = ["" if pd.isna(x) else fmt_ci(x, x, x, d=dec(mt)).split(" (")[0] for x, mt in zip(st.main_est, st.metric)]
    st["Same class as main"] = st.same_class_as_main.map(lambda x: "" if pd.isna(x) else ("yes" if x else "no"))
    tabs.append(("Table S3. Sensitivity analyses, 10-year contrasts", st[["Analysis", "Contrast", "cause", "Difference (95% CI)", "class", "Main analysis", "Same class as main"]]
                 .rename(columns={"cause": "Cause", "class": "Class"}).assign(Cause=lambda x: x.Cause.map(CNAME)), "tableS3_sensitivity"))
    pt = ps[ps.model.isin(MODELS)].pivot_table(index=["cause", "group"], columns="model", values="ipa_points").reset_index()
    pt["cause"] = pt.cause.map(CNAME); pt["group"] = pt.group.map(PNAME)
    pt = pt.rename(columns={"cause": "Cause", "group": "Predictor", **MNAME})[["Cause", "Predictor"] + [MNAME[m] for m in MODELS]].round(2)
    tabs.append(("Table S4. Permutation importance: loss of 10-year IPA in points when the predictor is shuffled (imputation 1, mean of 5 repeats)", pt, "tableS4_permutation"))
    sht = shs[shs.players == "single"].pivot_table(index=["cause", "predictor"], columns="model", values="mean_abs_shap_points").reset_index()
    sht["cause"] = sht.cause.map(CNAME); sht["predictor"] = sht.predictor.map(PNAME)
    sht = sht.rename(columns={"cause": "Cause", "predictor": "Predictor", **MNAME})[["Cause", "Predictor", "Fine-Gray", "Cause-specific Cox", "DeepHit"]].round(3)
    tabs.append(("Table S5. Mean |SHAP| on the 10-year cumulative incidence (percentage points, 2,000 people)", sht, "tableS5_shap"))
    hr = coef.copy()
    hr["Model"] = hr.model.map({"fine_gray": "Fine-Gray (subdistribution HR)", "cause_specific_cox": "Cause-specific Cox (cause-specific HR)"})
    hr["HR (95% CI) per step"] = [f"{a:.2f} ({b:.2f} to {c:.2f})" for a, b, c in zip(hr.HR_step, hr.lower, hr.upper)]
    tabs.append(("Table S6. Hazard ratios, pooled over 10 imputations (full cohort)", hr[["Model", "cause", "term", "step", "HR (95% CI) per step"]]
                 .rename(columns={"cause": "Cause", "term": "Term", "step": "Step"}).assign(Cause=lambda x: x.Cause.map({**CNAME, "other": "Other death"})), "tableS6_hazard_ratios"))
    sd = seed.assign(Cause=lambda x: x.cause.map(CNAME), Horizon=lambda x: (x.time // 12).astype(str) + " years",
                     **{"IPA SD (points)": lambda x: (100 * x.IPA_seed_sd).round(2), "AUC SD": lambda x: x.AUC_seed_sd.round(4),
                        "Seeds": lambda x: x.n_seeds})
    s7_cols = ["Cause", "Horizon", "IPA SD (points)", "AUC SD", "Seeds"]
    s7_title = "Table S7. DeepHit variability between training seeds (SD over 10 seeds, imputation 1)"
    # post hoc: the same seeds with the fit that failed to learn refitted (04 --part refit_degenerate)
    seed_rf_f = os.path.join(D, "v2_05_evaluation_km_refit", "seed_sd.csv")
    if os.path.exists(seed_rf_f):
        rf = pd.read_csv(seed_rf_f).rename(columns={"IPA_seed_sd": "ipa_rf", "AUC_seed_sd": "auc_rf"})[["cause", "time", "ipa_rf", "auc_rf"]]
        sd = sd.merge(rf, on=["cause", "time"], how="left")
        sd = sd.rename(columns={"IPA SD (points)": "IPA SD (points), registered fits", "AUC SD": "AUC SD, registered fits"})
        sd["IPA SD (points), failed fit refitted"] = (100 * sd.ipa_rf).round(2)
        sd["AUC SD, failed fit refitted"] = sd.auc_rf.round(4)
        s7_cols = ["Cause", "Horizon", "IPA SD (points), registered fits", "IPA SD (points), failed fit refitted",
                   "AUC SD, registered fits", "AUC SD, failed fit refitted", "Seeds"]
        s7_title += "; post hoc, the one seed fit that failed to learn was refitted"
    tabs.append((s7_title, sd[s7_cols], "tableS7_seed_sd"))
    # post hoc sensitivity analyses (reviewer questions): deeper search space, imputation inside the folds
    for sub, fname, title, keep, lab in [
        ("v2_05_evaluation_km_depth10", "tableS23_depth10",
         "Table S23. DeepHit contrasts with up to 10 layers in the tuning search (post hoc), next to the main analysis (up to 6 layers)",
         lambda m, r: "deephit" in (m, r), "Up to 10 layers"),
        ("v2_05_evaluation_infold", "tableS24_infold",
         "Table S24. Regression contrasts with the imputation done inside each fold, test part imputed without its outcomes (post hoc, 5 imputations), next to the main analysis",
         lambda m, r: "deephit" not in (m, r), "Imputed in folds")]:
        f = os.path.join(D, sub, "contrasts.csv")
        if os.path.exists(f):
            alt = scale_ipa(pd.read_csv(f), ["est", "lower", "upper", "se"])
            tabs.append((title, table_posthoc_contrasts(con, alt, keep, lab), fname))
    if sp is not None:
        sp_t = sp.assign(Set=lambda x: x.set.map({"imputations": "Imputations (seed = imputation)", "seeds": "Seeds (imputation 1)"}),
                         **{"SD/median, cardiovascular": lambda x: x.ratio_cv.map("{:.3f}".format),
                            "SD/median, cancer": lambda x: x.ratio_cancer.map("{:.3f}".format),
                            "Failed to learn": lambda x: np.where(x.failed, "yes", "")})
        sp_t = sp_t.rename(columns={"imp": "Imputation", "seed": "Seed", "fold": "Fold"})
        tabs.append(("Table S22. Prediction spread of every DeepHit fit (95 distinct fits; post hoc). SD of the 10-year predicted risk "
                     "in the test fold divided by its median over all fits; a fit failed to learn when either ratio was below 0.1",
                     sp_t[["Set", "Imputation", "Seed", "Fold", "SD/median, cardiovascular", "SD/median, cancer", "Failed to learn"]],
                     "tableS22_fit_spread"))
    sgt = sg.copy()
    sgt["Cause"] = sgt.cause.map(CNAME); sgt["Horizon"] = (sgt.time // 12).astype(str) + " years"
    sgt["Subgroup"] = sgt.subgroup.map({"sex": "Sex", "age_group": "Age group", "race_ethnicity": "Race/ethnicity"})
    sgt["Model"] = sgt.model.map(MNAME)
    sgt["IPA (%)"] = (100 * sgt.IPA).round(1); sgt["AUC"] = sgt.AUC.round(3); sgt["O/E"] = sgt.OE.round(2)
    sgt = sgt.sort_values(["cause", "time", "subgroup", "level", "model"], ascending=[False, False, True, True, True])
    rd = os.path.join(D, "v2_10_reporting")
    if os.path.exists(os.path.join(rd, "subgroups_ci.csv")):
        sgc = pd.read_csv(os.path.join(rd, "subgroups_ci.csv"))
        ci = lambda r, k, d: f"{k * r.est:.{d}f} ({k * r.lower:.{d}f} to {k * r.upper:.{d}f})"
        rows = []
        for _, r in sgc.groupby(["cause", "time", "subgroup", "level", "n", "events", "model"], sort=False):
            g = r.set_index("metric")
            rows.append({"cause": r.cause.iloc[0], "time": r.time.iloc[0], "subgroup": r.subgroup.iloc[0],
                         "Level": r.level.iloc[0], "n": r.n.iloc[0], "Deaths": r.events.iloc[0],
                         "model": r.model.iloc[0],
                         "IPA (%)": ci(g.loc["IPA"], 100, 1),
                         "AUC": ci(g.loc["AUC"], 1, 3),
                         "O/E": ci(g.loc["OE"], 1, 2) if "OE" in g.index else ""})
        sgt = pd.DataFrame(rows)
        sgt["Cause"] = sgt.cause.map(CNAME); sgt["Horizon"] = (sgt.time // 12).astype(str) + " years"
        sgt["Subgroup"] = sgt.subgroup.map({"sex": "Sex", "age_group": "Age group", "race_ethnicity": "Race/ethnicity"})
        sgt["Model"] = sgt.model.map({**MNAME, "deephit - fg": "DeepHit − Fine-Gray"})
        sgt["mo"] = sgt.model.map({m: i for i, m in enumerate(["agesex", "fg", "fg_spline", "csc", "deephit", "deephit - fg"])})
        sgt["lo"] = sgt.Level.map({"<50": "0", "50-64": "1", "65+": "2"}).fillna(sgt.Level)
        sgt = sgt.sort_values(["cause", "time", "subgroup", "lo", "mo"], ascending=[False, False, True, True, True])
        tabs.append(("Table S8. Performance by subgroup with 95% CIs, pooled over 10 imputations with Rubin's rules "
                     "(post hoc; deaths = events by the horizon). IPA CIs from the paired contrast with the null model; "
                     "O/E CIs from the standard error of the Aalen-Johansen observed risk, with the mean prediction treated "
                     "as fixed. DeepHit − Fine-Gray rows are paired differences (IPA in percentage points); exploratory, "
                     "no thresholds applied",
                     sgt[["Cause", "Horizon", "Subgroup", "Level", "n", "Deaths", "Model", "IPA (%)", "AUC", "O/E"]],
                     "tableS8_subgroups"))
    else:
        tabs.append(("Table S8. Performance by subgroup, pooled point estimates over 10 imputations (deaths = events by the horizon)",
                     sgt[["Cause", "Horizon", "Subgroup", "level", "n", "events", "Model", "IPA (%)", "AUC", "O/E"]]
                     .rename(columns={"level": "Level", "events": "Deaths"}), "tableS8_subgroups"))
    ph = pd.read_csv(os.path.join(D, "v2_03_ph_checks.csv"))
    ph["Model"] = ph.model.map({"fine_gray": "Fine-Gray", "cause_specific_cox": "Cause-specific Cox"})
    ph["Cause"] = ph.cause.map({**CNAME, "other": "Other death"})
    ph["Term"] = ph.term.map(lambda t: "Global test" if t == "GLOBAL" else PNAME.get(t, t))
    ph["χ²"] = ph.chisq.round(2); ph["p"] = ph.p.map(lambda v: "<0.001" if v < 0.001 else f"{v:.3f}")
    ph = pd.concat([ph[ph.term == "GLOBAL"], ph[ph.term != "GLOBAL"]])
    tabs.append(("Table S9. Proportional (subdistribution) hazards checks, imputation 1: Grambsch-Therneau score tests (cox.zph) of each predictor's interaction with time (log time for Fine-Gray, Kaplan-Meier time scale for cause-specific Cox)",
                 ph[["Model", "Cause", "Term", "χ²", "df", "p"]], "tableS9_ph_checks"))
    sp = os.path.join(D, "v2_07_sensitivity", "results", "performance.csv")
    if os.path.exists(sp):
        ao = pd.read_csv(sp)
        ao = ao[ao.analysis == "age_only"]
        rows = []
        for cn in ["cv", "cancer"]:
            for t in (120, 60):
                for m in ["ageonly", "agesex", "fg"]:
                    q = ao[(ao.model == m) & (ao.cause == cn) & (ao.time == t)].set_index("metric")
                    if not len(q):
                        continue
                    rows.append({"Cause": CNAME[cn], "Horizon": f"{t // 12} years", "Model": MNAME[m],
                                 "IPA, % (95% CI)": fmt_ci(*(100 * q.loc["IPA", ["est", "lower", "upper"]].values), d=1),
                                 "AUC (95% CI)": fmt_ci(*q.loc["AUC", ["est", "lower", "upper"]].values),
                                 "Wolbers C (point estimate)": f"{q.loc['Cindex', 'est']:.3f}" if "Cindex" in q.index else "not computed"})
        tabs.append(("Table S10. Age-only analysis: Fine-Gray with a spline of age only, next to age + sex and Fine-Gray (10 imputations)",
                     pd.DataFrame(rows), "tableS10_age_only"))
    ssp = os.path.join(D, "v2_03c_sample_size.csv")
    if os.path.exists(ssp):
        ss = pd.read_csv(ssp)
        # of the 5 cv training parts, show the one with the fewest deaths from that cause
        cvp = ss[ss.set.str.startswith("cv_train")]
        keep = cvp.loc[cvp.groupby(["model", "cause", "scenario"]).events.idxmin(), "set"]
        ss = ss[~ss.set.str.startswith("cv_train") | ss.set.isin(keep)]
        SETN = {"full": "Full data", "temporal_train": "Temporal training set (2005–2010)"}
        rows = []
        for (s, m, cn), g in ss.groupby(["set", "model", "cause"], sort=False):
            g = g.set_index("scenario")
            dd, cc = g.loc["data"], g.loc["conservative"]
            rows.append({"Development set": SETN.get(s, f"Smallest CV training part ({s[-1]})"),
                         "Model": MNAME[m], "Cause": CNAME[cn],
                         "n": f"{int(dd.n):,}", "Deaths": f"{int(dd.events):,}", "Parameters": int(dd.P),
                         "EPP": f"{dd.epp:.1f}",
                         "R²cs, data / conservative": f"{dd.R2_cs:.3f} / {cc.R2_cs:.3f}",
                         "Required n, data / conservative": f"{int(dd.n_required):,} / {int(cc.n_required):,}",
                         "Expected shrinkage at n, data / conservative": f"{dd.S_available:.3f} / {cc.S_available:.3f}",
                         "Margin of error, overall risk": f"{dd.moe_available:.4f} ({int(dd.timepoint)} y)",
                         "All criteria met": "yes" if g.meets.all() else "NO"})
        order = {"Full data": 0}
        st = pd.DataFrame(rows)
        st = st.iloc[sorted(range(len(st)), key=lambda i: (order.get(st["Development set"][i], 1 if "CV" in st["Development set"][i] else 2), i))]
        tabs.append(("Table S11. Sample-size criteria of Riley et al. (2020) for the regression models, per cause (other deaths censored). "
                     "R²cs: Cox-Snell R² from a cause-specific Cox model with the same terms, corrected for optimism (data), "
                     "or 15% of its maximum (conservative). Required n: largest of criterion 1 (expected shrinkage ≥ 0.9) and "
                     "criterion 2 (optimism in Nagelkerke R² ≤ 0.05). Margin of error: distance from the overall cumulative "
                     "incidence to its upper 95% limit (criterion 3, target ≤ 0.05). Not applicable to DeepHit",
                     st, "tableS11_sample_size"))
    tabs.append(("Table S12. Agreement of importance rankings (RQ7, descriptive): Spearman correlation over the 19 predictors "
                 "(glycaemia group excluded), 10-year cumulative incidence, imputation 1. Between repeats: agreement of a model "
                 "with itself across single permutation repeats (mean of the 10 pairs of the 5 repeats, lowest in brackets), "
                 "a guide to how much disagreement shuffle noise alone produces; the model rankings use the mean of the 5 "
                 "repeats, which is more stable than one repeat. Predictors whose shuffling does not increase the Brier score "
                 "have no meaningful order among themselves; their number is given in the last rows",
                 table_rank_agreement(ps, pd.read_csv(os.path.join(D, "v2_08_importance", "permutation_all.csv")), shs),
                 "tableS12_rank_agreement"))
    tun = sorted(glob.glob(os.path.join(D, "v2_04_deephit_km", "tuning_fold*.csv")))
    if tun:
        tabs.append(("Table S17. DeepHit tuning by number of hidden layers: for each outer fold, the best inner-validation "
                     "loss (mean of the 10-year IPCW Brier scores for cardiovascular and cancer death) of each layer count, "
                     "as the gap from that fold's best trial (x 10^-4), with the number of the 60 trials in brackets. "
                     "For scale, DeepHit's training-seed SD at 10 years is 0.13–0.17 IPA points for fits that trained normally (Table S7)",
                     table_tuning_layers(tun), "tableS17_tuning_layers"))
    ex = os.path.join(D, "v2_07c_exploratory")
    if os.path.exists(os.path.join(ex, "oe_ci.csv")):
        tabs.extend(tables_exploratory(ex))
    pre_raw = pd.read_csv(os.path.join(D, "nhanes_v2_preimpute.csv"))
    tabs.append(("Table S18. Temporal validation sets: characteristics at baseline (observed values, before imputation). "
                 "Deaths within 5 years are the events scored in the temporal validation", table_temporal_sets(pre_raw),
                 "tableS18_temporal_sets"))
    if os.path.exists(os.path.join(rd, "model_coefficients.csv")):
        knots = pd.read_csv(os.path.join(rd, "model_knots.csv"))
        kt = "; ".join(f"{PNAME[r.variable]} {r.boundary_lower:.4g}, {r.interior:.4g}, {r.boundary_upper:.4g}"
                       for r in knots.itertuples())
        formula = ("Risk at t months: F(t | x) = 1 − exp(−L_ref(t) × exp(Σ b_j (x_j − x_ref,j))). Coefficients per unit of "
                   "the predictor; binary predictors coded 1 = yes (sex: 1 = male); categorical predictors as indicators "
                   "against the reference category; for a spline term the reference value is that basis column's value at the "
                   "reference person's value. Fitted on the full cohort of each imputation; coefficients are the "
                   "mean over the 10 imputations (Rubin's rules for the SE) and L_ref(t) the mean over imputations")
        tabs.append(("Table S19. Full Fine-Gray model with linear terms (post hoc, TRIPOD+AI item 22). " + formula,
                     table_model_spec(rd, "fg"), "tableS19_model_fg"))
        tabs.append(("Table S20. Full Fine-Gray model with restricted cubic splines (post hoc). " + formula +
                     ". Spline terms are the columns of R's splines::ns(x, knots = interior, Boundary.knots = c(lower, upper)), "
                     "knots fixed from imputation 1 (10th, 50th, 90th percentiles): " + kt,
                     table_model_spec(rd, "fg_spline"), "tableS20_model_fg_spline"))
    if os.path.exists(os.path.join(rd, "csc_coefficients.csv")):
        tabs.append(("Table S21. Full cause-specific Cox model (post hoc, TRIPOD+AI item 22): one Cox model per cause "
                     "of death, linear terms, fitted on the full cohort of each imputation, coefficients averaged over "
                     "the 10 imputations (Rubin's rules for the SE). With H_k(m | x) = H_ref,k(m) · exp(Σ b_kj (x_j − "
                     "x_ref,j)) for months m = 1, 2, …, the risk of cause k by month t is F_k(t | x) = Σ_{m≤t} S(m−1) · "
                     "(H_k(m | x) − H_k(m−1 | x)), with S(m) = exp(−Σ_k H_k(m | x)), the form used in the main analysis. The reference person's "
                     "monthly cumulative hazards H_ref,k(m) for months 0–120 are in models/csc_baseline_hazards.csv; "
                     "scripts/predict_models.R applies all three regression models",
                     table_csc_spec(rd), "tableS21_model_csc"))
    md = []
    for title, df, name in tabs:
        df.to_csv(os.path.join(T, name + ".csv"), index=False)
        md.append(to_md(df, title))
        say(f"  tables/{name}.csv")
    with open(os.path.join(T, "tables.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md))
    say("  tables/tables.md (all tables)")
    say("\ndone |", time.strftime("%Y-%m-%d %H:%M"))
    with open(os.path.join(base, "v2_09_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
