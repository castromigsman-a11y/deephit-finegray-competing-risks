# step 1 - build the cohort and the predictors from the raw cdc files
#
# everything comes straight from the public cdc files, with numeric codes:
#   - nhanes 2005-2018 questionnaire, exam and lab tables (.xpt)
#   - the nchs 2019 public-use linked mortality files (.dat)
# eligibility (registered protocol): age >= 18, eligible for mortality linkage,
# known vital status, follow-up > 0, attended the exam (exam weight > 0), and
# no self-reported previous cancer (MCQ220 = 1 excluded; missing and "don't
# know" kept). event: 0 alive, 1 cardiovascular (ucod_leading 1, 5),
# 2 cancer (2), 3 other (3, 4, 6-10). follow-up = months from the exam.
#
# compared with the msc thesis this re-analysis comes from:
#   - the thesis code meant to drop previous cancer but compared nhanesA's text
#     label "Yes" with the number 1, so nobody was dropped (3,620 adults)
#   - its glucose mixed fasting plasma glucose and non-fasting serum glucose;
#     here it is serum glucose (LBXSGL) for everyone
#   - its alcohol variable was ALQ101 up to 2016 and ALQ111 in 2017-18; here
#     it is any alcohol in the past 12 months in every cycle
#   - diastolic bp of 0 (inaudible) is set to missing; age top-coded at 80
#
# usage (from the repository folder, or just press run in pycharm):
#   python scripts/01_prepare.py
#
# --out-dir    where the outputs go, created if missing (default: <repo>/data)
# --raw-dir    cache for the downloaded cdc files (default <out-dir>/raw).
#              files already there are not downloaded again
# --thesis-dir optional: folder with the thesis files nhanes_analytic_cohort.csv
#              and nhanes_clean_for_imputation.csv. if given, every variable is
#              compared with the thesis version (v2_01_v1_comparison.csv)
#
# if <out-dir>/nhanes_v2_preimpute.csv already exists, the new cohort must match
# it exactly (same people, events and follow-up), otherwise the script stops
# without overwriting it: the registered analysis was run on that file.
#
# outputs (in --out-dir):
#   nhanes_v2_preimpute.csv       cohort + 19 predictors, ready for step 2
#   v2_01_report.txt              everything printed below, incl. the flow chart counts
#   v2_01_missingness.csv         % missing, overall and per cycle
#   v2_01_extreme_values.csv      values flagged for the extreme-value check
#   v2_01_v1_comparison.csv       only with --thesis-dir
#
# needs: pandas, numpy. internet for the first run.

import argparse
import os
import sys
import time
import urllib.request

import numpy as np
import pandas as pd

# --- settings ---------------------------------------------------------------
CYCLES = {  # cycle label -> (start year, table suffix)
    "2005-2006": (2005, "_D"), "2007-2008": (2007, "_E"),
    "2009-2010": (2009, "_F"), "2011-2012": (2011, "_G"),
    "2013-2014": (2013, "_H"), "2015-2016": (2015, "_I"),
    "2017-2018": (2017, "_J"),
}

# table -> raw variables to keep. any_of logic: a variable missing from one
# cycle (e.g. ALQ120Q in 2017-18) is just left as NaN for that cycle
TABLES = {
    "DEMO":   ["RIDAGEYR", "RIAGENDR", "RIDRETH1", "DMDEDUC2", "INDFMPIR",
               "WTMEC2YR", "SDMVPSU", "SDMVSTRA"],
    "SMQ":    ["SMQ020", "SMQ040"],
    "ALQ":    ["ALQ101", "ALQ110", "ALQ120Q", "ALQ111", "ALQ121"],
    "BPQ":    ["BPQ020"],
    "DIQ":    ["DIQ010"],
    "MCQ":    ["MCQ160C", "MCQ160F", "MCQ220"],
    "BMX":    ["BMXBMI"],
    "BPX":    ["BPXSY1", "BPXDI1"],
    "GHB":    ["LBXGH"],
    "TCHOL":  ["LBXTC"],
    "HDL":    ["LBDHDD"],
    "BIOPRO": ["LBXSCR", "LBXSGL"],
}

AGE_TOPCODE = 80   # 2005-06 top-codes age at 85, every later cycle at 80

PREDICTORS = ["age", "sex", "race_ethnicity", "education", "poverty_ratio",
              "smoking_status", "alcohol_past_year", "bmi", "systolic_bp",
              "diastolic_bp", "hypertension", "diabetes", "chd", "stroke",
              "hba1c", "total_cholesterol", "hdl_cholesterol",
              "serum_creatinine", "serum_glucose"]

# extreme-value check from the protocol. these are flagged and listed, not
# changed: the value comes straight from the raw file so it IS the raw value
EXTREME_RULES = {
    "bmi":              lambda x: x > 70,
    "serum_glucose":    lambda x: x > 600,
    "hba1c":            lambda x: x < 3,
    "serum_creatinine": lambda x: x > 10,
}


# --- small helpers ----------------------------------------------------------
LOG = []

def say(*args):
    msg = " ".join(str(a) for a in args)
    print(msg)
    LOG.append(msg)


def download_xpt(table, cycle, raw_dir):
    """download one table for one cycle into the cache, return the path.
    returns None if the table doesn't exist for that cycle."""
    year, suffix = CYCLES[cycle]
    name = table + suffix
    path = os.path.join(raw_dir, name + ".xpt")
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    # cdc moved the files in 2024. try the new location first, then the old one
    urls = [
        f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}.xpt",
        f"https://wwwn.cdc.gov/Nchs/Nhanes/{year}-{year + 1}/{name}.XPT",
    ]
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            # cdc answers missing files with an html page, not a 404
            if data[:6] != b"HEADER":
                continue
            with open(path, "wb") as f:
                f.write(data)
            say(f"  downloaded {name} ({len(data) / 1e6:.1f} MB)")
            time.sleep(0.5)
            return path
        except Exception:
            continue
    say(f"  !! {name} not found at cdc")
    return None


def read_xpt(path, keep):
    df = pd.read_sas(path, format="xport", encoding="latin-1")
    df = df[[c for c in ["SEQN"] + keep if c in df.columns]].copy()
    num = df.select_dtypes("number").columns
    # sas xport stores 0 as 5.4e-79, which pandas reads literally. put the
    # zeros back, otherwise "0 drinks" and "dbp 0" both break
    df[num] = df[num].mask(df[num].abs() < 1e-10, 0.0)
    df["SEQN"] = df["SEQN"].astype("int64")
    return df


def code_map(s, mapping):
    """map raw numeric codes; anything not in the mapping (7, 9, 77, ...) -> NaN"""
    return s.map(mapping)


# --- predictor definitions (protocol "Indices") ------------------------------
def derive(raw):
    d = pd.DataFrame({"SEQN": raw["SEQN"]})

    d["age"] = raw["RIDAGEYR"].clip(upper=AGE_TOPCODE)
    d["sex"] = code_map(raw["RIAGENDR"], {1: 1, 2: 0})          # 1 = male
    d["race_ethnicity"] = code_map(raw["RIDRETH1"], {
        1: "Mexican American", 2: "Other Hispanic", 3: "NH White",
        4: "NH Black", 5: "Other/Multi"})
    d["education"] = code_map(raw["DMDEDUC2"], {
        1: "Less than HS", 2: "Less than HS", 3: "High school/GED",
        4: "Some college", 5: "College+"})
    d["poverty_ratio"] = raw["INDFMPIR"]

    # smoking: never / former / current from SMQ020 + SMQ040
    ever = raw["SMQ020"]
    now = raw["SMQ040"]
    smk = pd.Series(np.nan, index=raw.index, dtype="object")
    smk[ever == 2] = "Never"
    smk[(ever == 1) & (now == 3)] = "Former"
    smk[(ever == 1) & now.isin([1, 2])] = "Current"
    d["smoking_status"] = smk

    # alcohol in the past 12 months
    #  2005-16: ALQ120Q = how many times in the past 12 months (0-365).
    #           people who said no to ALQ101 AND no to ALQ110 (fewer than 12
    #           drinks in their whole life) skip it -> coded as no
    #  2017-18: ALQ121 = how often in the past 12 months, 0 = never,
    #           1-10 = some frequency. ALQ111 = 2 (never had a drink) skips it
    alc = pd.Series(np.nan, index=raw.index)
    q = raw["ALQ120Q"]
    alc[q == 0] = 0
    alc[(q >= 1) & (q <= 365)] = 1
    alc[q.isna() & (raw["ALQ101"] == 2) & (raw["ALQ110"] == 2)] = 0
    f = raw["ALQ121"]
    alc[f == 0] = 0
    alc[(f >= 1) & (f <= 10)] = 1
    alc[f.isna() & (raw["ALQ111"] == 2)] = 0
    d["alcohol_past_year"] = alc

    d["bmi"] = raw["BMXBMI"]
    d["systolic_bp"] = raw["BPXSY1"]
    # nhanes records diastolic 0 when the sound can't be heard -> missing
    d["diastolic_bp"] = raw["BPXDI1"].mask(raw["BPXDI1"] == 0)

    yesno = {1: 1, 2: 0}
    d["hypertension"] = code_map(raw["BPQ020"], yesno)
    d["diabetes"] = code_map(raw["DIQ010"], {1: "Yes", 2: "No", 3: "Borderline"})
    d["chd"] = code_map(raw["MCQ160C"], yesno)
    d["stroke"] = code_map(raw["MCQ160F"], yesno)

    d["hba1c"] = raw["LBXGH"]
    d["total_cholesterol"] = raw["LBXTC"]
    d["hdl_cholesterol"] = raw["LBDHDD"]
    d["serum_creatinine"] = raw["LBXSCR"]
    d["serum_glucose"] = raw["LBXSGL"]

    # bookkeeping, not predictors
    d["WTMEC2YR"] = raw["WTMEC2YR"]
    d["WTMEC_POOLED"] = raw["WTMEC2YR"] / len(CYCLES)
    d["SDMVPSU"] = raw["SDMVPSU"]
    d["SDMVSTRA"] = raw["SDMVSTRA"]
    d["MCQ220"] = raw["MCQ220"]
    return d


# --- comparison with v1 -----------------------------------------------------
# what v2 is expected to change on purpose. anything else that differs from v1
# is a surprise and gets a "CHECK" in the report
EXPECTED_CHANGES = {
    "age": "2005-06 top-coded at 80 instead of 85",
    "alcohol_past_year": "redefined (past 12 months)",
    "diastolic_bp": "0 mmHg set to missing",
    "diabetes": "borderline kept as its own level (v1 coded it 0.5)",
    "serum_glucose": "redefined (serum glucose for everyone; v1 fasting_glucose)",
}

V1_RECODE = {  # turn the v1 clean-file coding into v2 coding before comparing
    "diabetes": lambda s: s.map({0.0: "No", 1.0: "Yes", 0.5: "Borderline"}),
}


def compare_with_v1(v2, v1):
    v1 = v1.rename(columns={"fasting_glucose": "serum_glucose"})
    m = v2.merge(v1, on="SEQN", how="inner", suffixes=("", "_v1"))
    rows = []
    for var in PREDICTORS:
        a = m[var]
        b = m[var + "_v1"]
        if var in V1_RECODE:
            b = V1_RECODE[var](b)
        both = a.notna() & b.notna()
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            differ = both & ~np.isclose(a.astype(float), b.astype(float), atol=1e-6)
        else:
            differ = both & (a.astype(str) != b.astype(str))
        rows.append({
            "variable": var,
            "missing_v1_pct": round(b.isna().mean() * 100, 2),
            "missing_v2_pct": round(a.isna().mean() * 100, 2),
            "n_both_observed": int(both.sum()),
            "n_values_differ": int(differ.sum()),
            "expected_change": EXPECTED_CHANGES.get(var, ""),
            "status": ("ok" if differ.sum() == 0 and abs(a.isna().mean() - b.isna().mean()) < 0.001
                       else ("expected" if var in EXPECTED_CHANGES else "CHECK")),
        })
    return pd.DataFrame(rows), m


# --- main -------------------------------------------------------------------
MORT_URL = ("https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/"
            "linked_mortality/NHANES_{a}_{b}_MORT_2019_PUBLIC.dat")
# column positions from the nchs 2019 public-use file layout (0-based, end exclusive)
MORT_COLS = {"SEQN": (0, 14), "ELIGSTAT": (14, 15), "MORTSTAT": (15, 16),
             "UCOD_LEADING": (16, 19), "PERMTH_INT": (42, 45), "PERMTH_EXM": (45, 48)}


def read_mortality(cycle, raw_dir):
    year = CYCLES[cycle][0]
    path = os.path.join(raw_dir, f"MORT_{year}_{year + 1}.dat")
    if not (os.path.exists(path) and os.path.getsize(path) > 0):
        url = MORT_URL.format(a=year, b=year + 1)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        with open(path, "wb") as f:
            f.write(data)
        say(f"  downloaded mortality file {year}-{year + 1} ({len(data) / 1e6:.1f} MB)")
    m = pd.read_fwf(path, colspecs=list(MORT_COLS.values()), names=list(MORT_COLS),
                    na_values=["."], dtype=str)
    for c in m.columns:
        m[c] = pd.to_numeric(m[c].str.strip(), errors="coerce")
    m["SEQN"] = m["SEQN"].astype("int64")
    m["cycle"] = cycle
    return m


def main():
    # defaults are relative to the repository folder (the one above the
    # scripts folder), not to wherever the script is started from
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(root, "data"))
    ap.add_argument("--raw-dir", default=None)
    ap.add_argument("--thesis-dir", default=None)
    args = ap.parse_args()
    raw_dir = args.raw_dir or os.path.join(args.out_dir, "raw")
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(raw_dir, exist_ok=True)

    say("01_prepare  |  " + time.strftime("%Y-%m-%d %H:%M"))
    say(f"output to: {os.path.abspath(args.out_dir)}")
    say("=" * 70)

    # raw nhanes tables, all participants of all 7 cycles
    say("\nraw nhanes tables (cache: " + raw_dir + ")")
    pieces = {t: [] for t in TABLES}
    demo_cycles = []
    for cycle in CYCLES:
        for table, keep in TABLES.items():
            path = download_xpt(table, cycle, raw_dir)
            if path is not None:
                t = read_xpt(path, keep)
                if table == "DEMO":
                    demo_cycles.append(pd.DataFrame({"SEQN": t.SEQN, "cycle": cycle}))
                pieces[table].append(t)
    missing_tables = [t for t, p in pieces.items() if len(p) < len(CYCLES)]
    if missing_tables:
        say("!! tables missing for at least one cycle:", missing_tables)

    raw = pd.concat(demo_cycles, ignore_index=True)
    for table, plist in pieces.items():
        if not plist:
            sys.exit(f"stopping: no data at all for {table}")
        t = pd.concat(plist, ignore_index=True)
        if t.SEQN.duplicated().any():
            sys.exit(f"stopping: duplicated SEQN in {table}")
        raw = raw.merge(t, on="SEQN", how="left")
    for v in sum(TABLES.values(), []):
        if v not in raw.columns:
            raw[v] = np.nan

    # linked mortality
    say("\nlinked mortality files (nchs 2019 public-use)")
    mort = pd.concat([read_mortality(c, raw_dir) for c in CYCLES], ignore_index=True)
    raw = raw.merge(mort.drop(columns="cycle"), on="SEQN", how="left")

    # eligibility, one step at a time (these are the flow chart numbers)
    say("\neligibility (participant flow):")
    say(f"  all nhanes participants 2005-2018:       {len(raw):,}")
    steps = [
        ("age 18 or older", raw.RIDAGEYR >= 18),
        ("eligible for mortality linkage", raw.ELIGSTAT == 1),
        ("known vital status", raw.MORTSTAT.notna()),
        ("follow-up from exam > 0", raw.PERMTH_EXM > 0),
        ("attended the exam (weight > 0)", raw.WTMEC2YR > 0),
        ("no previous cancer (MCQ220 != 1)", raw.MCQ220 != 1),
    ]
    keep = pd.Series(True, index=raw.index)
    for label, cond in steps:
        before = int(keep.sum())
        keep &= cond.fillna(label.startswith("no previous cancer"))
        say(f"  {label:40s} {int(keep.sum()):>7,}  (-{before - int(keep.sum()):,})")
    raw = raw[keep].reset_index(drop=True)

    raw["event"] = np.select(
        [raw.MORTSTAT == 0, raw.UCOD_LEADING.isin([1, 5]), raw.UCOD_LEADING == 2,
         raw.UCOD_LEADING.isin([3, 4, 6, 7, 8, 9, 10])], [0, 1, 2, 3], default=-1)
    n_unknown = int((raw.event == -1).sum())
    raw = raw[raw.event >= 0].reset_index(drop=True)
    say(f"  {'cause of death known':40s} {len(raw):>7,}  (-{n_unknown:,})")
    say(f"  MCQ220 missing: {int(raw.MCQ220.isna().sum()):,}, don't know: "
        f"{int((raw.MCQ220 == 9).sum())} (kept)")

    spine = raw[["SEQN", "cycle", "event"]].copy()
    spine["followup_months"] = raw.PERMTH_EXM.values
    v2 = spine.merge(derive(raw), on="SEQN", how="left")
    v2["followup_years"] = v2.followup_months / 12
    v2["cycle_start"] = v2.cycle.str[:4].astype(int)
    say(f"\ncohort: {len(v2):,} adults")
    say("events: " + str(v2.event.value_counts().sort_index().to_dict()))
    say("by cycle: " + str(v2.groupby("cycle").size().to_dict()))

    # recode notes
    say("\nrecodes:")
    say(f"  age top-coded at {AGE_TOPCODE} (2005-06 had values up to 85): "
        f"{int((raw.RIDAGEYR > AGE_TOPCODE).sum())} adults affected")
    say(f"  diastolic 0 mmHg -> missing: {int((raw.BPXDI1 == 0).sum())} adults")

    # new variables, by cycle
    say("\nalcohol in past 12 months, by cycle (% yes among observed, % missing):")
    for cyc, g in v2.groupby("cycle"):
        say(f"  {cyc}: {g.alcohol_past_year.mean() * 100:5.1f}% yes, "
            f"{g.alcohol_past_year.isna().mean() * 100:5.1f}% missing")
    say("\ndiabetes levels: " + str(v2.diabetes.value_counts(dropna=False).to_dict()))

    # comparison with the thesis data (optional)
    if args.thesis_dir:
        th = os.path.join(args.thesis_dir, "nhanes_clean_for_imputation.csv")
        v1 = pd.read_csv(th)
        comp, m = compare_with_v1(v2, v1)
        comp.to_csv(os.path.join(args.out_dir, "v2_01_v1_comparison.csv"), index=False)
        say("\ncomparison with the thesis data (" + th + "):")
        say(comp.to_string(index=False))
        if (comp.status == "CHECK").any():
            say("\n!! some variables differ from the thesis without an expected reason. "
                "look at v2_01_v1_comparison.csv before going on.")
        g = m[m.serum_glucose.notna() & m.serum_glucose_v1.notna()]
        same = np.isclose(g.serum_glucose, g.serum_glucose_v1)
        say(f"\nglucose: thesis value equals serum glucose for {same.mean() * 100:.1f}% of adults "
            f"with both; r = {g.serum_glucose.corr(g.serum_glucose_v1):.3f}")
        a = m[m.alcohol_past_year.notna() & m.alcohol_past_year_v1.notna()]
        say("alcohol: this version (rows) vs thesis (columns)\n" +
            pd.crosstab(a.alcohol_past_year, a.alcohol_past_year_v1).to_string())

    # missingness
    miss = pd.DataFrame({"overall": v2[PREDICTORS].isna().mean() * 100})
    for cyc, gg in v2.groupby("cycle"):
        miss[cyc] = gg[PREDICTORS].isna().mean() * 100
    miss["max_cycle"] = miss.drop(columns="overall").max(axis=1)
    miss = miss.round(1)
    miss.to_csv(os.path.join(args.out_dir, "v2_01_missingness.csv"))
    say("\nmissing values (%), overall and worst cycle:")
    say(miss[["overall", "max_cycle"]].to_string())
    cc = v2[PREDICTORS].notna().all(axis=1).sum()
    say(f"complete cases: {cc:,} / {len(v2):,} ({cc / len(v2) * 100:.1f}%)")

    # extreme values
    flags = []
    for var, rule in EXTREME_RULES.items():
        hit = v2[rule(v2[var]).fillna(False)]
        for _, r in hit.iterrows():
            flags.append({"SEQN": r.SEQN, "cycle": r.cycle, "variable": var,
                          "value": r[var], "age": r.age})
    flags = pd.DataFrame(flags, columns=["SEQN", "cycle", "variable", "value", "age"])
    flags.to_csv(os.path.join(args.out_dir, "v2_01_extreme_values.csv"), index=False)
    say("\nextreme values flagged (kept, they are the raw values):")
    say(flags.groupby("variable").value.agg(["count", "min", "max"]).to_string()
        if len(flags) else "  none")

    # write
    out_cols = (["SEQN", "cycle", "cycle_start", "event", "followup_months",
                 "followup_years", "WTMEC2YR", "WTMEC_POOLED", "SDMVPSU",
                 "SDMVSTRA"] + PREDICTORS)
    out = v2[out_cols]
    out_path = os.path.join(args.out_dir, "nhanes_v2_preimpute.csv")
    if os.path.exists(out_path):
        old = pd.read_csv(out_path)
        # keep the row order of the existing file: the folds are matched to it
        if set(old.SEQN) == set(out.SEQN):
            out = out.set_index("SEQN").loc[old.SEQN].reset_index()
        same = (len(old) == len(out)
                and np.array_equal(old.SEQN.values, out.SEQN.values)
                and np.array_equal(old.event.values, out.event.values)
                and np.allclose(old.followup_months.values, out.followup_months.values))
        def same_col(a, b):
            if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
                return np.allclose(a.astype(float), b.astype(float), equal_nan=True)
            return np.array_equal(a.astype(object).fillna("<NA>").astype(str).values,
                                  b.astype(object).fillna("<NA>").astype(str).values)
        diff_pred = [c for c in PREDICTORS if not same_col(old[c], out[c])]
        if not same or diff_pred:
            with open(os.path.join(args.out_dir, "v2_01_report.txt"), "w") as f:
                f.write("\n".join(LOG) + "\n")
            sys.exit("stopping: the rebuilt cohort differs from the existing nhanes_v2_preimpute.csv "
                     f"(cohort same: {same}; predictors differing: {diff_pred}). not overwritten.")
        say("\nmatches the existing nhanes_v2_preimpute.csv exactly (same people, events, "
            "follow-up and predictors)")
    out.to_csv(out_path, index=False)
    say(f"\nwrote nhanes_v2_preimpute.csv: {len(out):,} rows x {out.shape[1]} columns")
    say("events: " + str(out.event.value_counts().sort_index().to_dict()))

    with open(os.path.join(args.out_dir, "v2_01_report.txt"), "w") as f:
        f.write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
