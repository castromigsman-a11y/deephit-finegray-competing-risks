# apply the shared DeepHit network (models/deephit_final.pt) to new people
#
# the network was tuned and fitted on all of imputation 1 of the NHANES 2005-2018
# cohort (04_deephit.py --part final). it gives the cumulative incidence of
# cardiovascular and cancer death at the chosen horizons. it was developed to
# compare methods and has not been validated elsewhere: not for clinical use.
#
# usage (from the project folder):
#   python scripts/predict_deephit.py --input people.csv --output risks.csv
#   python scripts/predict_deephit.py --input people.csv --output risks.csv --times 60 120
#
# the input needs the same 19 columns as scripts/predict_models.R (see there for
# the coding), with no missing values. the output has one row per input row,
# risks as proportions: deephit_cv_60, deephit_cv_120, deephit_cancer_60, ...

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from pycox.models import DeepHit


class Reshape3D(torch.nn.Module):
    def __init__(self, k, t):
        super().__init__()
        self.k, self.t = k, t

    def forward(self, x):
        return x.view(-1, self.k, self.t)


def build_net(n_in, p, n_dur):
    """the same architecture as 04_deephit.py"""
    layers, prev = [], n_in
    for _ in range(p["num_layers"]):
        layers += [torch.nn.Linear(prev, p["num_nodes"]), torch.nn.BatchNorm1d(p["num_nodes"]),
                   torch.nn.ReLU(), torch.nn.Dropout(p["dropout"])]
        prev = p["num_nodes"]
    layers += [torch.nn.Linear(prev, 3 * n_dur), Reshape3D(3, n_dur)]
    return torch.nn.Sequential(*layers)


def load_model(models_dir):
    with open(os.path.join(models_dir, "deephit_final.json")) as f:
        spec = json.load(f)
    cuts = np.array(spec["time_grid_months"], dtype="float32")
    net = build_net(len(spec["features"]), spec["hyperparameters"], len(cuts))
    net.load_state_dict(torch.load(os.path.join(models_dir, "deephit_final.pt"), map_location="cpu"))
    net.eval()
    return DeepHit(net, duration_index=cuts, device="cpu"), spec


def features(df, spec):
    """binary 0/1, one column per categorical level, continuous standardised with the
    training mean and sd, in the training column order"""
    miss = [c for c in spec["continuous"] + spec["binary"] + list(spec["categorical_levels"]) if c not in df]
    if miss:
        raise SystemExit("missing columns: " + ", ".join(miss))
    out = df[spec["continuous"] + spec["binary"]].astype("float32").copy()
    for var, levels in spec["categorical_levels"].items():
        bad = set(df[var].astype(str)) - set(levels)
        if bad:
            raise SystemExit(f"unknown level(s) in {var}: {sorted(bad)}")
        for lev in levels:
            out[f"{var}={lev}"] = (df[var] == lev).astype("float32")
    for c in spec["continuous"]:
        out[c] = (out[c] - spec["scaler_mean"][c]) / spec["scaler_sd"][c]
    if out.isna().any().any():
        raise SystemExit("input has missing values; impute them first")
    return out[spec["features"]].values.astype("float32")


def predict(df, models_dir="models", times=(60, 120)):
    model, spec = load_model(models_dir)
    cuts = np.array(spec["time_grid_months"])
    cif = model.predict_cif(features(df, spec))          # (3 causes, grid, people)
    res = pd.DataFrame(index=df.index)
    for cn, c in {"cv": 1, "cancer": 2}.items():
        for t in times:
            j = max(np.searchsorted(cuts, t, side="right") - 1, 0)   # last grid point <= t
            res[f"deephit_{cn}_{t}"] = cif[c - 1, j, :]
    return res


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--times", nargs="+", type=float, default=[60, 120], help="horizons in months")
    ap.add_argument("--models-dir", default=os.path.join(root, "models"))
    a = ap.parse_args()
    df = pd.read_csv(a.input)
    out = predict(df, a.models_dir, tuple(int(t) if float(t).is_integer() else t for t in a.times))
    out.to_csv(a.output, index=False)
    print(f"wrote {len(out)} rows to {a.output}")


if __name__ == "__main__":
    main()
