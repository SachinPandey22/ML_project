"""Preliminary improvements, scored on VALIDATION only (test stays untouched).
Compares feature sets with a linear model and a quick Random Forest."""
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import ROOT, TARGET, PREV, PILOT_FEATURES, load, feature_columns, split_masks

df = load()
tr, va, _ = split_masks(len(df))
LAGS = [7, 14, 21]
for k in LAGS:
    df[f"lag{k}"] = df[TARGET].shift(k)
lag_cols = [f"lag{k}" for k in LAGS]
has_y = df[TARGET].notna()
fit, ev = tr & has_y, va & has_y
y = df[TARGET]

feature_sets = {
    "pilot 10": PILOT_FEATURES + [PREV],
    "pilot 10 + orbit lags": PILOT_FEATURES + [PREV] + lag_cols,
    "all 484 + lags": feature_columns(df) + [PREV] + lag_cols,
}


def linear(alpha_search):
    reg = RidgeCV(alphas=np.logspace(-2, 4, 13)) if alpha_search else LinearRegression()
    return make_pipeline(SimpleImputer(strategy="median"), VarianceThreshold(), StandardScaler(), reg)


def forest():
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestRegressor(n_estimators=100, min_samples_leaf=5, max_features=0.3,
                                               n_jobs=-1, random_state=42))


runs = [
    ("Linear Regression", "pilot 10", linear(False)),
    ("Linear Regression", "pilot 10 + orbit lags", linear(False)),
    ("Ridge (CV alpha)", "all 484 + lags", linear(True)),
    ("Random Forest", "pilot 10 + orbit lags", forest()),
    ("Random Forest", "all 484 + lags", forest()),
]
rows = []
for model, fs, pipe in runs:
    cols = feature_sets[fs]
    t0 = time.time()
    pipe.fit(df.loc[fit, cols], y[fit])
    pred = pipe.predict(df.loc[ev, cols])
    rows.append({"model": model, "features": fs, "n inputs": len(cols),
                 "val MAE": mean_absolute_error(y[ev], pred),
                 "val RMSE": root_mean_squared_error(y[ev], pred),
                 "fit time (s)": time.time() - t0})
    print(rows[-1], flush=True)

res = pd.DataFrame(rows)
table = res.to_markdown(index=False, floatfmt=(".0f", ".0f", ".0f", ".5f", ".5f", ".1f"))
(ROOT / "results" / "prelim_improvements.md").write_text(table + "\n")
print(table)
