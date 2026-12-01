"""Shared data loading, lag features, splitting and preprocessing for the
Mars Express NPWD2372 project.

Missing-value policy (applies to every script):
- Target lags are computed on the full hourly series *before* any row is dropped.
- Rows whose target or any target lag is missing are dropped from fitting and
  scoring (`usable_mask`). Lags are never filled with a constant, so no
  artificial flat values enter the series. Every model is scored on the same rows.
- Missing *context* inputs (mostly the solar-influx sums) are filled with the
  training median, and a missing-indicator column is added for each of them.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "dataset.csv"
FIG = ROOT / "figures"
RES = ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

SEED = 42
TARGET = "NPWD2372"
PREV = "lag1"
GROUPS = ["influx", "influx_sum", "ftl", "dmop", "dmop_binary_grouped", "evt", "lt"]
PILOT_FEATURES = [
    "panels [J/m2]@influx", "front [J/m2]@influx", "back [J/m2]@influx",
    "left [J/m2]@influx", "right [J/m2]@influx", "up [J/m2]@influx",
    "down [J/m2]@influx", "distance_sun_mars [au]@lt", "solar_constant [W/m2]@lt",
]
ORBIT_LAGS = ["lag1", "lag7", "lag14", "lag21"]          # previous hour + 1-3 orbits back
EXTRA_LAG_HOURS = [2, 3, 4, 5, 6, 28]                    # step-7 engineered lags
ENGINEERED = [f"lag{k}" for k in EXTRA_LAG_HOURS] + ["roll7_mean", "roll7_std"]
ALL_LAG_COLS = ORBIT_LAGS + [f"lag{k}" for k in EXTRA_LAG_HOURS]


def load():
    """Full hourly table in time order, with a datetime column and target lags
    (computed on the complete series, before any rows are dropped)."""
    df = pd.read_csv(CSV_PATH)
    df["time"] = pd.to_datetime(df["ut_ms"], unit="ms")
    y = df[TARGET]
    for k in [1, 7, 14, 21] + EXTRA_LAG_HOURS:
        df[f"lag{k}"] = y.shift(k)
    past7 = pd.concat([y.shift(k) for k in range(1, 8)], axis=1)
    df["roll7_mean"] = past7.mean(axis=1, skipna=False)   # mean of the last orbit
    df["roll7_std"] = past7.std(axis=1, skipna=False)
    return df


def usable_mask(df):
    """Rows with a target and every lag present: the only rows we fit or score."""
    return (df[[TARGET] + ALL_LAG_COLS + ["roll7_mean"]].notna().all(axis=1)).to_numpy()


def group_of(col):
    """Feature group from the column-name suffix, e.g. '...@influx_sum'."""
    if "@" in col:
        return col.rsplit("@", 1)[1]
    return "target" if col.startswith("NPWD") else "other"


def feature_columns(df):
    return [c for c in df.columns if group_of(c) in GROUPS]


def target_columns(df):
    return [c for c in df.columns if c.startswith("NPWD")]


def split_masks(n, train=0.6, val=0.2):
    """Chronological train / validation / test boolean masks."""
    idx = np.arange(n)
    a, b = int(train * n), int((train + val) * n)
    return idx < a, (idx >= a) & (idx < b), idx >= b


def feature_sets(df):
    context = feature_columns(df)
    return {
        "pilot 10": PILOT_FEATURES + [PREV],
        "pilot 10 + orbit lags": PILOT_FEATURES + ORBIT_LAGS,
        "all 484 + orbit lags": context + ORBIT_LAGS,
        "all 484 + engineered": context + ORBIT_LAGS + ENGINEERED,
    }


def prep(scale=True):
    """Train-fitted preprocessing: median imputation of context inputs with
    missing indicators, drop constant columns, optionally standardize."""
    steps = [SimpleImputer(strategy="median", add_indicator=True), VarianceThreshold()]
    if scale:
        steps.append(StandardScaler())
    return make_pipeline(*steps)


def tscv(n_splits=4):
    """Time-ordered CV used for all hyperparameter tuning, inside the fit period."""
    return TimeSeriesSplit(n_splits=n_splits)


def scores(y_true, y_pred):
    from sklearn.metrics import mean_absolute_error, root_mean_squared_error
    return mean_absolute_error(y_true, y_pred), root_mean_squared_error(y_true, y_pred)


def design(df, fit_mask, *eval_masks):
    """Imputed design matrices (pandas, named columns) for every candidate input.
    Preprocessing is fitted on `fit_mask` rows only; select columns by name."""
    cols = feature_sets(df)["all 484 + engineered"]
    pre = prep(scale=False).set_output(transform="pandas").fit(df.loc[fit_mask, cols])
    return [pre.transform(df.loc[m, cols]) for m in (fit_mask, *eval_masks)]


def named_sets(selected, columns):
    """Feature sets used from step 6 on, as column names of `design` output."""
    top50 = selected["RF importance top 50"] + ORBIT_LAGS
    return {
        "all + orbit lags": [c for c in columns if c not in ENGINEERED],
        "RF top 50 + orbit lags": top50,
        "RF top 50 + engineered": top50 + ENGINEERED,
    }
