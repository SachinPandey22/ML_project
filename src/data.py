"""Shared data loading and splitting for the Mars Express NPWD2372 project."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "dataset.csv"
TARGET = "NPWD2372"
PREV = f"prev_{TARGET}"
GROUPS = ["influx", "influx_sum", "ftl", "dmop", "dmop_binary_grouped", "evt", "lt"]
PILOT_FEATURES = [
    "panels [J/m2]@influx", "front [J/m2]@influx", "back [J/m2]@influx",
    "left [J/m2]@influx", "right [J/m2]@influx", "up [J/m2]@influx",
    "down [J/m2]@influx", "distance_sun_mars [au]@lt", "solar_constant [W/m2]@lt",
]


def load():
    """Return the full hourly table in time order, with a datetime column and
    the previous-hour target (computed before any rows are dropped)."""
    df = pd.read_csv(CSV_PATH)
    df["time"] = pd.to_datetime(df["ut_ms"], unit="ms")
    df[PREV] = df[TARGET].shift(1)
    return df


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
