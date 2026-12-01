"""Exploratory data analysis: figures go to figures/, tables to results/eda.md."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import FIG, RES, TARGET, PREV, GROUPS, load, group_of, feature_columns, split_masks, usable_mask

df = load()
tr, va, te = split_masks(len(df))
y = df[TARGET]
feats = feature_columns(df)
out = []

# --- Overview -----------------------------------------------------------
n, d = df.shape[0], 518
miss = int(df.iloc[:, :d].isna().sum().sum())   # the 518 original columns only
out += ["## Overview", "",
        f"- Rows: {n:,}; columns in file: {d}; cells: {n * d:,}",
        f"- Missing cells: {miss:,} ({miss / (n * d):.2%}); present: {n * d - miss:,}",
        f"- Time span: {df.time.iloc[0]} to {df.time.iloc[-1]}; step: "
        f"{sorted(set(df.ut_ms.diff().dropna() / 3.6e6))} h",
        f"- Split boundaries: train ends {df.time[tr].iloc[-1]}, "
        f"validation ends {df.time[va].iloc[-1]}", ""]

# --- Missing and constant columns per group (constant = on train) --------
rows = []
for g in GROUPS:
    cols = [c for c in feats if group_of(c) == g]
    sub = df.loc[tr, cols]
    rows.append({
        "group": g, "columns": len(cols),
        "missing cells": int(df[cols].isna().sum().sum()),
        "cols with any missing": int(df[cols].isna().any().sum()),
        "constant on train": int((sub.nunique(dropna=True) <= 1).sum()),
        "mostly zero (>99% on train)": int(((sub == 0).mean() > 0.99).sum()),
    })
grp = pd.DataFrame(rows)
out += ["## Feature groups: missing and constant columns", "", grp.to_markdown(index=False), ""]

# --- Target statistics per split (drift check) --------------------------
def stats(s):
    return {"n": int(s.notna().sum()), "missing": int(s.isna().sum()), "mean": s.mean(),
            "std": s.std(), "min": s.min(), "median": s.median(), "max": s.max()}
st = pd.DataFrame({k: stats(y[m]) for k, m in [("train", tr), ("validation", va), ("test", te)]}).T
out += [f"## `{TARGET}` statistics by split (A)", "", st.to_markdown(floatfmt=".5f"), ""]

# --- Rows dropped by the missing-value policy (target or any lag missing) --
ok = usable_mask(df)
gap = y.isna()
runs = (gap != gap.shift()).cumsum()[gap].value_counts()
out += ["## Rows used for fitting and scoring", "",
        f"- Missing-target gaps: {len(runs)} runs, median length {int(runs.median())} h, "
        f"longest {int(runs.max())} h",
        "- Rows dropped because the target or a target lag is missing: "
        + ", ".join(f"{lab} {int((~ok & m).sum())} of {int(m.sum())}"
                    for lab, m in [("train", tr), ("validation", va), ("test", te)]),
        f"- Rows used: train {int((ok & tr).sum()):,}, validation {int((ok & va).sum()):,}, "
        f"test {int((ok & te).sum()):,}", ""]

# --- Outliers on the training target ------------------------------------
yt = y[tr].dropna()
q1, q3 = yt.quantile([0.25, 0.75])
iqr = q3 - q1
lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
z = (yt - yt.mean()) / yt.std()
out += ["## Outliers (train target)", "",
        f"- IQR fences: [{lo:.5f}, {hi:.5f}] A → {int(((yt < lo) | (yt > hi)).sum())} "
        f"points outside ({((yt < lo) | (yt > hi)).mean():.2%})",
        f"- |z| > 4: {int((z.abs() > 4).sum())} points", ""]

# --- Autocorrelation ----------------------------------------------------
ac = {lag: y.autocorr(lag) for lag in [1, 2, 3, 6, 12, 24]}
out += ["## Target autocorrelation", "",
        "| lag (h) | " + " | ".join(map(str, ac)) + " |",
        "|---|" + "---:|" * len(ac),
        "| r | " + " | ".join(f"{v:.3f}" for v in ac.values()) + " |", ""]

# --- Correlation with target (train only) -------------------------------
cand = [c for c in feats + [PREV] if df.loc[tr, c].nunique() > 1]
corr = df.loc[tr, cand].corrwith(y[tr]).dropna()
top = corr.reindex(corr.abs().sort_values(ascending=False).index).head(20)
out += ["## Top-20 features by |Pearson r| with target (train)", "",
        pd.DataFrame({"feature": top.index, "group": [group_of(c) if c != PREV else "lag" for c in top.index],
                      "r": top.values}).to_markdown(index=False, floatfmt=".3f"), ""]
best_by_group = corr.abs().groupby(lambda c: group_of(c) if c != PREV else "lag").max().sort_values(ascending=False)
out += ["Strongest |r| per group: " + ", ".join(f"{g} {v:.3f}" for g, v in best_by_group.items()), ""]

(RES / "eda.md").write_text("\n".join(out))
print("\n".join(out))

# --- Figures ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(11, 3.5))
ax.plot(df.time, y, lw=0.3, color="tab:blue")
ax.plot(df.time, y.rolling(24 * 7, min_periods=1).mean(), lw=1, color="black", label="7-day mean")
for m, lab in [(va, "validation"), (te, "test")]:
    ax.axvline(df.time[m].iloc[0], color="red", ls="--", lw=1)
    ax.text(df.time[m].iloc[0], ax.get_ylim()[1] * 0.95, f" {lab}", color="red", va="top")
ax.set(title=f"{TARGET} hourly current, 2008–2016", ylabel="current (A)")
ax.legend(loc="upper left")
fig.tight_layout(); fig.savefig(FIG / "target_timeseries.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 3.5))
for m, lab in [(tr, "train"), (va, "validation"), (te, "test")]:
    ax.hist(y[m].dropna(), bins=80, alpha=0.5, density=True, label=lab)
ax.axvline(lo, color="gray", ls=":"); ax.axvline(hi, color="gray", ls=":", label="IQR fences")
ax.set(title=f"{TARGET} distribution by split", xlabel="current (A)", ylabel="density")
ax.legend(); fig.tight_layout(); fig.savefig(FIG / "target_hist.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.barh(grp.group, grp["missing cells"], color="tab:orange")
ax.set(title="Missing cells per feature group", xlabel="missing cells")
fig.tight_layout(); fig.savefig(FIG / "missing_by_group.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 5))
t10 = top.head(10)[::-1]
ax.barh([c[:40] for c in t10.index], t10.values, color=np.where(t10.values > 0, "tab:green", "tab:red"))
ax.set(title="Top-10 features by |r| with target (train)", xlabel="Pearson r")
fig.tight_layout(); fig.savefig(FIG / "top_correlations.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 3.5))
lags = range(1, 49)
ax.bar(lags, [y.autocorr(k) for k in lags])
ax.set(title=f"{TARGET} autocorrelation", xlabel="lag (hours)", ylabel="r")
fig.tight_layout(); fig.savefig(FIG / "autocorrelation.png", dpi=150); plt.close(fig)
