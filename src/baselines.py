"""Step 3 — baselines, scored on VALIDATION only (fit on train).
Test scores for every model, baselines included, are produced once in final_eval.py."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

from data import FIG, RES, TARGET, PREV, PILOT_FEATURES, load, split_masks, usable_mask, prep, scores

df = load()
tr, va, _ = split_masks(len(df))
ok = usable_mask(df)
fit, ev = tr & ok, va & ok
y = df[TARGET]
X = df[PILOT_FEATURES + [PREV]]

med = y[fit].median()
lr = make_pipeline(prep(), LinearRegression()).fit(X[fit], y[fit])
preds = {
    "Training median": np.full(ev.sum(), med),
    "Previous hour": df.loc[ev, "lag1"].to_numpy(),
    "Same time last orbit (lag 7 h)": df.loc[ev, "lag7"].to_numpy(),
    "Linear Regression (pilot 10)": lr.predict(X[ev]),
}
rows = []
for model, yhat in preds.items():
    mae, rmse = scores(y[ev], yhat)
    rows.append({"model": model, "val MAE": mae, "val RMSE": rmse})
res = pd.DataFrame(rows)
res["val MAE vs median"] = (res["val MAE"] / res.loc[0, "val MAE"] - 1).map("{:+.1%}".format)
table = res.to_markdown(index=False, floatfmt=".5f")
(RES / "baselines.md").write_text(table + "\n")
print(table)

# Actual vs predicted on validation: two-week window and scatter
t, yt = df.time[ev], y[ev].to_numpy()
w = slice(0, 24 * 14)
fig, axes = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw={"width_ratios": [2, 1]})
axes[0].plot(t.iloc[w], yt[w], color="black", lw=1, label="actual")
for model, c in [("Previous hour", "tab:orange"), ("Linear Regression (pilot 10)", "tab:blue")]:
    axes[0].plot(t.iloc[w], preds[model][w], color=c, lw=1, alpha=0.8, label=model)
axes[0].axhline(med, color="gray", ls="--", lw=1, label="Training median")
axes[0].set(title="Validation period, first two weeks", ylabel="current (A)")
axes[0].tick_params(axis="x", labelrotation=30)
axes[0].legend(fontsize=8)
axes[1].scatter(yt, preds["Linear Regression (pilot 10)"], s=2, alpha=0.2)
lim = [yt.min(), yt.max()]
axes[1].plot(lim, lim, color="red", lw=1)
axes[1].set(title="Linear Regression, validation", xlabel="actual (A)", ylabel="predicted (A)")
fig.tight_layout(); fig.savefig(FIG / "baseline_actual_vs_pred.png", dpi=150); plt.close(fig)
