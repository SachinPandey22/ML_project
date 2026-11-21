"""Baselines: training median, previous-hour current, Linear Regression on the
10 pilot inputs. Validation uses a fit on train; test uses a refit on train+val."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import ROOT, TARGET, PREV, PILOT_FEATURES, load, split_masks

FIG = ROOT / "figures"
RES = ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

df = load()
tr, va, te = split_masks(len(df))
has_y = df[TARGET].notna().to_numpy()
X = df[PILOT_FEATURES + [PREV]]
y = df[TARGET]


def predict_all(fit_mask, eval_mask):
    fit, ev = fit_mask & has_y, eval_mask & has_y
    med = y[fit].median()
    lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LinearRegression())
    lr.fit(X[fit], y[fit])
    return ev, {
        "Training median": np.full(ev.sum(), med),
        "Previous hour": df.loc[ev, PREV].fillna(med).to_numpy(),
        "Same time last orbit (lag 7 h)": df[TARGET].shift(7)[ev].fillna(med).to_numpy(),
        "Linear Regression": lr.predict(X[ev]),
    }


rows, preds = [], {}
for name, fit_mask, eval_mask in [("val", tr, va), ("test", tr | va, te)]:
    ev, p = predict_all(fit_mask, eval_mask)
    preds[name] = (ev, p)
    for model, yhat in p.items():
        rows.append({"model": model, "split": name,
                     "MAE": mean_absolute_error(y[ev], yhat),
                     "RMSE": root_mean_squared_error(y[ev], yhat)})

res = pd.DataFrame(rows).pivot(index="model", columns="split", values=["MAE", "RMSE"])
res.columns = [f"{s} {m}" for m, s in res.columns]
res = res[["val MAE", "val RMSE", "test MAE", "test RMSE"]].sort_values("val MAE", ascending=False)
med_test = res.loc["Training median", "test MAE"]
res["test MAE vs median"] = (res["test MAE"] / med_test - 1).map("{:+.1%}".format)
table = res.to_markdown(floatfmt=".5f")
(RES / "baselines.md").write_text(table + "\n")
print(table)

# Actual vs predicted on test: two-week window and scatter
ev, p = preds["test"]
t, yt = df.time[ev], y[ev].to_numpy()
w = slice(0, 24 * 14)
fig, axes = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw={"width_ratios": [2, 1]})
axes[0].plot(t.iloc[w], yt[w], color="black", lw=1, label="actual")
for model, c in [("Previous hour", "tab:orange"), ("Linear Regression", "tab:blue")]:
    axes[0].plot(t.iloc[w], p[model][w], color=c, lw=1, alpha=0.8, label=model)
axes[0].axhline(p["Training median"][0], color="gray", ls="--", lw=1, label="Training median")
axes[0].set(title="Test period, first two weeks", ylabel="current (A)")
axes[0].tick_params(axis="x", labelrotation=30)
axes[0].legend(fontsize=8)
axes[1].scatter(yt, p["Linear Regression"], s=2, alpha=0.2)
lim = [yt.min(), yt.max()]
axes[1].plot(lim, lim, color="red", lw=1)
axes[1].set(title="Linear Regression, test set", xlabel="actual (A)", ylabel="predicted (A)")
fig.tight_layout(); fig.savefig(FIG / "baseline_actual_vs_pred.png", dpi=150); plt.close(fig)
