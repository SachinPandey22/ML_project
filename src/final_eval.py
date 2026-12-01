"""Step 8 — final evaluation: the ONLY script that touches the test period.

Every model (baselines + tuned) is scored in one pass:
- "val" columns: fitted on train, scored on validation (same numbers as earlier steps);
- "test" columns: refitted on train + validation, scored once on test.
Hyperparameters and feature sets come from results/final_config.json (chosen
with TimeSeriesSplit CV inside train); feature selection is the train-only one.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LassoCV, LinearRegression
from sklearn.pipeline import make_pipeline

from data import (FIG, RES, SEED, TARGET, PILOT_FEATURES, ORBIT_LAGS, PREV, load, split_masks,
                  usable_mask, design, named_sets, prep, tscv, scores, feature_sets)

df = load()
tr, va, te = split_masks(len(df))
ok = usable_mask(df)
y = df[TARGET]
selected = json.loads((RES / "selected_features.json").read_text())
config = json.loads((RES / "final_config.json").read_text())
FS = feature_sets(df)
ALPHAS = np.logspace(-7, 5, 25)


def predict_all(fit, ev):
    """Fit every model on `fit` rows, return predictions for `ev` rows."""
    y_fit = y[fit].to_numpy()
    Xf, Xe = design(df, fit, ev)
    sets = named_sets(selected, Xf.columns)
    out = {
        "Training median": np.full(ev.sum(), np.median(y_fit)),
        "Previous hour": df.loc[ev, PREV].to_numpy(),
        "Same time last orbit (lag 7 h)": df.loc[ev, "lag7"].to_numpy(),
    }
    for name, cols in [("Linear Regression (pilot 10)", FS["pilot 10"]),
                       ("Linear Regression (pilot 10 + orbit lags)", PILOT_FEATURES + ORBIT_LAGS)]:
        out[name] = make_pipeline(prep(), LinearRegression()).fit(df.loc[fit, cols], y_fit) \
                                                             .predict(df.loc[ev, cols])
    cols = FS["all 484 + orbit lags"]
    lasso = make_pipeline(prep(), LassoCV(alphas=ALPHAS, cv=tscv(), max_iter=5000))
    out["Lasso (all 484 + orbit lags)"] = lasso.fit(df.loc[fit, cols], y_fit).predict(df.loc[ev, cols])
    for mname, cls, extra in [("Random Forest", RandomForestRegressor, {"n_jobs": -1}),
                              ("HistGradientBoosting", HistGradientBoostingRegressor,
                               {"early_stopping": False})]:
        c = config[mname]
        est = cls(random_state=SEED, **extra, **c["params"])
        cols = sets[c["features"]]
        out[f"{mname} (tuned, {c['features']})"] = est.fit(Xf[cols], y_fit).predict(Xe[cols])
        print("done", mname, flush=True)
    return out


val_fit, val_ev = tr & ok, va & ok
test_fit, test_ev = (tr | va) & ok, te & ok
pv = predict_all(val_fit, val_ev)
pt = predict_all(test_fit, test_ev)      # the single test pass

rows = []
for m in pv:
    vm, vr = scores(y[val_ev], pv[m])
    tm, trm = scores(y[test_ev], pt[m])
    rows.append({"model": m, "val MAE": vm, "val RMSE": vr, "test MAE": tm, "test RMSE": trm})
res = pd.DataFrame(rows)
base_lr = res.loc[res.model == "Linear Regression (pilot 10)", "test MAE"].item()
base_med = res.loc[res.model == "Training median", "test MAE"].item()
res["test MAE vs median"] = (res["test MAE"] / base_med - 1).map("{:+.1%}".format)
res["test MAE vs LR baseline"] = (res["test MAE"] / base_lr - 1).map("{:+.1%}".format)
table = res.to_markdown(index=False, floatfmt=".5f")

# Error by test month for the best model vs the LR baseline (drift check)
best = [m for m in pt if m.startswith(config["best"])][0]
t = df.time[test_ev].dt.to_period("M")
yt = y[test_ev].to_numpy()
monthly = pd.DataFrame({
    "LR baseline MAE": pd.Series(np.abs(yt - pt["Linear Regression (pilot 10)"])).groupby(t.values, sort=True).mean(),
    f"{config['best']} MAE": pd.Series(np.abs(yt - pt[best])).groupby(t.values, sort=True).mean(),
    "mean current": pd.Series(yt).groupby(t.values, sort=True).mean(),
})
txt = ["## Final comparison — validation (fit on train) and test (refit on train + validation, scored once)",
       "", f"Rows scored: validation {val_ev.sum():,}, test {test_ev.sum():,}.", "", table, "",
       f"## Test error by month — {best} vs Linear Regression baseline", "",
       monthly.to_markdown(floatfmt=".5f"), ""]
(RES / "final_test.md").write_text("\n".join(txt))
print("\n".join(txt))

# ---------------------------------------------------------------- figures
time_ev = df.time[test_ev]
w = slice(0, 24 * 7)
fig, axes = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw={"width_ratios": [2, 1]})
axes[0].plot(time_ev.iloc[w], yt[w], color="black", lw=1.2, label="actual")
axes[0].plot(time_ev.iloc[w], pt["Linear Regression (pilot 10)"][w], color="tab:blue", lw=1,
             label="Linear Regression (baseline)")
axes[0].plot(time_ev.iloc[w], pt[best][w], color="tab:green", lw=1, label=f"{config['best']} (tuned)")
axes[0].set(title="Test period, first week", ylabel="current (A)")
axes[0].tick_params(axis="x", labelrotation=30); axes[0].legend(fontsize=8)
axes[1].scatter(yt, pt[best], s=2, alpha=0.2, color="tab:green")
lim = [yt.min(), yt.max()]
axes[1].plot(lim, lim, color="red", lw=1)
axes[1].set(title=f"{config['best']}, test set", xlabel="actual (A)", ylabel="predicted (A)")
fig.tight_layout(); fig.savefig(FIG / "final_actual_vs_pred.png", dpi=150); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for m, c in [("Linear Regression (pilot 10)", "tab:blue"), (best, "tab:green")]:
    axes[0].hist(yt - pt[m], bins=120, range=(-0.15, 0.15), alpha=0.5, color=c,
                 label=m.split(" (")[0])
axes[0].set(title="Test residuals (actual − predicted)", xlabel="residual (A)", ylabel="hours")
axes[0].legend()
mo = monthly.index.to_timestamp()
axes[1].plot(mo, monthly.iloc[:, 0], marker="o", color="tab:blue", label="Linear Regression")
axes[1].plot(mo, monthly.iloc[:, 1], marker="o", color="tab:green", label=config["best"])
axes[1].set(title="Test MAE by month", ylabel="MAE (A)", ylim=(0, None))
axes[1].tick_params(axis="x", labelrotation=30); axes[1].legend()
fig.tight_layout(); fig.savefig(FIG / "final_residuals.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 4.5))
r = res.sort_values("test MAE", ascending=False)
labels = [m.replace(" (tuned, RF top 50 + engineered)", " (tuned)") for m in r.model]
y_pos = np.arange(len(r))
ax.barh(y_pos - 0.2, r["val MAE"], height=0.4, color="lightgray", label="validation")
ax.barh(y_pos + 0.2, r["test MAE"], height=0.4, color="tab:green", label="test")
for i, v in enumerate(r["test MAE"]):
    ax.text(v, i + 0.2, f" {v:.4f}", va="center", fontsize=8)
ax.set_yticks(y_pos, labels)
ax.set(title="MAE by model: validation vs. test", xlabel="MAE (A)")
ax.legend(loc="upper right")
fig.tight_layout(); fig.savefig(FIG / "final_comparison.png", dpi=150); plt.close(fig)
