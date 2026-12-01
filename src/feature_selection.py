"""Steps 4-5 — full feature set, regularized linear models, and high-dimensionality
mitigation. Everything is fitted on TRAIN; tables report VALIDATION only.

Regularization strength is chosen by TimeSeriesSplit CV inside the training
period (never shuffled K-fold). Feature selection and PCA act on the 484
context features; the four target lags (1, 7, 14, 21 h) are always kept.
"""
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.pipeline import make_pipeline

from data import (FIG, RES, SEED, TARGET, ORBIT_LAGS, load, split_masks, usable_mask,
                  feature_sets, prep, tscv, scores)

df = load()
tr, va, _ = split_masks(len(df))
ok = usable_mask(df)
fit, ev = tr & ok, va & ok
y_tr, y_va = df.loc[fit, TARGET].to_numpy(), df.loc[ev, TARGET].to_numpy()
FS = feature_sets(df)
ALPHAS = np.logspace(-7, 5, 25)


def ridge():
    return RidgeCV(alphas=ALPHAS, cv=tscv())


def forest():
    return RandomForestRegressor(n_estimators=100, min_samples_leaf=5, max_features=0.3,
                                 n_jobs=-1, random_state=SEED)


def run(model_name, set_name, n_inputs, model, Xtr, Xva, extra=None):
    t0 = time.time()
    model.fit(Xtr, y_tr)
    secs = time.time() - t0
    mae, rmse = scores(y_va, model.predict(Xva))
    row = {"model": model_name, "features": set_name, "n inputs": n_inputs,
           "val MAE": mae, "val RMSE": rmse, "fit time (s)": secs, **(extra or {})}
    print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    return row, model


# --------------------------------------------------------------------------
# Step 4: linear models on the small and the full feature sets
# --------------------------------------------------------------------------
step4 = []
for fs in ["pilot 10", "pilot 10 + orbit lags", "all 484 + orbit lags"]:
    cols = FS[fs]
    for name, reg in [("Linear Regression", LinearRegression()), ("Ridge (TS-CV alpha)", ridge()),
                      ("Lasso (TS-CV alpha)", LassoCV(alphas=ALPHAS, cv=tscv(), max_iter=5000))]:
        pipe = make_pipeline(prep(), reg)
        row, pipe = run(name, fs, len(cols), pipe, df.loc[fit, cols], df.loc[ev, cols])
        est = pipe[-1]
        row["alpha"] = getattr(est, "alpha_", np.nan)
        row["non-zero coefs"] = int((np.abs(est.coef_) > 1e-10).sum())
        step4.append(row)
step4 = pd.DataFrame(step4)

# --------------------------------------------------------------------------
# Step 5: feature selection and PCA on the 484 context features
# --------------------------------------------------------------------------
cols = FS["all 484 + orbit lags"]
pre = prep().fit(df.loc[fit, cols])
names = pre.get_feature_names_out()
Xtr, Xva = pre.transform(df.loc[fit, cols]), pre.transform(df.loc[ev, cols])
is_lag = np.isin(names, ORBIT_LAGS)
lag_idx, ctx_idx = np.where(is_lag)[0], np.where(~is_lag)[0]
print(f"after imputation indicators + constant-column drop: {len(ctx_idx)} context columns", flush=True)

subsets = {"all (variance filter only)": ctx_idx}

# (a) filter: |Pearson r| with the target on train
r = np.array([np.corrcoef(Xtr[:, j], y_tr)[0, 1] for j in ctx_idx])
order = ctx_idx[np.argsort(-np.abs(r))]
for k in [25, 50, 100]:
    subsets[f"filter: top {k} by |r|"] = order[:k]

# (b) embedded: Lasso non-zero coefficients (alpha by TS-CV on train)
lasso = LassoCV(alphas=ALPHAS, cv=tscv(), max_iter=5000).fit(Xtr[:, ctx_idx], y_tr)
subsets[f"Lasso non-zero (alpha={lasso.alpha_:.0e})"] = ctx_idx[np.abs(lasso.coef_) > 1e-10]

# (c) embedded: Random Forest impurity importance, fitted on train
rf_imp = forest().fit(Xtr[:, ctx_idx], y_tr).feature_importances_
rank = ctx_idx[np.argsort(-rf_imp)]
for k in [25, 50, 100]:
    subsets[f"RF importance top {k}"] = rank[:k]

step5 = []
selected = {}
for sname, idx in subsets.items():
    use = np.r_[idx, lag_idx]
    selected[sname] = names[idx].tolist()
    for mname, model in [("Ridge (TS-CV alpha)", ridge()), ("Random Forest", forest())]:
        row, _ = run(mname, sname, len(use), model, Xtr[:, use], Xva[:, use])
        step5.append(row)

# (d) projection: PCA on the standardized context features (fit on train)
pca_full = PCA(random_state=SEED).fit(Xtr[:, ctx_idx])
cum = np.cumsum(pca_full.explained_variance_ratio_)
k90, k95, k99 = (int(np.searchsorted(cum, q) + 1) for q in (0.90, 0.95, 0.99))
for k, label in [(10, "PCA 10 comps"), (k90, f"PCA {k90} comps (90% var)"),
                 (k95, f"PCA {k95} comps (95% var)"), (k99, f"PCA {k99} comps (99% var)")]:
    p = PCA(n_components=k, random_state=SEED).fit(Xtr[:, ctx_idx])
    Ztr = np.c_[p.transform(Xtr[:, ctx_idx]), Xtr[:, lag_idx]]
    Zva = np.c_[p.transform(Xva[:, ctx_idx]), Xva[:, lag_idx]]
    for mname, model in [("Ridge (TS-CV alpha)", ridge()), ("Random Forest", forest())]:
        row, _ = run(mname, label, Ztr.shape[1], model, Ztr, Zva)
        step5.append(row)
step5 = pd.DataFrame(step5)

# --------------------------------------------------------------------------
# Outputs
# --------------------------------------------------------------------------
fmt = dict(index=False, floatfmt=".5f")
txt = ["## Step 4 — linear models (fit on train, scored on validation)", "",
       step4.to_markdown(**fmt), "",
       f"## Step 5 — feature selection / PCA on {len(ctx_idx)} context columns "
       "(+ 4 target lags always kept)", "",
       step5.sort_values(["model", "val MAE"]).to_markdown(**fmt), "",
       f"PCA: {k90} / {k95} / {k99} components explain 90% / 95% / 99% of the "
       f"variance of {len(ctx_idx)} standardized context columns.", ""]
(RES / "feature_selection.md").write_text("\n".join(txt))
(RES / "selected_features.json").write_text(json.dumps(selected, indent=1))
print("\n".join(txt))

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(np.arange(1, len(cum) + 1), cum)
for k, q in [(k90, 0.90), (k95, 0.95), (k99, 0.99)]:
    ax.axvline(k, color="gray", ls=":", lw=1)
    ax.text(k, q - 0.08, f" {k}", color="gray")
ax.set(title="PCA on standardized context features (train)", xlabel="components",
       ylabel="cumulative explained variance", ylim=(0, 1.02))
fig.tight_layout(); fig.savefig(FIG / "pca_variance.png", dpi=150); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
order_sets = step5[step5.model == "Random Forest"].sort_values("val MAE").features.tolist()
for ax, m in zip(axes, ["Ridge (TS-CV alpha)", "Random Forest"]):
    s = step5[step5.model == m].set_index("features").loc[order_sets]
    ax.barh(s.index, s["val MAE"], color="tab:blue" if m.startswith("Ridge") else "tab:green")
    for i, (v, n) in enumerate(zip(s["val MAE"], s["n inputs"])):
        ax.text(v, i, f" {v:.4f} ({n})", va="center", fontsize=8)
    ax.set(title=f"{m}: validation MAE by feature set", xlabel="val MAE (A)")
    ax.invert_yaxis()
fig.tight_layout(); fig.savefig(FIG / "feature_set_comparison.png", dpi=150); plt.close(fig)
