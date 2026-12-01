"""Steps 6-7 — tune Random Forest (bagging) and HistGradientBoosting (boosting),
then test engineered lag features.

Hyperparameters are searched with RandomizedSearchCV + TimeSeriesSplit inside the
TRAINING period only. The validation split is used once per finalist to confirm
the choice and to decide whether the engineered features stay (step 7).
Writes results/tuning.md and results/final_config.json (read by final_eval.py).
"""
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import RandomizedSearchCV

from data import (FIG, RES, SEED, TARGET, load, split_masks, usable_mask, design,
                  named_sets, tscv, scores)

df = load()
tr, va, _ = split_masks(len(df))
ok = usable_mask(df)
fit, ev = tr & ok, va & ok
Xtr, Xva = design(df, fit, ev)
y_tr, y_va = df.loc[fit, TARGET].to_numpy(), df.loc[ev, TARGET].to_numpy()
selected = json.loads((RES / "selected_features.json").read_text())
SETS = named_sets(selected, Xtr.columns)

MODELS = {
    "Random Forest": (
        RandomForestRegressor(n_jobs=1, random_state=SEED),
        {"n_estimators": [200, 400], "max_depth": [None, 20, 30],
         "min_samples_leaf": [1, 2, 5, 10], "max_features": [0.2, 0.3, 0.5, "sqrt"]},
        12,
        {"n_estimators": 100, "min_samples_leaf": 5, "max_features": 0.3},   # untuned (step 5)
    ),
    "HistGradientBoosting": (
        HistGradientBoostingRegressor(early_stopping=False, random_state=SEED),
        {"learning_rate": loguniform(0.02, 0.2), "max_iter": [300, 600, 1000],
         "max_leaf_nodes": [15, 31, 63, 127], "min_samples_leaf": [10, 20, 50],
         "l2_regularization": loguniform(1e-3, 10)},
        20,
        {},                                                                     # library defaults
    ),
}


def evaluate(est, cols):
    t0 = time.time()
    est.fit(Xtr[cols], y_tr)
    secs = time.time() - t0
    return (*scores(y_va, est.predict(Xva[cols])), secs, est)


rows, config, cv_rows = [], {}, []
for mname, (base, space, n_iter, untuned) in MODELS.items():
    cols = SETS["RF top 50 + orbit lags"]
    # --- Step 6: search inside train with time-ordered folds --------------
    search = RandomizedSearchCV(base, space, n_iter=n_iter, cv=tscv(4),
                                scoring="neg_mean_absolute_error", n_jobs=-1,
                                random_state=SEED, refit=False)
    t0 = time.time()
    search.fit(Xtr[cols], y_tr)
    print(f"{mname}: search {time.time() - t0:.0f}s, best CV MAE {-search.best_score_:.5f}",
          search.best_params_, flush=True)
    best = {k: (float(v) if isinstance(v, np.floating) else v) for k, v in search.best_params_.items()}
    cv = pd.DataFrame(search.cv_results_).sort_values("rank_test_score").head(5)
    for _, r in cv.iterrows():
        cv_rows.append({"model": mname, "params": json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                                              for k, v in r.params.items()}),
                        "CV MAE (train folds)": -r.mean_test_score, "CV MAE std": r.std_test_score})

    # --- Confirm on validation: untuned vs tuned, and step 7 features ------
    variants = [("untuned", untuned, "RF top 50 + orbit lags"),
                ("tuned (TS-CV)", best, "RF top 50 + orbit lags"),
                ("tuned (TS-CV)", best, "RF top 50 + engineered"),
                ("tuned (TS-CV)", best, "all + orbit lags")]
    for label, params, fs in variants:
        est = base.__class__(**{**base.get_params(), **params, "n_jobs": -1} if mname == "Random Forest"
                             else {**base.get_params(), **params})
        mae, rmse, secs, est = evaluate(est, SETS[fs])
        rows.append({"model": mname, "params": label, "features": fs, "n inputs": len(SETS[fs]),
                     "val MAE": mae, "val RMSE": rmse, "fit time (s)": secs})
        print(rows[-1], flush=True)
    # step 7 rule: keep engineered features only if validation MAE improves
    tuned = [r for r in rows if r["model"] == mname and r["params"].startswith("tuned")]
    eng_better = tuned[1]["val MAE"] < tuned[0]["val MAE"]
    config[mname] = {"params": best,
                     "features": "RF top 50 + engineered" if eng_better else "RF top 50 + orbit lags"}

res = pd.DataFrame(rows)
cvdf = pd.DataFrame(cv_rows)
best_model = min(config, key=lambda m: res[(res.model == m) & (res.features == config[m]["features"])
                                           & res.params.str.startswith("tuned")]["val MAE"].iloc[0])
config["best"] = best_model
(RES / "final_config.json").write_text(json.dumps(config, indent=1))

# Permutation importance of the chosen model on validation
mname = best_model
base = MODELS[mname][0]
params = {**base.get_params(), **config[mname]["params"]}
if mname == "Random Forest":
    params["n_jobs"] = -1
cols = SETS[config[mname]["features"]]
est = base.__class__(**params).fit(Xtr[cols], y_tr)
pi = permutation_importance(est, Xva[cols], y_va, scoring="neg_mean_absolute_error",
                            n_repeats=5, random_state=SEED, n_jobs=-1)
imp = pd.Series(pi.importances_mean, index=cols).sort_values(ascending=False)
top = imp.head(15)[::-1]
fig, ax = plt.subplots(figsize=(7, 5))
ax.barh([c.split(" [")[0] + ("@" + c.rsplit("@", 1)[1] if "@" in c else "") for c in top.index],
        top.values * 1000, color="tab:green")
ax.set(title=f"{mname}:\npermutation importance on validation",
       xlabel="increase in MAE when shuffled (mA)")
fig.tight_layout(); fig.savefig(FIG / "permutation_importance.png", dpi=150); plt.close(fig)

fmt = dict(index=False, floatfmt=".5f")
txt = ["## Step 6 — hyperparameter search (RandomizedSearchCV, TimeSeriesSplit(4) inside train)", "",
       "Top-5 configurations per model by mean CV MAE over the four time-ordered folds:", "",
       cvdf.to_markdown(**fmt), "",
       "## Steps 6-7 — finalists on validation (fit on train)", "",
       res.to_markdown(**fmt), "",
       "Chosen configuration (engineered features kept only if validation MAE improved):", "",
       "```json", json.dumps(config, indent=1), "```", "",
       f"## Permutation importance — {mname} on validation (top 15, MAE increase in A)", "",
       imp.head(15).to_frame("importance").to_markdown(floatfmt=".5f"), ""]
(RES / "tuning.md").write_text("\n".join(txt))
print("\n".join(txt))
