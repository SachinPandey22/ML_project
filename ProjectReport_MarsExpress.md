# Mars Express Thermal Power-Line Current Estimation Using Machine Learning

**CS 4347, Fall 2026 · Final Project Report** · Instructor: Dr. Jelena Tešić

## 1. Title & Team Information

| Name | NetID | Role |
|---|---|---|
| Sachin Pandey | ihn10 | Data pipeline, EDA, baselines, final evaluation |
| Misan Parajuli | bgg66 | Feature selection / high-dimensionality study, model tuning, evaluation |

Every number in this report is produced by the scripts in `src/` (see the README for the run order).

## 2. Abstract

We estimate the electrical current in one thermal power line (`NPWD2372`) of ESA's Mars Express spacecraft. The data are 7.5 years of hourly telemetry with 484 context features: solar energy, flight-timeline flags, operation commands and orbital events. After the proposal feedback we dropped the UCI data and switched to this real, noisy, high-dimensional dataset (33.8 million values).

Our exploratory analysis found that the current repeats with the spacecraft's ~7-hour orbit. It also showed that operation-command features carry far more signal than the solar features we started with. We kept rows in time order, fitted all preprocessing on the training period, and tuned hyperparameters with time-ordered cross-validation inside the training period. The test period was scored once, at the end.

The final model is a tuned **HistGradientBoosting** regressor. Its inputs are 50 context features selected by Random Forest importance plus the current's own recent and orbit lags. It reaches a **test MAE of 0.00986 A**, **63% lower than our Linear Regression baseline** (0.02665 A) and 67.5% lower than predicting the training median. PCA and correlation filtering made results worse. Supervised feature selection cut the input from 530 columns to 62 and improved accuracy.

**Motivation.** Spacecraft operators must budget limited onboard power. The thermal subsystem is a major and variable consumer. A model that estimates its current from known operating conditions helps check that the spacecraft behaves as expected and shows which operations drive power use. The dataset also fits the course goals: it is multi-source, sparse, partly missing and high-dimensional, with no ready-made task.

## 3. Problem Statement

**Task.** We use regression to estimate the current in `NPWD2372` (amperes) for hour *t* from:
- the context features recorded for hour *t*;
- earlier readings of the same current (hours *t−1*, *t−2*, …).

This is **same-hour estimation, not forecasting**. Some inputs describe the same hour as the target, so the model answers the question "given what the spacecraft did this hour, what current should we see?"

**How our understanding changed:**

| At the proposal | What we learned |
|---|---|
| The previous-hour current would be the key input | It is a weak predictor (r = 0.37). The current follows the **~7-hour orbit**: autocorrelation is ≈ 0.55 at lags 7, 14, 21, 28 h. |
| Start with 10 solar / distance inputs | Solar influx is the *weakest* group (best \|r\| = 0.18). **Operation commands** (`@dmop`) are the strongest. |
| Random Forest might help | Nonlinear tree ensembles cut error by ~60%. Boosting beats bagging. |
| PCA "if appropriate" | PCA **hurts**: it discards the sparse, rarely-active command columns that carry the signal. |

**Instructor feedback addressed in this report:**
1. **Test-set use.** The progress report showed baseline test scores. All comparisons now use the validation set. Every model, baselines included, is scored on the test set in one pass in `final_eval.py`.
2. **Missing targets and lags.** Rows with a missing target or any missing target lag are **dropped**, and lags are never median-filled (§5).
3. **Time-ordered tuning.** All hyperparameters (Ridge/Lasso alpha, Random Forest, boosting) are chosen with **`TimeSeriesSplit` cross-validation inside the training period**. The validation set only confirms a few finalists.

## 4. Dataset Exploration

### Description

**Source:** `ThermalPowerConsumptionMarsExpress60`, [OpenML #45716](https://www.openml.org/d/45716). The original data are ESA Mars Express telemetry, published by Petković et al. in *Scientific Data* (2022) via Figshare.

| Detail | Value |
|---|---:|
| Records | 65,952 hourly rows, 2008-08-22 → 2016-02-29, exactly 1 h apart |
| Columns | 518 numeric: 484 context features, 1 timestamp, 33 `NPWD` currents |
| Present numerical values | 33,832,008 (> 10 M course requirement) |
| Missing cells | 331,128 (0.97%) |

**Split (chronological, never shuffled):**

| Split | Share | Period |
|---|---:|---|
| Train | 60% | 2008-08 → 2013-02 |
| Validation | 20% | 2013-02 → 2014-08 |
| Test | 20% | 2014-08 → 2016-02 |

**Challenges:**
- **High dimensionality.** There are 484 sparse, correlated inputs, 331 of them command-duration columns.
- **Missing values.** 88% of the missing cells are in the solar-influx sums.
- **Constant columns.** 35 columns are constant over the training period.
- **Gaps in the target.** 459 hours of the target are missing.
- **Drift.** The current level shifts between periods.

### Missing values and constant columns

| Group | Columns | Missing cells | Constant on train | >99% zero on train |
|---|---:|---:|---:|---:|
| Solar influx (`@influx`) | 7 | 25,403 | 0 | 0 |
| Influx sums with decay (`@influx_sum`) | 70 | 290,570 | 0 | 0 |
| Flight timeline (`@ftl`) | 23 | 0 | 2 | 9 |
| Operation commands (`@dmop`) | 331 | 0 | 31 | 0 |
| Grouped commands (`@dmop_binary_grouped`) | 49 | 0 | 2 | 11 |
| Orbital events (`@evt`) | 2 | 8 | 0 | 0 |
| Long-term solar (`@lt`) | 2 | 0 | 0 | 0 |

![Missing cells by group](figures/missing_by_group.png)

The **target** is missing in 91 short gaps (median 4 h, longest 24 h): 310 hours in train, 54 in validation and 95 in test.

### Target distribution, drift and outliers

| Split | Values | Missing | Mean (A) | Std (A) | Median (A) | Max (A) |
|---|---:|---:|---:|---:|---:|---:|
| Train | 39,261 | 310 | 0.12478 | 0.03898 | 0.12070 | 0.37461 |
| Validation | 13,136 | 54 | 0.13545 | 0.04147 | 0.12841 | 0.37387 |
| Test | 13,096 | 95 | 0.13001 | 0.03891 | 0.12694 | 0.25652 |

![NPWD2372 time series](figures/target_timeseries.png)

![NPWD2372 distribution](figures/target_hist.png)

- The current mostly stays between 0.05 and 0.25 A.
- The weekly mean drifts between about 0.09 and 0.19 A, and the validation period runs higher than training. Constant predictions are therefore penalized differently in each period, so we report validation and test separately.
- **Outliers:** 130 training points (0.33%) fall outside the IQR fences [0.0131, 0.2308] A, and only 1 has |z| > 4. The two ~0.37 A spikes are isolated single hours. We keep all points, because they are plausible readings and too few to distort the fit.

### Correlations and periodicity

![Autocorrelation](figures/autocorrelation.png)

The key finding: **correlation with the previous hour is only 0.37, but at 7, 14, 21, 28 h it is ≈ 0.55.** This matches Mars Express's ~7-hour orbit. The heater current repeats per orbit, not hour to hour.

![Top correlations](figures/top_correlations.png)

| Group | Strongest \|r\| with target (train) |
|---|---:|
| Previous-hour target (`lag1`) | 0.452 |
| Grouped commands | 0.348 |
| Operation commands | 0.340 |
| Flight timeline | 0.292 |
| Influx sums | 0.236 |
| Long-term solar | 0.230 |
| Solar influx | 0.177 |
| Orbital events | 0.158 |

### Insights that guided modeling

1. Add **orbit lags** (7, 14, 21 h), not only the previous hour.
2. Use the **operation-command** features, which hold more signal than the solar features.
3. No single feature has |r| > 0.46, so we expect gains from **combining many features nonlinearly** (tree ensembles).
4. With 484 sparse inputs the **high-dimensionality** problem is real. We need selection or regularization, and constant columns can be dropped.
5. The target level drifts, so evaluation must stay **time-ordered**.

## 5. Methodology

### Data handling (all scripts, `src/data.py`)

- **Target lags** are computed on the complete hourly series *before* any row is dropped. Lags used: 1, 7, 14, 21 h, plus the step-7 additions of 2–6 h, 28 h, and the mean and std of the last 7 hours.
- **Missing target or lag → row dropped.** A row is used for fitting or scoring only if its target and every lag are present. Lags are **never imputed**, so no artificial flat values enter the dynamics.
  - This drops 862 of 39,571 train rows (2.2%), 209 of 13,190 validation rows and 238 of 13,191 test rows.
  - **Every model is scored on the same rows:** 12,981 validation and 12,953 test.
- **Missing context inputs** (mostly influx sums) are filled with the **training median**, and a **missing-indicator column** is added for each such feature. This lets a model tell imputed values from real ones.
- **Constant columns** (on the fitting period) are dropped, and features are standardized for linear models. Every statistic is fitted on the fitting period only.
- **Tuning** uses `TimeSeriesSplit` (4 folds, each fold validated on a later block) **inside the training period**. We never use shuffled K-fold or `RidgeCV`'s default leave-one-out.
- **Metrics:** MAE (primary) and RMSE, both in amperes.
  - MAE is the typical error in physical units and is robust to the few isolated spikes.
  - RMSE additionally penalizes large misses, which matter for power budgeting.
- **Seed** 42 for everything stochastic.

### Baseline approach (`src/baselines.py`)

| Baseline | Prediction |
|---|---|
| Training median | Constant: median of the training target |
| Previous hour | Current at *t−1* |
| Same time last orbit | Current at *t−7* (added after the EDA) |
| Linear Regression (pilot 10) | 7 solar-influx columns, Sun–Mars distance, solar constant, previous hour |

Results on validation (fit on train):

| Model | Val MAE (A) | Val RMSE (A) | vs. median |
|---|---:|---:|---:|
| Training median | 0.03494 | 0.04394 | — |
| Previous hour | 0.03965 | 0.05232 | +13.5% |
| Same time last orbit (lag 7 h) | 0.03150 | 0.04266 | −9.9% |
| Linear Regression (pilot 10) | **0.03126** | **0.03998** | **−10.5%** |

![Baseline predictions on validation](figures/baseline_actual_vs_pred.png)

- **Copying the previous hour is worse than a constant.** Its curve is the actual curve shifted one hour, so it misses every peak.
- Copying the value from one orbit back beats the median, which confirms the periodicity.
- Linear Regression is the best baseline but compresses predictions toward the mean. The 10 pilot inputs lack the information needed, and the relationship is nonlinear.

### Improved methods

**Step 4: full feature set and regularized linear models** (`src/feature_selection.py`). Alpha is chosen by time-ordered CV inside train.

| Model | Features | Val MAE | Val RMSE | Alpha | Non-zero coefs |
|---|---|---:|---:|---:|---:|
| Linear Regression | pilot 10 | 0.03126 | 0.03998 | — | 17 |
| Linear Regression | pilot 10 + orbit lags | 0.02490 | 0.03217 | — | 20 |
| Ridge | all 484 + orbit lags | 0.02038 | 0.02555 | 10 | 530 |
| Lasso | all 484 + orbit lags | **0.01969** | **0.02473** | 1e-5 | 324 |

(Coefficient counts include the missing-indicator columns. After indicators are added and constant columns dropped, the 488 inputs become 530 columns.)

- Orbit lags alone cut validation MAE by 20%.
- All features plus regularization cut it by another 21%.
- Lasso zeroes out 206 of the 530 columns.

**Step 5: high-dimensionality mitigation.** These methods act on the 526 context columns, and the four target lags are always kept. Each subset is scored with a Ridge model and with a fixed, untuned Random Forest (100 trees).

| Approach | Method | Inputs | Ridge val MAE | RF val MAE | RF fit time (s) |
|---|---|---:|---:|---:|---:|
| None | all columns (variance filter only) | 530 | 0.02038 | 0.01094 | 14.7 |
| Filter | top 25 / 50 / 100 by \|r\| (train) | 29–104 | 0.0242–0.0233 | 0.0178–0.0166 | 1–4 |
| Embedded | Lasso non-zero | 324 | 0.02080 | 0.01081 | 7.7 |
| Embedded | **RF importance top 50** | **54** | 0.01883 | **0.01073** | **2.6** |
| Embedded | RF importance top 25 / 100 | 29 / 104 | 0.01936 / 0.01853 | 0.01084 / 0.01074 | 1.3 / 4.9 |
| Projection | PCA 10 comps | 14 | 0.02524 | 0.02273 | 1.1 |
| Projection | PCA 106 / 141 / 203 comps (90 / 95 / 99% var.) | 110–207 | 0.0289–0.0208 | 0.0227–0.0228 | 8–17 |

![Feature-set comparison](figures/feature_set_comparison.png)

![PCA explained variance](figures/pca_variance.png)

- **Supervised embedded selection wins.** The top 50 features by Random Forest importance (computed on train) give the best forest *and* a 5.7× faster fit than all 530 columns.
- **PCA hurts badly** (forest MAE 0.0227 vs. 0.0107). Variance does not equal relevance here. The informative command columns are sparse (mostly zero) and contribute little variance, so the leading components are dominated by the smooth, high-variance solar features. Even 203 components (99% variance) do not recover them.
- **The correlation filter also underperforms.** Marginal |r| misses features whose effect is nonlinear or appears only in interactions. The forest finds them.

**Step 6: tuned nonlinear models** (`src/tuning.py`). These use the RF-top-50 inputs. Hyperparameters come from `RandomizedSearchCV` with `TimeSeriesSplit(4)` inside the training period, scored by MAE.
- Random Forest: 12 candidates over `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features`.
- HistGradientBoosting: 20 candidates over `learning_rate`, `max_iter`, `max_leaf_nodes`, `min_samples_leaf`, `l2_regularization`.

| Model | Chosen hyperparameters | Best CV MAE (train folds) |
|---|---|---:|
| Random Forest (bagging) | 200 trees, `max_depth`=30, `min_samples_leaf`=1, `max_features`=0.5 | 0.01439 ± 0.0034 |
| HistGradientBoosting (boosting) | `learning_rate`=0.024, `max_iter`=1000, `max_leaf_nodes`=15, `min_samples_leaf`=10, `l2_regularization`=1.6 | 0.01310 ± 0.0026 |

CV errors are higher than validation errors because the early folds train on less data (as little as one year).

**Step 7: engineered features.** We added lags of 2–6 h and 28 h plus the mean and std of the previous 7 hours (one orbit). By the rule set beforehand, these stay only if validation MAE improves.

| Model | Setting | Features | Inputs | Val MAE | Val RMSE | Fit (s) |
|---|---|---|---:|---:|---:|---:|
| Random Forest | untuned | RF top 50 + orbit lags | 54 | 0.01071 | 0.01437 | 2.6 |
| Random Forest | tuned | RF top 50 + orbit lags | 54 | 0.01016 | 0.01369 | 10.8 |
| Random Forest | tuned | **RF top 50 + engineered** | 62 | **0.00983** | **0.01328** | 13.4 |
| Random Forest | tuned | all + orbit lags | 530 | 0.01036 | 0.01397 | 61.3 |
| HistGradientBoosting | defaults | RF top 50 + orbit lags | 54 | 0.00966 | 0.01291 | 0.8 |
| HistGradientBoosting | tuned | RF top 50 + orbit lags | 54 | 0.00918 | 0.01227 | 5.4 |
| HistGradientBoosting | tuned | **RF top 50 + engineered** | 62 | **0.00893** | **0.01189** | 4.4 |
| HistGradientBoosting | tuned | all + orbit lags | 530 | 0.00923 | 0.01226 | 24.2 |

- Tuning helps both ensembles by about 5%.
- The engineered lags add another 3%.
- **Boosting beats bagging** (0.00893 vs. 0.00983) and fits 3× faster.
- Using all 530 columns instead of the 62 selected is both **slower and less accurate**. This is direct evidence of the high-dimensionality cost.

**What the model uses.** The permutation importance of the final model on validation shows the error increase when each input is shuffled:

![Permutation importance](figures/permutation_importance.png)

- Two attitude-command features (`ATTTF030A`, `ATTTF030B`) and the previous-hour current dominate.
- Next come power-subsystem commands (`APSF38A1`, `APSF32A1`), a flight-timeline flag (`D4PNPO`), and the orbit lags.
- No other `NPWD` current is an input, and every input is known by the end of the hour being estimated, so there is no leakage under our same-hour task.

## 6. Experimental Results and Comparative Analysis

Final evaluation (`src/final_eval.py`) works in two passes:
- **Validation numbers:** each model is fitted on train and scored on validation.
- **Test numbers:** each model is refitted on train + validation with the hyperparameters and feature set chosen above, then scored **once** on the test period (2014-08 → 2016-02, 12,953 hours).

| Model | Val MAE | Val RMSE | **Test MAE** | **Test RMSE** | Test MAE vs. LR baseline |
|---|---:|---:|---:|---:|---:|
| Training median | 0.03494 | 0.04394 | 0.03033 | 0.03991 | +13.8% |
| Previous hour | 0.03965 | 0.05232 | 0.03428 | 0.04753 | +28.6% |
| Same time last orbit (lag 7 h) | 0.03150 | 0.04266 | 0.02909 | 0.04023 | +9.1% |
| Linear Regression (pilot 10), *baseline* | 0.03126 | 0.03998 | 0.02665 | 0.03574 | — |
| Linear Regression (pilot 10 + orbit lags) | 0.02490 | 0.03217 | 0.02220 | 0.02967 | −16.7% |
| Lasso (all 484 + orbit lags) | 0.01969 | 0.02473 | 0.02416 | 0.03046 | −9.3% |
| Random Forest (tuned, 62 inputs) | 0.00983 | 0.01328 | 0.01086 | 0.01533 | −59.3% |
| **HistGradientBoosting (tuned, 62 inputs)** | **0.00893** | **0.01189** | **0.00986** | **0.01338** | **−63.0%** |

![Validation vs test MAE by model](figures/final_comparison.png)

![Actual vs predicted on test](figures/final_actual_vs_pred.png)

![Residuals and monthly test error](figures/final_residuals.png)

**Analysis:**
- **The improvement holds on unseen data.**
  - The tuned boosting model's test MAE (0.00986 A) is 63% below the Linear Regression baseline and 67.5% below the constant median.
  - Test RMSE falls by 63% as well (0.0357 → 0.0134 A), so large misses shrink as much as typical ones.
  - Boosting's test error is about 10% above its validation error. This is a modest gap given that the test period is 1.5–3 years later than the training data.
- **The ranking is the same on validation and test**, except for one model. The tree ensembles are best on both, and the baselines keep their order.
- **The exception is the full-feature Lasso.** It was the best linear model on validation, but on test it fell behind the 13-input Linear Regression (0.0242 vs. 0.0222). With 324 active coefficients, a linear model fits period-specific command patterns that do not carry over. The tree models on 62 selected inputs did not show this problem.
- **Qualitatively,** the boosting model tracks the orbit-periodic peaks and troughs almost hour for hour, while Linear Regression flattens them. Boosting's residuals are narrow and centered at zero. Linear Regression's are wide and bimodal (it underpredicts every peak).
- **Stability over time.** Boosting's monthly test MAE stays between 0.008 and 0.013 A across all 19 test months. The baseline swings between 0.013 and 0.034 A. In June 2015 the two are equal, which suggests a quiet month where even the linear model does well.
- **Remaining errors** are concentrated at the extremes. The model overpredicts the rare near-zero readings (< 0.03 A) and slightly underpredicts the highest peaks (> 0.22 A), as is typical for tree ensembles that average over leaves.

**What this means for the dataset and the task:**
- `NPWD2372` is largely explained by *what the spacecraft is commanded to do* (attitude and power commands) together with *where it is in its orbit* (orbit lags).
- Solar conditions matter much less.
- The useful information is sparse and nonlinear. That favors supervised feature selection plus tree ensembles over projection methods such as PCA.

## 7. Team Contributions

| Name | Contribution | Sections Authored / Tasks Completed |
|---|---|---|
| **Sachin Pandey (ihn10)** | Data pipeline, EDA, baselines, applying progress-report feedback, final evaluation | `src/data.py` (loader, lags, missing-value policy, chronological split), `src/eda.py`, `src/baselines.py`, `src/final_eval.py`; Sections 3–4, baseline part of 5, Section 6 |
| **Misan Parajuli (bgg66)** | High-dimensionality study and model improvement | `src/feature_selection.py` (Ridge/Lasso, filter/embedded selection, PCA), `src/tuning.py` (RF and boosting search, engineered features, permutation importance); improved-methods part of Section 5 |
| **Both** | Review, write-up, presentation, submission | Verified every result against the code; abstract and conclusions; slides; individual Canvas submissions |

## 8. Next Steps & Mitigation Plan

**Final week:**

| Task | Responsible | Checkpoint |
|---|---|---|
| Steps 0–8: pipeline, EDA, baselines, selection/PCA, tuning, single test pass | Both | ✅ Done |
| Presentation slides from the course template; rehearse (one owner per section) | Both | Before the presentation date |
| Export report to PDF; final check of code, report and figures | Sachin | With the slides |
| Each member uploads report (`.md` + `.pdf`), code (`.py`) and slides to Canvas | Both, separately | Final deadline |

**Future work (beyond this course):**
- Apply the same pipeline to the other 32 `NPWD` lines.
- Test one-hour-ahead forecasting, which would use only inputs available in advance.
- Add an explicit orbit-phase feature from the pericentre/apocentre events.

**Mitigation:**
- **If the presentation needs re-running results:** every script is deterministic (seed 42) and the full pipeline runs in about 12 minutes on a laptop, so either member can regenerate every table and figure alone.
- **If a teammate is unavailable:** each slide section has a backup presenter, and all material is in the shared repository.
- **Test set:** we will *not* re-tune on the test set. Any further experiment will be reported as validation-only.

## 9. References & Links

1. M. Petković, L. Lucas, et al., "Machine-learning ready data on the thermal power consumption of the Mars Express Spacecraft," *Scientific Data* 9, 229 (2022). https://www.nature.com/articles/s41597-022-01336-z
2. Dataset: `ThermalPowerConsumptionMarsExpress60`, OpenML #45716. https://www.openml.org/d/45716
3. F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *JMLR* 12, pp. 2825–2830 (2011). https://scikit-learn.org
4. Software: Python 3, pandas, NumPy, SciPy, scikit-learn, Matplotlib.
5. Course material: CS 4347 project instructions, "HD Improvements Summary" and "Improving Boosting and Bagging Techniques" slides (Dr. J. Tešić).

## 10. Submission Checklist

- [x] Expanded project proposal with feedback integrated (Sections 2–3; progress-report feedback in §3 and §5)
- [x] EDA with visual and statistical findings (Section 4)
- [x] Baseline and improved methods/results (Sections 5–6)
- [x] Team contributions table (Section 7)
- [x] Future/mitigation plans (Section 8)
- [ ] Slides, code (`.md`/`.py`), and PDF ready for upload
