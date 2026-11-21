# Project Progress Report Title: Mars Express Thermal Power-Line Current Prediction Using Machine Learning

**Every team member needs to submit the files on Canvas.**

## Team

- **Sachin Pandey (ihn10):** Data inspection, preprocessing, exploratory data analysis (EDA), and baseline experiments.
- **Misan Parajuli (bgg66):** Feature selection, improved models, and evaluation plan.

## Project Abstract

We changed our project after the instructor's feedback about using UCI data. We are now using real telemetry data from the Mars Express spacecraft, originally released through a research dataset on Figshare and also available on OpenML. Our goal is to estimate the electrical current in one thermal power line (`NPWD2372`) from the spacecraft's solar and operating conditions. Our exploration showed that the current repeats roughly every 7 hours, about one Mars Express orbit. Adding the current from one, two and three orbits earlier, plus the full set of spacecraft-command features, gave a preliminary Random Forest **65% lower validation error** than our Linear Regression baseline.

## Problem Statement

The Mars Express spacecraft uses a thermal system to help its equipment operate at safe temperatures. The electrical current in its thermal power lines varies with the spacecraft's conditions. We want to estimate the current in **`NPWD2372`**, measured in amperes, using same-hour context measurements and earlier readings of the same current. This is **regression** because the target is a continuous numerical measurement rather than a category.

Our current task is **same-hour current estimation**, not one-hour-ahead forecasting. That distinction matters: some of our input features describe conditions during the same hour as the target. We evaluate against simple baseline predictions, using a time-ordered split rather than randomly mixing older and newer records.

**What we learned since the proposal:** The previous-hour current is a weak predictor because the current follows the spacecraft's ~7-hour orbit, not hour-to-hour continuity. The spacecraft's operation commands (`@dmop` features) are the most informative context features. Solar influx, which we started with, is much weaker. We have therefore expanded the input set from 10 features to all 484 context features plus orbit-lag features.

## Dataset

**Source:** [ThermalPowerConsumptionMarsExpress60, OpenML #45716](https://www.openml.org/d/45716); original source is spacecraft telemetry from the European Space Agency, prepared and published by researchers through [Figshare / Scientific Data](https://www.nature.com/articles/s41597-022-01336-z). **This is not a UCI dataset.**

| Dataset detail | Finding from file inspection |
|---|---:|
| Records | 65,952 hourly rows (2008-08-22 to 2016-02-29) |
| Columns | 518 numeric columns |
| Context features | 484 |
| Timestamp | 1 (`ut_ms`) |
| Current-measurement targets | 33 (`NPWD...`) |
| Available numerical values | 33,832,008 (> 10 million requirement) |
| Missing values | 331,128 cells (about 0.97%) |

The timestamps are in order and exactly one hour apart. We split chronologically: **train** 2008-08 → 2013-02 (60%), **validation** 2013-02 → 2014-08 (20%), **test** 2014-08 → 2016-02 (20%).

### Feature groups, missing values and constant columns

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

Almost all missing values are in the solar-influx features: 88% are in the influx sums, which need earlier hours of data before they have a value. The command and timeline features are complete, but 35 columns are constant on the training period and carry no information. We fill missing inputs with **training-period medians** and drop constant columns before scaling.

### Target distribution and drift

| Split | Values | Missing | Mean (A) | Std (A) | Min (A) | Median (A) | Max (A) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 39,261 | 310 | 0.12478 | 0.03898 | 0.00181 | 0.12070 | 0.37461 |
| Validation | 13,136 | 54 | 0.13545 | 0.04147 | 0.00182 | 0.12841 | 0.37387 |
| Test | 13,096 | 95 | 0.13001 | 0.03891 | 0.00182 | 0.12694 | 0.25652 |

![NPWD2372 time series](figures/target_timeseries.png)

![NPWD2372 distribution](figures/target_hist.png)

- The current mostly stays between 0.05 and 0.25 A. The 7-day average drifts between about 0.09 and 0.19 A, with a clear high-level period in early 2012.
- The validation period has a higher mean (0.135 A) than training (0.125 A), so a constant prediction is penalized there. This is why we report validation and test results separately.

### Outliers

Using IQR fences on the training target, **130 points (0.33%)** fall outside [0.0131, 0.2308] A, and only **1 point** has |z| > 4. The two large spikes (~0.37 A in 2011 and 2013) are isolated single hours. We **keep all points**: they are plausible real readings, and there are too few to distort a squared-error fit much. We will check later whether clipping them changes validation results.

### Correlations and periodicity

![Autocorrelation](figures/autocorrelation.png)

The most important finding is the **autocorrelation pattern**. The correlation with the previous hour is only 0.37, but at lags of **7, 14, 21, 28… hours it is about 0.55**. This matches the spacecraft's roughly 7-hour orbit: the heater current repeats per orbit, not hour to hour.

![Top correlations](figures/top_correlations.png)

The strongest single-feature correlations with the target (training data only) are:

| Group | Strongest \|r\| | Example feature |
|---|---:|---|
| Previous-hour target | 0.452 | `prev_NPWD2372` |
| Grouped commands | 0.348 | `bAPSF` |
| Operation commands | 0.340 | `ATTTF301F` |
| Flight timeline | 0.292 | `D4PNPO` |
| Influx sums | 0.236 | `up-sum2-decay0.75` |
| Long-term solar | 0.230 | `solar_constant` |
| Solar influx | 0.177 | — |
| Orbital events | 0.158 | — |

No single feature explains much of the target (all |r| < 0.46), so we expect gains from combining many features and from nonlinear models.

### Insights that inform next steps

1. Add **orbit-lag features** (current 7, 14 and 21 hours earlier) instead of relying only on the previous hour.
2. Use the **operation-command features**: they carry more signal than the solar features we started with.
3. With 484 sparse, correlated inputs, the **high-dimensionality** problem is real. Feature selection and regularization are needed, and constant columns can be dropped right away.
4. Because the level drifts over time, keep **time-ordered** evaluation and watch for differences between periods.

## Methodology

All results below come from the shared code in `src/` (`data.py`, `eda.py`, `baselines.py`, `prelim_improvements.py`).

### Baseline method implementation

We compared four simple approaches:

1. **Training median:** Always predict the median `NPWD2372` current from the training period.
2. **Previous hour:** Predict the reading from one hour earlier.
3. **Same time last orbit (lag 7 h):** Predict the reading from seven hours earlier, added after the EDA.
4. **Linear Regression:** 10 inputs: seven solar-influx columns, Sun–Mars distance, solar constant, and the previous hour's current. Median imputation and standardization are fitted on training data.

Validation scores use models fitted on the training period. Test scores use models refitted on train + validation, and the test period was used only for this table.

| Model | Val MAE (A) | Val RMSE (A) | Test MAE (A) | Test RMSE (A) | Test MAE vs. median |
|---|---:|---:|---:|---:|---:|
| Training median | 0.03498 | 0.04402 | 0.03031 | 0.03990 | — |
| Previous hour | 0.03961 | 0.05231 | 0.03422 | 0.04751 | +12.9% |
| Same time last orbit (lag 7 h) | 0.03155 | 0.04279 | 0.02903 | 0.04018 | −4.2% |
| Linear Regression (10 inputs) | **0.03134** | **0.04004** | **0.02671** | **0.03576** | **−11.9%** |

![Baseline predictions](figures/baseline_actual_vs_pred.png)

**What the baselines tell us:**
- Copying the previous hour is *worse than a constant*. In the two-week plot, the previous-hour line (orange) is the actual line shifted one hour to the right, so it misses every peak by an hour.
- Copying the value from 7 hours earlier beats the median, which confirms the orbit periodicity.
- Linear Regression is the best baseline, but the scatter plot shows it squeezes predictions toward the mean: it rarely predicts below 0.08 A or above 0.18 A. The 10 inputs simply don't contain enough information, and the relationship is probably nonlinear.

### Improvements and other methods implementation

**Preliminary experiment (validation set only; test is untouched):** We added the orbit lags and the full feature set, and tried a regularized linear model and a Random Forest. Pipeline: training-median imputation → drop constant columns → standardize (linear models only).

| Model | Features | Inputs | Val MAE (A) | Val RMSE (A) | Fit time (s) |
|---|---|---:|---:|---:|---:|
| Linear Regression | pilot 10 | 10 | 0.03134 | 0.04004 | 0.1 |
| Linear Regression | pilot 10 + orbit lags | 13 | 0.02495 | 0.03229 | 0.0 |
| Ridge (alpha by CV) | all 484 + lags | 488 | 0.01908 | 0.02424 | 1.8 |
| Random Forest | pilot 10 + orbit lags | 13 | 0.02392 | 0.03180 | 0.8 |
| Random Forest | all 484 + lags | 488 | **0.01099** | **0.01505** | 12.9 |

Random Forest settings: 100 trees, `min_samples_leaf=5`, `max_features=0.3`, `random_state=42`. These have not been tuned yet.

**Why these are better fits:**
- **Orbit lags** alone cut validation MAE by 20% (0.0313 → 0.0250) with three extra inputs.
- **All 484 features + Ridge** cut it a further 24%. Regularization keeps 488 correlated inputs stable.
- **Random Forest on all features** gives **0.0110 A**, which is **65% below the Linear Regression baseline**. Forests capture nonlinear effects and interactions, and they ignore uninformative sparse columns naturally.
- **Leakage check:** the feature set contains no other `NPWD` current. In the forest, importance splits between the operation-command features (45% combined) and the target's own past at 7/14/21/1-hour lags (42%). The top individual features are `lag7`, `lag14`, `prev_NPWD2372`, `lag21`, `APSF32A1`, `APSF38A1` and `APSF50A2`. All of these are known by the end of the hour being estimated, which matches our same-hour task definition.

**Plan for the remaining weeks:**
1. **Feature selection / high-dimensionality:** compare (a) a variance + correlation filter, (b) Lasso-selected features, (c) Random Forest / permutation-importance top-k, and (d) PCA on the standardized features, measuring both error and fit time.
2. **Hyperparameter tuning** on validation: Random Forest (`n_estimators`, `max_depth`, `min_samples_leaf`, `max_features`) and a boosting model, `HistGradientBoostingRegressor` (`learning_rate`, `max_iter`, `max_leaf_nodes`, `l2_regularization`), to compare bagging with boosting.
3. **Feature engineering:** orbit-phase features and rolling means, kept only if validation improves.
4. **Final evaluation:** refit the chosen models on train + validation and score the test set once, with actual-vs-predicted and residual plots.

## Teaming Strategy

Code and results are kept in a shared Git repository. Every number in this report comes from the scripts in `src/`.

| Name | Contribution | Section(s) Authored / Tasks Completed |
|---|---|---|
| **Sachin Pandey (ihn10)** | Data pipeline, EDA, baselines | Data loader and chronological split (`src/data.py`); EDA figures and tables (`src/eda.py`); baselines with MAE/RMSE and plots (`src/baselines.py`); Dataset section |
| **Misan Parajuli (bgg66)** | Model improvements and evaluation | Preliminary improvement experiment design (`src/prelim_improvements.py`); upcoming feature selection/PCA, Random Forest and boosting tuning |
| **Both** | Review and submission | Verify results, write conclusions, check project requirements, submit on Canvas |

## Mitigation Plan

| Milestone | Responsible | Checkpoint |
|---|---|---|
| EDA, baselines and preliminary improvements | Sachin / Misan | ✅ Done (this report) |
| Feature selection, PCA and dimensionality comparison | Misan | Next working session |
| Random Forest and boosting tuning on validation | Misan (Sachin assists) | Following session |
| Final test evaluation, plots and conclusions | Both | One week before final deadline |
| Final report, slides, individual Canvas submissions | Both | Final deadline |

**What if we fail?**
- If tuned nonlinear models don't beat Ridge on validation, we will report that and keep the simpler model.
- If the full feature set is too slow for tuning, we will tune on a selected subset and document the size of the original data.
- If the test score turns out much worse than validation (the level drift we observed), we will report it and analyze the gap by period, rather than re-tune on the test set.
- If one member is unavailable, the shared code and notes let the other run all experiments end to end.
