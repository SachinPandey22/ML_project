# Mars Express Thermal Power-Line Current Estimation Using Machine Learning

**CS 4347, Fall 2026 · Final Project Report** · Instructor: Dr. Jelena Tešić

## 1. Title & Team Information

- **Sachin Pandey (ihn10):** data pipeline, EDA, baselines, final evaluation
- **Misan Parajuli (bgg66):** feature selection and PCA study, model tuning

All numbers in this report come from the scripts in `src/`. The README lists the order to run them.

## 2. Abstract

We estimate the electrical current in one thermal power line (`NPWD2372`) of ESA's Mars Express spacecraft from hourly telemetry. After the proposal feedback we moved away from UCI data to this real, messy dataset: 7.5 years of hourly records, 484 context features and 33.8 million values.

Two things we found early shaped the project. The current repeats with the spacecraft's ~7-hour orbit, and the operation-command features carry much more signal than the solar features we planned to use.

Our best model is a tuned gradient-boosting regressor that uses 50 selected features plus recent and orbit lags of the current. On the held-out test period it reaches an MAE of **0.00986 A**, which is **63% lower than our Linear Regression baseline**. Supervised feature selection helped; PCA made things worse.

We picked this problem because power is the main constraint on a spacecraft, and the heaters are a large, changing part of that budget. A model that explains a heater line's current from the spacecraft's activity helps operators spot unusual behavior and see which operations cost power.

## 3. Problem Statement

For each hour, we estimate the current in `NPWD2372` (in amperes) from that hour's context features and the line's earlier readings. This is regression, and it is same-hour estimation rather than forecasting.

Our understanding of the problem changed in a few ways since the proposal:

- We expected the previous hour to be the key input. It isn't (r = 0.37). The current follows the orbit, with r ≈ 0.55 at lags of 7, 14 and 21 hours.
- We planned to start from solar features. Those turned out to be the weakest group, and the operation commands the strongest.
- We expected PCA might help. It didn't, because it drops the sparse command features that matter most.

We also applied all three points from the progress-report feedback:

1. Every comparison during development uses the validation set. The test set is scored once, for all models together (including baselines), in `final_eval.py`.
2. Rows with a missing target or a missing lag are dropped. We never fill lags with the median.
3. All hyperparameters are tuned with `TimeSeriesSplit` inside the training period. Validation only confirms a few finalists.

## 4. Dataset Exploration

The data is `ThermalPowerConsumptionMarsExpress60` ([OpenML #45716](https://www.openml.org/d/45716)), released by Petković et al. in *Scientific Data* (2022). It has 65,952 hourly rows from 2008-08 to 2016-02 and 518 numeric columns: 484 context features, a timestamp, and 33 currents. We split it by time, never shuffling: 60% train (to 2013-02), 20% validation (to 2014-08) and 20% test (to 2016-02).

The data has a few rough edges:

- **Missing values:** 0.97% of cells are missing, mostly in the solar-influx sums.
- **Constant columns:** 35 command columns never change during training.
- **Target gaps:** the target is missing for 459 hours, in 91 short gaps (median length 4 hours).
- **Drift:** the current's level drifts over time. The validation period averages 0.135 A, compared with 0.125 A in training.

![NPWD2372 time series](figures/target_timeseries.png)

The current mostly stays between 0.05 and 0.25 A. Only 0.33% of training points fall outside the IQR fences, and the two big spikes (~0.37 A) are single hours. We kept every point.

![Autocorrelation](figures/autocorrelation.png)

The autocorrelation was the key finding. The current barely relates to the previous hour but repeats strongly every 7 hours, which is one orbit.

![Top correlations](figures/top_correlations.png)

Among context features, the operation commands (`@dmop`) and grouped commands correlate most with the target (up to |r| = 0.35), while solar influx reaches only 0.18. No feature is strong alone.

This analysis led to four modeling choices:

- add orbit lags
- use the command features
- combine many features with a nonlinear model
- keep evaluation time-ordered

## 5. Methodology

### Data handling

We compute lags of the target on the full series first: 1, 7, 14 and 21 hours, plus a few extra lags added in step 7. Then we drop any row whose target or lag is missing. This removes about 2% of rows, and every model is scored on the same remaining rows (12,981 for validation, 12,953 for test).

Missing context inputs are filled with the training median, and each gets an indicator column so the model knows the value was filled in. We also drop constant columns and standardize features for the linear models. All of these steps are fitted on the training data only.

We report MAE as the main metric because it gives the typical error in amperes and isn't thrown off by rare spikes. We also report RMSE, which punishes large misses. The random seed is 42.

### Baselines

| Baseline (validation) | MAE (A) | RMSE (A) |
|---|---:|---:|
| Training median | 0.03494 | 0.04394 |
| Previous hour | 0.03965 | 0.05232 |
| Same hour, previous orbit (t−7) | 0.03150 | 0.04266 |
| Linear Regression, 10 solar/distance inputs + previous hour | **0.03126** | **0.03998** |

![Baseline predictions](figures/baseline_actual_vs_pred.png)

Copying the previous hour is worse than predicting a constant, because it lags every peak by an hour. Linear Regression is the best baseline, but it flattens the peaks; its inputs simply don't contain enough information.

### Improvements

**More features and regularization.** Adding the three orbit lags to Linear Regression cut validation MAE by 20%, to 0.0249. Using all 484 features with Lasso (alpha chosen by time-ordered CV) brought it down to 0.0197.

**Handling high dimensionality.** We compared ways to shrink the 530 columns. The four target lags were always kept.

| Method | Inputs | Ridge val MAE | Random Forest val MAE | RF fit time (s) |
|---|---:|---:|---:|---:|
| All columns | 530 | 0.0204 | 0.0109 | 14.7 |
| Correlation filter, top 100 | 104 | 0.0233 | 0.0166 | 4.3 |
| Lasso-selected | 320 | 0.0208 | 0.0108 | 7.7 |
| **Random Forest importance, top 50** | **54** | **0.0188** | **0.0107** | **2.6** |
| PCA, 141 components (95% variance) | 145 | 0.0217 | 0.0224 | 11.4 |

![Feature-set comparison](figures/feature_set_comparison.png)

Keeping the 50 most important features from a Random Forest fitted on train gave the best results, and it fit almost 6× faster than using all columns. PCA doubled the forest's error. The useful command columns are mostly zeros and contribute little variance, so PCA discards them. The correlation filter also missed features whose effect is nonlinear.

**Tuning.** On the 54 selected inputs, we ran `RandomizedSearchCV` with `TimeSeriesSplit(4)` inside the training period: 12 Random Forest settings and 20 HistGradientBoosting settings.
- The best forest uses 200 trees, `max_depth` 30 and `max_features` 0.5.
- The best boosting model uses a learning rate of 0.024, 1,000 iterations and 15 leaves.
- Tuning improved both models by about 5%.

**Engineered features.** We added lags of 2–6 h and 28 h, plus the mean and standard deviation of the last 7 hours. Before testing them, we set the rule that they stay only if validation improves. They improved it by another 3%, so we kept them.

| Model (validation) | Inputs | Val MAE | Val RMSE |
|---|---:|---:|---:|
| Random Forest, tuned, 50 features + engineered lags | 62 | 0.00983 | 0.01328 |
| Random Forest, tuned, all columns | 530 | 0.01036 | 0.01397 |
| **Gradient boosting, tuned, 50 features + engineered lags** | **62** | **0.00893** | **0.01189** |
| Gradient boosting, tuned, all columns | 530 | 0.00923 | 0.01226 |

Boosting beat bagging and trained about 3× faster. Using all 530 columns was both slower and less accurate than using the 62 selected ones.

![Permutation importance](figures/permutation_importance.png)

The final model relies mostly on two attitude commands (`ATTTF030A/B`), the previous hour's current, a few power commands and the orbit lags. No other `NPWD` current is used as an input, and every input is known by the end of the hour being estimated, so the model has no leakage.

## 6. Experimental Results and Comparative Analysis

For the final run, each model was refit on train + validation with its chosen settings and scored once on the test period (2014-08 to 2016-02).

| Model | Val MAE | Test MAE | Test RMSE | Test MAE vs. LR baseline |
|---|---:|---:|---:|---:|
| Training median | 0.03494 | 0.03033 | 0.03991 | +13.8% |
| Previous hour | 0.03965 | 0.03428 | 0.04753 | +28.6% |
| Same hour, previous orbit | 0.03150 | 0.02909 | 0.04023 | +9.1% |
| Linear Regression (baseline) | 0.03126 | 0.02665 | 0.03574 | — |
| Linear Regression + orbit lags | 0.02490 | 0.02220 | 0.02967 | −16.7% |
| Lasso, all features | 0.01969 | 0.02416 | 0.03046 | −9.3% |
| Random Forest (tuned) | 0.00983 | 0.01086 | 0.01533 | −59.3% |
| **Gradient boosting (tuned)** | **0.00893** | **0.00986** | **0.01338** | **−63.0%** |

![Validation vs test MAE](figures/final_comparison.png)

![Actual vs predicted on test](figures/final_actual_vs_pred.png)

![Residuals and monthly error](figures/final_residuals.png)

- **The improvement holds on test.** Gradient boosting cuts both MAE and RMSE by 63% against the baseline. Its test error is only about 10% higher than on validation, even though the test period is up to three years after the training data.
- **It tracks the orbit cycle.** The boosting model follows each orbit's peaks hour by hour, while Linear Regression smooths them out. Its residuals are narrow and centered on zero.
- **It stays stable over time.** Its monthly test error stays between 0.008 and 0.013 A across all 19 months. The baseline's ranges from 0.013 to 0.034 A.
- **One result surprised us.** Lasso on all features was the best linear model on validation but did worse on test than the simple 13-input regression. With hundreds of coefficients, it learned patterns that didn't carry over to a later period.
- **Remaining errors are at the extremes.** The model overestimates the rare near-zero readings and slightly underestimates the highest peaks.

Overall, this heater line is driven mainly by what the spacecraft is commanded to do and where it is in its orbit, not by sunlight. Because that signal is sparse and nonlinear, supervised feature selection with tree ensembles works better than projection methods like PCA.

## 7. Team Contributions

| Name | Contribution | Sections / Tasks |
|---|---|---|
| **Sachin Pandey (ihn10)** | Data pipeline, EDA, baselines, applying feedback, final evaluation | `data.py`, `eda.py`, `baselines.py`, `final_eval.py`; Sections 3, 4, 6 |
| **Misan Parajuli (bgg66)** | Feature selection, PCA, tuning, engineered features | `feature_selection.py`, `tuning.py`; Section 5 (improvements) |
| **Both** | Review, writing, slides, submission | Checked results against the code; abstract, conclusions, presentation |

## 8. Next Steps & Mitigation Plan

For the final week, we'll finish and rehearse the slides, with each of us presenting our own part. Each of us will also upload the report (`.md` and `.pdf`), the code and the slides to Canvas separately.

Beyond the course, the same pipeline could be applied to the other 32 power lines, extended to one-hour-ahead forecasting, or given an explicit orbit-phase feature.

**Backup plans:**
- Every script is deterministic and the whole pipeline runs in about 12 minutes, so either of us can regenerate every result alone.
- We will not tune anything on the test set. Any further experiment will be reported on validation only.

## 9. References & Links

1. M. Petković, L. Lucas, et al., "Machine-learning ready data on the thermal power consumption of the Mars Express Spacecraft," *Scientific Data* 9, 229 (2022). https://www.nature.com/articles/s41597-022-01336-z
2. Dataset: `ThermalPowerConsumptionMarsExpress60`, OpenML #45716. https://www.openml.org/d/45716
3. F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *JMLR* 12, 2825–2830 (2011).
4. Python, pandas, NumPy, SciPy, scikit-learn, Matplotlib; CS 4347 course slides (Dr. J. Tešić).
5. Project code, results and report: https://github.com/SachinPandey22/ML_project

## 10. Submission Checklist

- [x] Expanded proposal with feedback integrated (Sections 2–3)
- [x] EDA with visual and statistical findings (Section 4)
- [x] Baseline and improved methods/results (Sections 5–6)
- [x] Team contributions table (Section 7)
- [x] Future/mitigation plans (Section 8)
- [x] Slides, code (`.md`/`.py`), and PDF ready for upload
