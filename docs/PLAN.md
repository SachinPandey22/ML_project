# Plan — Mars Express `NPWD2372` Current Prediction

Ordered steps. Each one ends in something checkable. Owner in brackets
(S = Sachin, M = Misan).

## Constraints

- Chronological 60 / 20 / 20 split; all preprocessing fitted on train only.
- Test set used once, at step 8.
- Course rules: dataset > 10M floats (full file has 33.8M present values),
  no images/video, no Kaggle, no HF `pipeline()`, no generative/NLP models.
- Every number in the report must come from the shared code.

## Non-goals

- One-hour-ahead forecasting; other NPWD targets (stretch only); other time
  resolutions; deep learning.

## Steps

### 0. Environment [S]
- Create a venv and install `numpy pandas scikit-learn matplotlib scipy jupyter`
  (scikit-learn and pandas are **not** installed yet).
- Done when: `python -c "import sklearn, pandas"` works.

### 1. Shared data loader [S]
- `src/data.py`: load `dataset.csv` (or parse the ARFF), convert `ut_ms` to a
  datetime, return feature groups by suffix (`@influx`, `@influx_sum`, `@ftl`,
  `@dmop`, `@dmop_binary_grouped`, `@evt`, `@lt`), targets (`NPWD*`), and
  split indices.
- Add `prev_NPWD2372` (shift by 1) before dropping missing-target rows.
- Done when: shape is 65,952 × 518; 331,128 missing cells; 459 missing targets.

### 2. EDA — fills the progress-report Dataset gaps [S]
- Histogram and full time-series plot of `NPWD2372` (mark split boundaries).
- Missing values per feature group.
- Constant / near-constant columns (expect many sparse `@dmop` columns).
- Correlation of features with the target on **train only**; top-20 table.
- Outliers: IQR / z-score on the target and key features; decide keep vs. clip
  (zeros and real spikes are kept by default).
- Check drift between train, validation and test periods (target mean/std per split).
- Done when: figures saved to `figures/`, with 3–5 written insights.

### 3. Reproduce baselines [S]
- Training median, previous-hour, Linear Regression on the 10 pilot inputs
  (7 `@influx` + `distance_sun_mars` + `solar_constant` + previous hour).
- Report validation **and** test MAE and RMSE; actual-vs-predicted plot.
- Expected (verified with a NumPy reproduction):

  | Model | Val MAE | Val RMSE | Test MAE | Test RMSE |
  |---|---:|---:|---:|---:|
  | Training median | 0.03498 | 0.04402 | 0.03031 | 0.03990 |
  | Previous hour | 0.03961 | 0.05231 | 0.03422 | 0.04751 |
  | Linear Regression | 0.03134 | 0.04004 | 0.02671 | 0.03576 |

  (Test numbers are refit on the first 80%.)

### 4. Full feature set + regularized linear models [M]
- Use all 484 context features plus the previous hour; train-median imputation;
  drop constant columns; standardize.
- Fit Ridge and Lasso; tune alpha on validation.
- Done when: validation table compares the 10-feature and full-feature sets.

### 5. High-dimensionality mitigation [M]
- Filter: variance threshold + correlation ranking (train).
- Embedded: Lasso coefficients and Random Forest / permutation importance.
- Projection: PCA on standardized features (choose k by explained variance and
  validation error).
- Compare error **and** fit time for each feature set.
- Done when: one table of feature-set × model → val MAE/RMSE/time.

### 6. Nonlinear models [M]
- `RandomForestRegressor` and `HistGradientBoostingRegressor` (bagging vs.
  boosting, per the course slides).
- Tune a small grid on validation: RF `n_estimators`, `max_depth`,
  `min_samples_leaf`, `max_features`; HGB `learning_rate`, `max_iter`,
  `max_leaf_nodes`, `l2_regularization`.
- If RF is too slow on 484 features, use the step-5 subset.

### 7. Optional engineered features [S/M]
- Extra target lags (2–24 h), hour-of-day / orbit-phase features, rolling means.
- Keep only if validation improves.

### 8. Final evaluation [both]
- Refit the chosen configurations on train+validation; score the test set once.
- Final table (all baselines + best models), actual-vs-predicted and residual
  plots, top features.

### 9. Write-up and submission [both]
- Final notebook (`.ipynb`) or `.md` + `.py`, exported to `.pdf`.
- Slides from the course presentation template.
- Each member submits on Canvas.

## Fallbacks

- If nonlinear models don't beat Linear Regression on validation, report that
  result and keep Linear Regression.
- If the full set is too slow, use the selected subset and document the size
  of the original data.
- If `NPWD2372` turns out unpredictable or degenerate, switch to another NPWD line
  and keep the same pipeline.
