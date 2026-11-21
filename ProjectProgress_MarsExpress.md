# Project Progress Report Title: Mars Express Thermal Power-Line Current Prediction Using Machine Learning


## Team

- **Sachin Pandey (ihn10):** Data inspection, preprocessing plan, and baseline experiments.
- **Misan Parajuli (bgg66):** Feature selection, improved models, and evaluation plan.

## Project Abstract

We changed our project after the instructor's feedback about using UCI data. We are now using real telemetry data from the Mars Express spacecraft, originally released through a research dataset on Figshare and also available on OpenML. Our goal is to estimate the electrical current in one thermal power line (`NPWD2372`) from the spacecraft's solar and operating conditions. We started with simple predictions and Linear Regression, and next we want to see whether feature selection and a better model can reduce prediction errors.

## Problem Statement

The Mars Express spacecraft uses a thermal system to help its equipment operate at safe temperatures. The electrical current in its thermal power lines varies with the spacecraft's conditions. We want to estimate the current in **`NPWD2372`**, measured in amperes, using same-hour context measurements and the current from the previous hour. This is **regression** because the target is a continuous numerical measurement rather than a category.

Our current task is **same-hour current estimation**, not one-hour-ahead forecasting. That distinction matters: some of our input features describe conditions during the same hour as the target. We will evaluate whether our model improves on simple baseline predictions, using a time-ordered split rather than randomly mixing older and newer records.

## Dataset

**Source:** [ThermalPowerConsumptionMarsExpress60, OpenML #45716](https://www.openml.org/d/45716); original source is spacecraft telemetry from the European Space Agency, prepared and published by researchers through [Figshare / Scientific Data](https://www.nature.com/articles/s41597-022-01336-z). **This is not a UCI dataset.**

| Dataset detail | Finding from file inspection |
|---|---:|
| Records | 65,952 hourly rows |
| Columns | 518 numeric columns |
| Context features | 484 |
| Timestamp | 1 (`ut_ms`) |
| Current-measurement targets | 33 (`NPWD...`) |
| Available numerical values | 33,832,008 |
| Missing values | 331,128 cells (about 0.97%) |

The 484 context features include **77 solar-influx**, **23 flight-timeline**, **380 mission-operation**, **2 orbital-event**, and **2 long-term solar** attributes. We selected `NPWD2372` as our first target. The file inspection found that this target ranges from approximately **0.00181 A to 0.37461 A**. It has **459 missing entries**. The timestamps are in order and one hour apart.

For initial exploration, we looked at the column groups, missing values, and sample target readings. For example, the first five readings of `NPWD2372` are about **0.13467, 0.21935, 0.15330, 0.08164, and 0.10886 A**, showing that the current changes between hours.

We have **not yet completed** a full distribution plot, correlation analysis, or systematic outlier test. We will generate a histogram and time-series plot of `NPWD2372`, inspect feature correlations using the training period, and check outliers before choosing a treatment. We will keep valid zero measurements. Missing input values will be filled using medians calculated only from training data; rows with missing targets will not be used for supervised evaluation.

**What we learned:** There are many more columns than we need for a first model, and some are engineered or closely related. We will start with understandable features and test whether adding or selecting features improves performance. The full source dataset has over 10 million numerical values, although our smaller model input matrix does not; we still need the instructor to clarify whether the minimum applies to the full dataset or training features.

## Methodology

### Baseline method implementation

An initial Python/NumPy pilot was run on the actual file during dataset inspection. It used nine context variables (seven solar-influx columns, Sun–Mars distance, and solar constant) plus the previous hour's `NPWD2372` reading. Previous-hour values were aligned before dropping missing target rows.

We compared three approaches:

1. **Training median:** Always predict the median `NPWD2372` current from the training period.
2. **Previous-hour baseline:** Predict the current will equal the reading from one hour earlier.
3. **Linear Regression:** Use the ten inputs to estimate current.

We used the first **60%** of timestamps for training, the next **20%** for validation, and the final **20%** for testing. Preprocessing statistics were fitted on training data only. In the pilot, the final model was refitted on the first 80% before testing on the last 20%.

| Model | Validation MAE (A) | Test MAE (A) |
|---|---:|---:|
| Training median | 0.03497 | 0.03030 |
| Previous-hour current | 0.03960 | 0.03422 |
| Linear Regression | **0.03132** | **0.02669** |

**Initial finding:** Linear Regression had about **12% lower test MAE** than the median baseline and about **22% lower MAE** than the previous-hour baseline. This suggests that combining past current with spacecraft context helps more than either simple rule. These are preliminary pilot results from inspection, not final model comparisons. We still need to reproduce them in our shared project code and report RMSE and plots.

### Improvements and other methods implementation

The ten-input Linear Regression pilot is our starting point. Our planned improvements are:

- **Feature engineering and selection:** Compare the initial ten features with a wider selection from the 484 context columns, and remove redundant or unhelpful inputs based on training data.
- **High-dimensionality:** Test PCA on standardized context features if the larger feature set benefits from it. We will compare errors and training time rather than assume PCA improves accuracy.
- **Another model:** Try a Random Forest Regressor because it can capture nonlinear relationships that Linear Regression may miss.
- **Hyperparameter tuning:** Use the validation period to compare a small set of Random Forest settings, such as `max_depth`, `min_samples_leaf`, and `n_estimators`. Keep the test period untouched until final evaluation.

**Current status:** No verified Random Forest, PCA, correlation, or hyperparameter-tuning results are available yet. These are planned experiments, not completed ones.

**Next steps:** Reproduce the pilot results, create the missing-value and target-distribution figures, compare a broader feature set and Random Forest on validation data, then prepare final test-set results and conclusions.

## Teaming Strategy

We will keep code and results in a shared GitHub repository and review progress together. Our responsibilities are divided as follows; the pilot above was conducted during preliminary dataset inspection, and the individual implementation tasks are still in progress.

| Name | Contribution | Section(s) Authored / Tasks Completed or Planned |
|---|---|---|
| **Sachin Pandey (ihn10)** | Dataset understanding, cleaning, baseline | Dataset section, preprocessing scripts, EDA plots, reproducible baseline results |
| **Misan Parajuli (bgg66)** | Model improvements and evaluation | Feature selection/PCA experiments, Random Forest tuning, metric comparisons |
| **Both** | Review and submission | Verify results, write conclusions, check project requirements, submit on Canvas |

## Mitigation Plan

| Milestone | Responsible | Checkpoint |
|---|---|---|
| Reproduce pilot and complete EDA plots | Sachin | First working session |
| Test additional features, feature selection, and Random Forest | Misan | Following working session |
| Compare models fairly and prepare report | Both | Before final submission |
| Review files and submit individually | Both | Final submission deadline on Canvas |

If the larger feature set is too slow, we will train on fewer carefully selected columns while documenting the size of the original dataset. If Random Forest does not improve the results, we will report that finding and keep Linear Regression as our strongest model. If missing values or outliers affect performance, we will compare reasonable cleaning choices using only the training/validation periods. If one member is unavailable, our shared code and notes will let the other continue the essential experiments. We will also ask the instructor to clarify whether the 10-million-value requirement is based on the original dataset or the final feature matrix.
