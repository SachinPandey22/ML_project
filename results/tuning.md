## Step 6 — hyperparameter search (RandomizedSearchCV, TimeSeriesSplit(4) inside train)

Top-5 configurations per model by mean CV MAE over the four time-ordered folds:

| model                | params                                                                                                                 |   CV MAE (train folds) |   CV MAE std |
|:---------------------|:-----------------------------------------------------------------------------------------------------------------------|-----------------------:|-------------:|
| Random Forest        | {"n_estimators": 200, "min_samples_leaf": 1, "max_features": 0.5, "max_depth": 30}                                     |                0.01439 |      0.00337 |
| Random Forest        | {"n_estimators": 400, "min_samples_leaf": 1, "max_features": 0.3, "max_depth": 30}                                     |                0.01473 |      0.00343 |
| Random Forest        | {"n_estimators": 200, "min_samples_leaf": 2, "max_features": 0.3, "max_depth": null}                                   |                0.01479 |      0.00362 |
| Random Forest        | {"n_estimators": 200, "min_samples_leaf": 2, "max_features": 0.3, "max_depth": 20}                                     |                0.01484 |      0.00351 |
| Random Forest        | {"n_estimators": 400, "min_samples_leaf": 5, "max_features": 0.3, "max_depth": 30}                                     |                0.01486 |      0.00354 |
| HistGradientBoosting | {"l2_regularization": 1.6173, "learning_rate": 0.0237, "max_iter": 1000, "max_leaf_nodes": 15, "min_samples_leaf": 10} |                0.01310 |      0.00263 |
| HistGradientBoosting | {"l2_regularization": 2.0651, "learning_rate": 0.0455, "max_iter": 300, "max_leaf_nodes": 15, "min_samples_leaf": 10}  |                0.01323 |      0.00274 |
| HistGradientBoosting | {"l2_regularization": 1.7123, "learning_rate": 0.0403, "max_iter": 300, "max_leaf_nodes": 31, "min_samples_leaf": 50}  |                0.01353 |      0.00303 |
| HistGradientBoosting | {"l2_regularization": 0.0367, "learning_rate": 0.0304, "max_iter": 600, "max_leaf_nodes": 31, "min_samples_leaf": 20}  |                0.01358 |      0.00305 |
| HistGradientBoosting | {"l2_regularization": 0.0062, "learning_rate": 0.0203, "max_iter": 1000, "max_leaf_nodes": 63, "min_samples_leaf": 10} |                0.01366 |      0.00269 |

## Steps 6-7 — finalists on validation (fit on train)

| model                | params        | features               |   n inputs |   val MAE |   val RMSE |   fit time (s) |
|:---------------------|:--------------|:-----------------------|-----------:|----------:|-----------:|---------------:|
| Random Forest        | untuned       | RF top 50 + orbit lags |         54 |   0.01071 |    0.01437 |        3.94239 |
| Random Forest        | tuned (TS-CV) | RF top 50 + orbit lags |         54 |   0.01016 |    0.01369 |       15.16149 |
| Random Forest        | tuned (TS-CV) | RF top 50 + engineered |         62 |   0.00983 |    0.01328 |       18.93468 |
| Random Forest        | tuned (TS-CV) | all + orbit lags       |        530 |   0.01036 |    0.01397 |       86.45429 |
| HistGradientBoosting | untuned       | RF top 50 + orbit lags |         54 |   0.00966 |    0.01291 |        0.97796 |
| HistGradientBoosting | tuned (TS-CV) | RF top 50 + orbit lags |         54 |   0.00918 |    0.01227 |        6.92088 |
| HistGradientBoosting | tuned (TS-CV) | RF top 50 + engineered |         62 |   0.00893 |    0.01189 |        8.69669 |
| HistGradientBoosting | tuned (TS-CV) | all + orbit lags       |        530 |   0.00923 |    0.01226 |       31.06445 |

Chosen configuration (engineered features kept only if validation MAE improved):

```json
{
 "Random Forest": {
  "params": {
   "n_estimators": 200,
   "min_samples_leaf": 1,
   "max_features": 0.5,
   "max_depth": 30
  },
  "features": "RF top 50 + engineered"
 },
 "HistGradientBoosting": {
  "params": {
   "l2_regularization": 1.6172900811143154,
   "learning_rate": 0.023745462850671802,
   "max_iter": 1000,
   "max_leaf_nodes": 15,
   "min_samples_leaf": 10
  },
  "features": "RF top 50 + engineered"
 },
 "best": "HistGradientBoosting"
}
```

## Permutation importance — HistGradientBoosting on validation (top 15, MAE increase in A)

|                                 |   importance |
|:--------------------------------|-------------:|
| ATTTF030A [min]@dmop            |      0.01317 |
| lag1                            |      0.00755 |
| ATTTF030B [min]@dmop            |      0.00741 |
| APSF38A1 [min]@dmop             |      0.00235 |
| APSF32A1 [min]@dmop             |      0.00091 |
| D4PNPO []@ftl                   |      0.00065 |
| gATTT [min]@dmop_binary_grouped |      0.00057 |
| APSF60B0 [min]@dmop             |      0.00053 |
| lag7                            |      0.00051 |
| lag2                            |      0.00051 |
| up [J/m2]@influx                |      0.00047 |
| lag21                           |      0.00042 |
| gAPSF [min]@dmop_binary_grouped |      0.00041 |
| AACFM01A [min]@dmop             |      0.00038 |
| roll7_mean                      |      0.00036 |
