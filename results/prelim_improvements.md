| model             | features              |   n inputs |   val MAE |   val RMSE |   fit time (s) |
|:------------------|:----------------------|-----------:|----------:|-----------:|---------------:|
| Linear Regression | pilot 10              |         10 |   0.03134 |    0.04004 |            0.1 |
| Linear Regression | pilot 10 + orbit lags |         13 |   0.02495 |    0.03229 |            0.0 |
| Ridge (CV alpha)  | all 484 + lags        |        488 |   0.01908 |    0.02424 |            1.8 |
| Random Forest     | pilot 10 + orbit lags |         13 |   0.02392 |    0.03180 |            0.8 |
| Random Forest     | all 484 + lags        |        488 |   0.01099 |    0.01505 |           12.9 |
