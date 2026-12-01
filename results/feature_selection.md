## Step 4 — linear models (fit on train, scored on validation)

| model               | features              |   n inputs |   val MAE |   val RMSE |   fit time (s) |      alpha |   non-zero coefs |
|:--------------------|:----------------------|-----------:|----------:|-----------:|---------------:|-----------:|-----------------:|
| Linear Regression   | pilot 10              |         10 |   0.03126 |    0.03998 |        0.04759 |  nan       |               17 |
| Ridge (TS-CV alpha) | pilot 10              |         10 |   0.03127 |    0.03992 |        0.14932 |  316.22777 |               17 |
| Lasso (TS-CV alpha) | pilot 10              |         10 |   0.03125 |    0.03993 |        0.04150 |    0.00010 |               10 |
| Linear Regression   | pilot 10 + orbit lags |         13 |   0.02490 |    0.03217 |        0.03586 |  nan       |               20 |
| Ridge (TS-CV alpha) | pilot 10 + orbit lags |         13 |   0.02493 |    0.03216 |        0.16453 | 1000.00000 |               20 |
| Lasso (TS-CV alpha) | pilot 10 + orbit lags |         13 |   0.02489 |    0.03216 |        0.04864 |    0.00010 |               11 |
| Linear Regression   | all 484 + orbit lags  |        488 |   0.01992 |    0.02513 |        1.36219 |  nan       |              530 |
| Ridge (TS-CV alpha) | all 484 + orbit lags  |        488 |   0.02038 |    0.02555 |        4.34734 |   10.00000 |              530 |
| Lasso (TS-CV alpha) | all 484 + orbit lags  |        488 |   0.01969 |    0.02473 |       23.95501 |    0.00001 |              324 |

## Step 5 — feature selection / PCA on 526 context columns (+ 4 target lags always kept)

| model               | features                     |   n inputs |   val MAE |   val RMSE |   fit time (s) |
|:--------------------|:-----------------------------|-----------:|----------:|-----------:|---------------:|
| Random Forest       | RF importance top 50         |         54 |   0.01073 |    0.01441 |        2.59467 |
| Random Forest       | RF importance top 100        |        104 |   0.01074 |    0.01445 |        4.88455 |
| Random Forest       | Lasso non-zero (alpha=1e-05) |        320 |   0.01081 |    0.01462 |        7.69402 |
| Random Forest       | RF importance top 25         |         29 |   0.01084 |    0.01457 |        1.28728 |
| Random Forest       | all (variance filter only)   |        530 |   0.01094 |    0.01473 |       14.73314 |
| Random Forest       | filter: top 100 by |r|       |        104 |   0.01655 |    0.02235 |        4.31791 |
| Random Forest       | filter: top 25 by |r|        |         29 |   0.01780 |    0.02394 |        1.28430 |
| Random Forest       | filter: top 50 by |r|        |         54 |   0.01838 |    0.02463 |        2.68036 |
| Random Forest       | PCA 141 comps (95% var)      |        145 |   0.02241 |    0.02944 |       11.36440 |
| Random Forest       | PCA 106 comps (90% var)      |        110 |   0.02272 |    0.02990 |        8.45100 |
| Random Forest       | PCA 10 comps                 |         14 |   0.02273 |    0.03077 |        1.07039 |
| Random Forest       | PCA 203 comps (99% var)      |        207 |   0.02279 |    0.02971 |       16.54712 |
| Ridge (TS-CV alpha) | RF importance top 100        |        104 |   0.01853 |    0.02415 |        0.53429 |
| Ridge (TS-CV alpha) | RF importance top 50         |         54 |   0.01883 |    0.02471 |        0.33756 |
| Ridge (TS-CV alpha) | RF importance top 25         |         29 |   0.01936 |    0.02539 |        0.19647 |
| Ridge (TS-CV alpha) | all (variance filter only)   |        530 |   0.02038 |    0.02555 |        3.82466 |
| Ridge (TS-CV alpha) | PCA 203 comps (99% var)      |        207 |   0.02079 |    0.02658 |        2.74113 |
| Ridge (TS-CV alpha) | Lasso non-zero (alpha=1e-05) |        320 |   0.02080 |    0.02603 |        1.92512 |
| Ridge (TS-CV alpha) | PCA 141 comps (95% var)      |        145 |   0.02171 |    0.02765 |        0.66760 |
| Ridge (TS-CV alpha) | filter: top 100 by |r|       |        104 |   0.02332 |    0.02964 |        0.58422 |
| Ridge (TS-CV alpha) | filter: top 25 by |r|        |         29 |   0.02419 |    0.03052 |        0.19920 |
| Ridge (TS-CV alpha) | filter: top 50 by |r|        |         54 |   0.02438 |    0.03072 |        0.36546 |
| Ridge (TS-CV alpha) | PCA 10 comps                 |         14 |   0.02524 |    0.03252 |        0.12700 |
| Ridge (TS-CV alpha) | PCA 106 comps (90% var)      |        110 |   0.02885 |    0.03739 |        0.49366 |

PCA: 106 / 141 / 203 components explain 90% / 95% / 99% of the variance of 526 standardized context columns.
