## Overview

- Rows: 65,952; columns in file: 518; cells: 34,163,136
- Missing cells: 331,128 (0.97%); present: 33,832,008
- Time span: 2008-08-22 00:01:00 to 2016-02-29 23:01:00; step: [1.0] h
- Split boundaries: train ends 2013-02-25 18:01:00, validation ends 2014-08-29 08:01:00

## Feature groups: missing and constant columns

| group               |   columns |   missing cells |   cols with any missing |   constant on train |   mostly zero (>99% on train) |
|:--------------------|----------:|----------------:|------------------------:|--------------------:|------------------------------:|
| influx              |         7 |           25403 |                       7 |                   0 |                             0 |
| influx_sum          |        70 |          290570 |                      70 |                   0 |                             0 |
| ftl                 |        23 |               0 |                       0 |                   2 |                             9 |
| dmop                |       331 |               0 |                       0 |                  31 |                             0 |
| dmop_binary_grouped |        49 |               0 |                       0 |                   2 |                            11 |
| evt                 |         2 |               8 |                       2 |                   0 |                             0 |
| lt                  |         2 |               0 |                       0 |                   0 |                             0 |

## `NPWD2372` statistics by split (A)

|            |           n |   missing |    mean |     std |     min |   median |     max |
|:-----------|------------:|----------:|--------:|--------:|--------:|---------:|--------:|
| train      | 39261.00000 | 310.00000 | 0.12478 | 0.03898 | 0.00181 |  0.12070 | 0.37461 |
| validation | 13136.00000 |  54.00000 | 0.13545 | 0.04147 | 0.00182 |  0.12841 | 0.37387 |
| test       | 13096.00000 |  95.00000 | 0.13001 | 0.03891 | 0.00182 |  0.12694 | 0.25652 |

## Rows used for fitting and scoring

- Missing-target gaps: 91 runs, median length 4 h, longest 24 h
- Rows dropped because the target or a target lag is missing: train 862 of 39571, validation 209 of 13190, test 238 of 13191
- Rows used: train 38,709, validation 12,981, test 12,953

## Outliers (train target)

- IQR fences: [0.01309, 0.23078] A → 130 points outside (0.33%)
- |z| > 4: 1 points

## Target autocorrelation

| lag (h) | 1 | 2 | 3 | 6 | 12 | 24 |
|---|---:|---:|---:|---:|---:|---:|
| r | 0.366 | 0.039 | 0.047 | 0.289 | 0.055 | 0.041 |

## Top-20 features by |Pearson r| with target (train)

| feature                             | group               |      r |
|:------------------------------------|:--------------------|-------:|
| lag1                                | lag                 |  0.452 |
| bAPSF [min]@dmop_binary_grouped     | dmop_binary_grouped |  0.348 |
| ATTTF301F [min]@dmop                | dmop                |  0.340 |
| APSF14A2 [min]@dmop                 | dmop                |  0.339 |
| APSF03A3 [min]@dmop                 | dmop                |  0.334 |
| bMPER [min]@dmop_binary_grouped     | dmop_binary_grouped |  0.307 |
| D4PNPO []@ftl                       | ftl                 |  0.292 |
| bAMMM [min]@dmop_binary_grouped     | dmop_binary_grouped |  0.267 |
| AAAAF20C1 [min]@dmop                | dmop                |  0.266 |
| AAAAF23G1 [min]@dmop                | dmop                |  0.262 |
| AAAAF57A1 [min]@dmop                | dmop                |  0.259 |
| AAAAF60A1 [min]@dmop                | dmop                |  0.259 |
| ATTT309B [min]@dmop                 | dmop                | -0.257 |
| AAAAF59A1 [min]@dmop                | dmop                |  0.247 |
| AAAAF20E1 [min]@dmop                | dmop                |  0.246 |
| AAAAF93A1 [min]@dmop                | dmop                |  0.246 |
| AAAAF19D1 [min]@dmop                | dmop                |  0.244 |
| up-sum2-decay0.75 [J/m2]@influx_sum | influx_sum          | -0.236 |
| up-sum2-decay0.5 [J/m2]@influx_sum  | influx_sum          | -0.236 |
| EARTH []@ftl                        | ftl                 | -0.235 |

Strongest |r| per group: lag 0.452, dmop_binary_grouped 0.348, dmop 0.340, ftl 0.292, influx_sum 0.236, lt 0.230, influx 0.177, evt 0.158
