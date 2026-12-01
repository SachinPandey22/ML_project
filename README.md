# Mars Express `NPWD2372` Current Estimation — CS 4347 Fall 2026

Sachin Pandey (ihn10), Misan Parajuli (bgg66). Report: `ProjectReport_MarsExpress.md` / `.pdf`.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Download `ThermalPowerConsumptionMarsExpress60` (OpenML #45716) and save it as
`dataset.csv` (header row, missing values as empty cells) in the project root.

## Run order (from `src/`)

| Script | Plan step | Output |
|---|---|---|
| `eda.py` | EDA | `results/eda.md`, EDA figures |
| `baselines.py` | Baselines (validation only) | `results/baselines.md` |
| `feature_selection.py` | Ridge/Lasso, feature selection, PCA (~2 min) | `results/feature_selection.md`, `results/selected_features.json` |
| `tuning.py` | RF / boosting search with `TimeSeriesSplit`, engineered features (~6 min) | `results/tuning.md`, `results/final_config.json` |
| `final_eval.py` | **Single test pass** for every model (~2 min) | `results/final_test.md`, final figures |

Rules the code follows: chronological 60/20/20 split; preprocessing fitted on the
fitting period only; rows with a missing target or target lag are dropped (lags are
never imputed); tuning uses `TimeSeriesSplit` inside train; only `final_eval.py`
reads the test period; seed 42.
