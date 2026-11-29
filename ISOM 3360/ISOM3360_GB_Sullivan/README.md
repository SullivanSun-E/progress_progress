# Gradient Boosting track

Sullivan's day-ahead and within-day Gradient Boosting models for the Hong Kong maximum temperature. This folder does not train the Random Forest, KNN, or XGBoost models.

## Run Order

The checked-in CSVs under `RESULT/` and `outputs/` are the results of the two steps below. From this folder:

### 1. Train the daily models

`data/hko_training_set.csv` and `data/pm_markets_cleaned.csv` are already in the folder. Train 2010–2022, choose settings on 2023, and test from 1 January 2024 through 23 November 2026.

```bash
python gb_daily.py
```

This writes `RESULT/daily/`. The search takes about 8 minutes. Test RMSE is 1.804°C for the default model and 1.682°C for the tuned model (depth 4, learning rate 0.05, 533 trees).

### 2. Fit the seven quantile models

Run this after step 1. It reads the tuned settings from `RESULT/daily/gb_daily_settings.csv`.

```bash
python gb_quantile.py
```

This writes `RESULT/quantile/` plus `outputs/daily_preds.csv` and `outputs/daily_bracket_probs.csv`. The seven fits take about 3 minutes. The 2023 search selects a spread of 1.15. Test bracket log-loss is 1.997, and 80% coverage is 76.7%.

### 3. Hourly model and backtest, not run

These commands are in the folder and were not executed. `gb_hourly.py` needs `data/hourly_frame.csv` and `data/daily_table.csv`. `gb_backtest.py` needs `data/pm_price_10min.csv`, and it reads the daily and quantile CSVs from steps 1 and 2.

```bash
python gb_hourly.py
python gb_backtest.py
```

## Evidence Map

| Script | CSV | Claim it supports |
|---|---|---|
| `gb_daily.py` | `RESULT/daily/gb_daily_metrics.csv` | Default test RMSE 1.804°C. Tuned test RMSE 1.682°C, bracket hit 26.7%, bracket log-loss 1.956. |
| `gb_daily.py` | `RESULT/daily/gb_daily_settings.csv` | Tuned settings `max_depth=4`, `learning_rate=0.05`, `n_estimators=533`. |
| `gb_daily.py` | `RESULT/daily/gb_daily_tuning_log.csv` | Validation RMSE for every depth and learning-rate pair. |
| `gb_daily.py` | `RESULT/daily/gb_daily_predictions.csv` | Validation and test predictions for the default and tuned models. |
| `gb_daily.py` | `RESULT/daily/gb_daily_importance.csv` | Permutation importance on 2023, five repeats. |
| `gb_quantile.py` | `RESULT/quantile/gb_spread_calibration.csv` | Spread multiplier chosen on 2023. Selected value 1.15. |
| `gb_quantile.py` | `RESULT/quantile/gb_quantile_vs_normal.csv` | Calibrated test bracket log-loss 1.997 and 80% interval coverage. |
| `gb_quantile.py` | `RESULT/quantile/gb_quantile_predictions.csv` | Seven calibrated percentiles for validation and test. |
| `gb_quantile.py` | `RESULT/quantile/gb_reliability.csv` | Predicted probability against observed frequency. |
| `gb_quantile.py` | `outputs/daily_preds.csv` | `date, split, actual, pred_default, pred_tuned, pred_upgraded`. |
| `gb_quantile.py` | `outputs/daily_bracket_probs.csv` | Calibrated quantile probability for each market bracket. |
| `gb_hourly.py` | `RESULT/hourly/gb_hourly_metrics.csv` | Not written in this run. Needs `data/hourly_frame.csv` and `data/daily_table.csv`. |
| `gb_hourly.py` | `outputs/hourly_probs.csv` | Not written in this run. Columns would be `date, hour, time_hkt, rmax, final_max, version, p_d0..p_d8`. |
| `gb_backtest.py` | `RESULT/backtest/gb_backtest_summary.csv` | Not written in this run. Needs `data/pm_price_10min.csv`. |

## Gradient Boosting Results

| Track | Version | Result from this run |
|---|---|---|
| Daily | Default | Test RMSE 1.804°C. Bracket log-loss 2.019 using the default model's own 2023 residual SD. The suite-matched figure, which reused the tuned SD, is 2.043. |
| Daily | Tuned | Test RMSE 1.682°C. Bracket hit 26.7%. Bracket log-loss 1.956. Settings: depth 4, learning rate 0.05, 533 trees. |
| Daily | 7-quantile | Spread x1.15. Test bracket log-loss 1.997. 80% coverage 76.7%. |
| Hourly | Default | Not rerun. The suite benchmark is 100 trees, learning rate 0.05, depth 2. |
| Hourly | Tuned | Not rerun. The suite benchmark is learning rate 0.1, depth 3, minimum leaf 20, 40 iterations, validation log-loss 0.9477, test log-loss 0.9579, RMSE 0.868°C, first-signal PnL +3.14. |

The published daily-upgrade backtest of about +7.04 PnL needs `data/pm_price_10min.csv`, which is not in this folder. `gb_backtest.py` is ready to score the daily default, daily tuned, and calibrated quantile forecasts at 00:10 when that file is added.

The default daily model previously inherited the tuned residual standard deviation. `gb_daily_metrics.csv` now reports both that suite-matched log-loss and the log-loss from the default model's own 2023 residual SD.
