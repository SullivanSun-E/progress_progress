# XGBoost track

Ryan's day-ahead and within-day XGBoost models for the Hong Kong maximum temperature. This folder does not train the Random Forest, Gradient Boosting, or KNN models.

## Quick Teacher Replication (< 60 Seconds)

The checked-in CSVs under `RESULT/daily/` and `outputs/` are the daily replication evidence. From this folder:

```bash
python xgb_daily.py
python xgb_hourly.py
python xgb_backtest.py
```

No download step is required for the daily script. `data/hko_training_set.csv` and `data/pm_markets_cleaned.csv` are already here. Regenerating the daily search takes about a minute.

`xgb_hourly.py` also needs `data/hourly_frame.csv` and `data/daily_table.csv`. `xgb_backtest.py` also needs `data/pm_price_10min.csv`. Those three tables were not in the source bundle, so the hourly fit and the Polymarket backtest were not rerun.

## Evidence Map

| Script | CSV | Claim it supports |
|---|---|---|
| `xgb_daily.py` | `RESULT/daily/xgb_daily_metrics.csv` | Default test RMSE 1.679°C. Tuned test RMSE 1.675°C, bracket hit 26.1%, bracket log-loss 1.953. |
| `xgb_daily.py` | `RESULT/daily/xgb_daily_settings.csv` | Tuned settings: depth 3, learning rate 0.03, minimum child weight 1, 1,419 trees. |
| `xgb_daily.py` | `RESULT/daily/xgb_daily_tuning_log.csv` | Validation RMSE for every depth, learning rate, and child-weight combination. |
| `xgb_daily.py` | `RESULT/daily/xgb_daily_predictions.csv` | Validation and test predictions for the default and tuned models. |
| `xgb_daily.py` | `RESULT/daily/xgb_daily_importance.csv` | Permutation importance on 2023, five repeats. |
| `xgb_daily.py` | `outputs/daily_preds.csv` | `date, split, actual, pred_default, pred_tuned, pred_upgraded`. |
| `xgb_daily.py` | `outputs/daily_bracket_probs.csv` | Tuned-model Normal probability for each market bracket. |
| `xgb_hourly.py` | `RESULT/hourly/xgb_hourly_metrics.csv` | Hourly log-loss and RMSE once the hourly tables are present. |
| `xgb_hourly.py` | `RESULT/hourly/xgb_hourly_tuning_log.csv` | Validation log-loss for the hourly grid. |
| `xgb_hourly.py` | `outputs/hourly_probs.csv` | `date, hour, time_hkt, rmax, final_max, version, p_d0..p_d8`. |
| `xgb_backtest.py` | `RESULT/backtest/xgb_backtest_summary.csv` | First-signal PnL at 00:10 and, for the hourly model, at h:10 and a 70-minute lag. |
| `xgb_backtest.py` | `RESULT/backtest/xgb_backtest_first_signal_trades.csv` | First-signal trades. |

## XGBoost Results

| Track | Version | Result from this run |
|---|---|---|
| Daily | Default | Test RMSE 1.679°C. Bracket hit 26.0%. Bracket log-loss 1.952 using the default model's own 2023 residual SD. The suite-matched figure, which reused the tuned SD, is 1.957. Settings: 400 trees, learning rate 0.05, depth 4, minimum child weight 5. |
| Daily | Tuned | Test RMSE 1.675°C. Bracket hit 26.1%. Bracket log-loss 1.953. Settings: depth 3, learning rate 0.03, minimum child weight 1, 1,419 trees. |
| Hourly | Tuned | Not rerun. The published hourly result on the test window from 1 Sep 2026 is log-loss 0.943 against a per-hour baseline of 1.025, and RMSE 0.865°C. The saved tuning log chose depth 3, learning rate 0.1, minimum child weight 10, and 77 trees. |

`pred_upgraded` is blank. That column is the XGBoost model with the HKO forecast added as an input, and the forecast bulletin archive is not in this folder.

The published hourly backtest at h:10 was about +6.80 on the first signal. Recomputing it needs `data/pm_price_10min.csv`.
