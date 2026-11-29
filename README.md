# Hong Kong Temperature Prediction Market

## Overview

This project uses HKO weather data and Polymarket Hong Kong temperature markets to evaluate three day-ahead approaches:

- Sullivan Sun's Gradient Boosting models: a default regression on the 22 Lasso-selected features, a tuned regression on all 34 weather features, and a seven-quantile forecast distribution.
- A neural network with one hidden-layer stack for the continuous daily maximum and one network for each 1°C cutoff.
- A k-means++ model that assigns each day to a weather cluster and predicts that cluster's mean training maximum.

Polymarket contracts use one-degree brackets. For example, the `31 C` bracket represents temperatures from `31.0` through `31.9` C, the same event as the floor of the daily maximum equaling 31.

The hourly Gradient Boosting classifier and the Polymarket backtest are in the same folder. They were not rerun, because the hourly weather tables and the 10-minute price file are not in the folder.

## Environment

The project uses this Python interpreter:

```bash
/home/codespace/.python/current/bin/python3
```

Required packages include `numpy`, `pandas`, `scipy`, `scikit-learn`, `statsmodels`, and `pypdf`. The Gradient Boosting scripts also use the packages in `ISOM 3360/ISOM3360_GB_Sullivan/requirements.txt`.

Run the data steps from the repository root:

```bash
cd /workspaces/progress_progress
```

Run the Gradient Boosting scripts from their folder:

```bash
cd "ISOM 3360/ISOM3360_GB_Sullivan"
```

## Run Order

### 1. Refresh HKO data

This downloads or reuses the cached HKO source files, builds lagged weather features, and writes the daily table used by Gradient Boosting. Every predictor is known by the end of the previous day.

```bash
/home/codespace/.python/current/bin/python3 "ISOM 3360/hko_build_training_set.py"
```

Outputs:

```text
ISOM 3360/Storage/HKO/raw_hko/
ISOM 3360/Storage/HKO/processed/hko_daily_observations.csv
ISOM 3360/Storage/HKO/processed/hko_training_set.csv
```

The Gradient Boosting run uses the copy at `ISOM 3360/ISOM3360_GB_Sullivan/data/hko_training_set.csv`, covering `2010-01-01` through `2026-11-23`. The builder's default end date is `2026-09-30`. Custom dates can be supplied with `--start` and `--end`.

### 2. Select the default Gradient Boosting features

This performs correlation screening, VIF reporting, and Lasso feature selection. The default Gradient Boosting model keeps the 22 selected columns: lagged temperature, humidity, pressure, rain, solar radiation, evaporation, wind, recent changes, the seasonal sine and cosine, and year. The tuned model keeps all 34 columns in the training table.

```bash
/home/codespace/.python/current/bin/python3 "ISOM 3360/cleaning.py"
```

Output:

```text
ISOM 3360/Storage/HKO/cleaned/hko_training_set_cleaned.csv
```

`gb_daily.py` applies those 22 names inside the script. It reads `data/hko_training_set.csv` directly.

### 3. Refresh Polymarket data

This downloads market metadata, hourly Yes prices, and HKO settlement data. Gradient Boosting uses the market file for bracket labels. Prices stay out of the training step.

```bash
/home/codespace/.python/current/bin/python3 "ISOM 3360/polymarket_hk_temp_scraper.py"
```

Raw scraper outputs:

```text
ISOM 3360/Storage/PM/pm_markets.csv
ISOM 3360/Storage/PM/pm_price_history_hourly.csv
ISOM 3360/Storage/PM/hko_daily_extract.csv
```

### 4. Clean Polymarket data

This normalizes dates, timestamps, numeric fields, and prices; removes duplicate market keys; and keeps the original exports unchanged. The cleaned market file is the copy Gradient Boosting reads from `ISOM 3360/ISOM3360_GB_Sullivan/data/pm_markets_cleaned.csv`.

```bash
/home/codespace/.python/current/bin/python3 "ISOM 3360/clean_pm_data.py"
```

Outputs:

```text
ISOM 3360/Storage/PM/cleaned/pm_markets_cleaned.csv
ISOM 3360/Storage/PM/cleaned/pm_price_history_hourly_cleaned.csv
ISOM 3360/Storage/PM/cleaned/hko_daily_extract_cleaned.csv
```

The Gradient Boosting backtest reads 10-minute Yes prices from `data/pm_price_10min.csv`. That file is separate from the hourly price history and is not produced by this clean step.

### 5. Train the daily Gradient Boosting models

Run this from `ISOM 3360/ISOM3360_GB_Sullivan`. The time split is:

- Training: 2010 through 2022 (4,748 days)
- Validation: 2023 (365 days), used to choose depth, learning rate, and tree count
- Test: 1 January 2024 through 23 November 2026 (1,058 days), after a refit on 2010–2023

```bash
cd "ISOM 3360/ISOM3360_GB_Sullivan"
python gb_daily.py
```

The default model uses 100 trees, learning rate 0.05, depth 2, a minimum leaf size of 3, 70% of the features at each split, and an 80% row subsample. The tuned model searches depth in `{2, 3, 4, 5}` and learning rate in `{0.02, 0.05, 0.10}`, grows up to 1,500 trees, and keeps the tree count with the lowest 2023 RMSE. The selected setting is depth 4, learning rate 0.05, and 533 trees.

Results are written to:

```text
ISOM 3360/ISOM3360_GB_Sullivan/RESULT/daily/gb_daily_predictions.csv
ISOM 3360/ISOM3360_GB_Sullivan/RESULT/daily/gb_daily_metrics.csv
ISOM 3360/ISOM3360_GB_Sullivan/RESULT/daily/gb_daily_settings.csv
ISOM 3360/ISOM3360_GB_Sullivan/RESULT/daily/gb_daily_tuning_log.csv
ISOM 3360/ISOM3360_GB_Sullivan/RESULT/daily/gb_daily_importance.csv
```

On the test set, the default RMSE is 1.804°C and the tuned RMSE is 1.682°C. The tuned bracket hit rate is 26.7% and the tuned bracket log-loss is 1.956. The default log-loss, 2.019, uses that model's own 2023 residual standard deviation of 1.74°C. The suite-matched figure, 2.043, reuses the tuned residual standard deviation of 1.54°C and is stored in the same metrics file.

Bracket probabilities for these two point forecasts come from a normal distribution centered on the prediction.

### 6. Fit the seven quantile Gradient Boosting models

Run this after step 5, from the same folder. It reads the tuned depth, learning rate, and tree count from `RESULT/daily/gb_daily_settings.csv`.

```bash
python gb_quantile.py
```

Seven quantile regressions are fit at 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, and 0.95. Each day's quantiles are sorted so a higher percentile cannot fall below a lower one. The forecast distribution is a piecewise-linear CDF with normal tails. A spread multiplier from 0.80 to 2.00, in steps of 0.05, is chosen by minimizing 2023 bracket log-loss. The selected multiplier is 1.15.

Results are written to:

```text
ISOM 3360/ISOM3360_GB_Sullivan/RESULT/quantile/gb_quantile_predictions.csv
ISOM 3360/ISOM3360_GB_Sullivan/RESULT/quantile/gb_spread_calibration.csv
ISOM 3360/ISOM3360_GB_Sullivan/RESULT/quantile/gb_quantile_vs_normal.csv
ISOM 3360/ISOM3360_GB_Sullivan/RESULT/quantile/gb_reliability.csv
ISOM 3360/ISOM3360_GB_Sullivan/outputs/daily_preds.csv
ISOM 3360/ISOM3360_GB_Sullivan/outputs/daily_bracket_probs.csv
```

On the test set, the calibrated quantile model has bracket log-loss 1.997 and 80% interval coverage of 76.7%. The tuned point forecast with one normal residual standard deviation still has the lower bracket log-loss, 1.956.

### 7. Train the hourly Gradient Boosting classifier

This step was not run. It needs `data/hourly_frame.csv` and `data/daily_table.csv`.

```bash
python gb_hourly.py
```

At hour `h` the running maximum since midnight is known. The model predicts how many further degrees the final maximum will rise, in classes 0 through 8. Training days end on 30 June 2026, validation is July–August 2026, and the test period starts on 1 September 2026. The default classifier uses 100 iterations, learning rate 0.05, and depth 2. The tuned search covers learning rate in `{0.05, 0.1}`, depth in `{3, 5}`, and minimum leaf size in `{20, 100}`.

The published suite result for the tuned hourly model, which this run did not recompute, is learning rate 0.1, depth 3, minimum leaf 20, 40 iterations, validation log-loss about 0.948, test log-loss about 0.958, and RMSE about 0.87°C.

### 8. Run the Gradient Boosting Polymarket backtest

This step was not run. It needs `data/pm_price_10min.csv`, plus the prediction files from steps 5 and 6. The hourly leg also needs step 7.

```bash
python gb_backtest.py
```

The taker fee is:

```text
fee = 0.05 * price * (1 - price)
```

For Buy Yes:

```text
edge = model_p - price - fee
```

For Buy No:

```text
edge = (1 - model_p) - (1 - price) - fee
```

A trade is recorded when the edge exceeds 0.05. Excluded market dates are `2026-03-13`, `2026-03-14`, `2026-05-18`, and `2026-05-19`. Daily default, daily tuned, and calibrated quantile forecasts are scored at 00:10. The tuned hourly forecast is scored at `h:10`, and the same signals are also priced 70 minutes later. A 5,000-draw day-block bootstrap uses seed 0.

Results would be written to:

```text
ISOM 3360/ISOM3360_GB_Sullivan/RESULT/backtest/gb_backtest_summary.csv
ISOM 3360/ISOM3360_GB_Sullivan/RESULT/backtest/gb_backtest_first_signal_trades.csv
```

The published suite figures, which this run did not recompute, are a daily quantile first-signal PnL of about +7.04 and an hourly first-signal PnL of about +3.14.

### 9. Train the neural network

Run this from the repository root after step 2. It reads the cleaned HKO table and uses the same split as the daily Gradient Boosting models: train through 2022, validate on 2023, and test from 2024 onward. Each network has hidden layers of 64 and 32 units. Features are standardized on the training rows of that split. Cutoff classifiers run from 8°C through the highest observed degree, and the cutoff probabilities are made monotonic.

```bash
/home/codespace/.python/current/bin/python3 "ISOM 3360/ann_models.py"
```

Results are written to:

```text
ISOM 3360/RESULT/ann_predictions.csv
ISOM 3360/RESULT/ann_metrics.csv
```

On the test set the temperature RMSE is 1.73°C and the MAE is 1.35°C. On 2023 the RMSE is 1.65°C and the MAE is 1.32°C.

### 10. Cluster days and predict with k-means++

Run these from the repository root after step 2. Both scripts read the cleaned HKO table, standardize the weather features, and leave out `date`, `year`, and the target. The first script clusters every day and chooses `k` from 2 through 8 by silhouette score. The second script predicts the daily maximum: each day is assigned to the nearest cluster, and the prediction is that cluster's mean training temperature. Cutoff probabilities are the share of training days in the cluster at or above each cutoff. When `--k` is omitted, `k` is chosen from 2 through 20 by the lowest 2023 RMSE.

```bash
/home/codespace/.python/current/bin/python3 "ISOM 3360/kmeans_plus_plus.py"
/home/codespace/.python/current/bin/python3 "ISOM 3360/kmeans_plus_plus_predict.py"
```

Results are written to:

```text
ISOM 3360/RESULT/kmeans/kmeans_assignments.csv
ISOM 3360/RESULT/kmeans/kmeans_cluster_summary.csv
ISOM 3360/RESULT/kmeans/kmeans_k_selection.csv
ISOM 3360/RESULT/kmeans/kmeans_predictions.csv
ISOM 3360/RESULT/kmeans/kmeans_metrics.csv
ISOM 3360/RESULT/kmeans/kmeans_prediction_clusters.csv
ISOM 3360/RESULT/kmeans/kmeans_prediction_k_selection.csv
```

Silhouette score selects 2 clusters: a cooler group of 2,759 days with mean maximum 21.9°C, and a warmer group of 3,358 days with mean maximum 30.6°C. The prediction search selects 19 clusters. On the test set that model has RMSE 2.61°C and MAE 2.08°C. On 2023 the RMSE is 2.40°C and the MAE is 1.94°C.

## Interpreting Results

The day-ahead regression is evaluated with RMSE and MAE. Lower values are better. Bracket hit is the share of days on which the floor of the prediction equals the floor of the actual maximum. Bracket log-loss is the mean negative log probability of that integer degree. The quantile model is also evaluated by 80% and 90% interval coverage.

On the Gradient Boosting test window of 1,058 days, persistence (yesterday's maximum) has RMSE 2.10°C and a 21.8% bracket hit rate. The tuned Gradient Boosting model has RMSE 1.68°C and a 26.7% hit rate. On the cleaned-table test period from 2024 onward, the neural network RMSE is 1.73°C and the 19-cluster k-means++ RMSE is 2.61°C. Those two test windows are not the same length, because the Gradient Boosting table runs through 23 November 2026 and the cleaned table used by the other two models ends earlier.

Polymarket prices are not model inputs. They are reserved for the backtest, where model probabilities are compared with market prices after fees and a minimum edge.

## Future Forecasting

The current Gradient Boosting scripts evaluate dates that already have known target temperatures. They do not yet generate an unlabeled forecast after the latest HKO date.

To forecast a future date, the project needs:

1. New HKO observations through the day before the forecast date.
2. A prediction mode that builds features without requiring the future target.
3. A model retrained on all labelled historical data available at that time.

Missing future target values do not prevent forecasting, but future input weather observations are required for lagged and rolling features.

## Daily GitHub Action

The workflow at `.github/workflows/daily-data-update.yml` runs every day at `01:15 UTC`. It can also be started manually from the repository's **Actions** tab.

The daily workflow:

1. Installs the Python dependencies.
2. Refreshes Polymarket markets, hourly prices, and HKO settlement extracts.
3. Cleans the PM files.
4. Commits and pushes changed files under `ISOM 3360/Storage/PM`.

The workflow does not retrain Gradient Boosting, the neural network, or k-means++ every day. The HKO historical CSV source is updated less frequently, and model training requires completed target temperatures. When new labelled HKO data becomes available, run the HKO builder, the feature-selection script, `gb_daily.py`, `gb_quantile.py`, `ann_models.py`, and `kmeans_plus_plus_predict.py` before publishing new model results.

For the scheduled workflow to push commits, the repository Actions setting **Workflow permissions** must allow read and write access to repository contents.
