# ISOM 3360: Hong Kong Temperature Prediction

This repository contains Sullivan Sun's Gradient Boosting evaluation track for the Hong Kong Observatory daily maximum, plus a neural network and a k-means++ model on the cleaned HKO table. The shared data scripts build the lagged weather features and the Polymarket extracts. `gb_daily.py` and `gb_quantile.py` were run on the checked-in training file. The hourly classifier and the Gradient Boosting backtest are in the same folder and were not rerun.

Each prediction file now carries `hko_forecast_c`, the HKO official maximum issued the evening before the target day. That column is a reference forecast. The models themselves are fit on lagged HKO observations, and the score for every model is the error against the observed HKO maximum.

Polymarket contracts use one-degree brackets. The `31 C` bracket is `31.0` through `31.9` C, the same event as the floor of the daily maximum equaling 31.

## 60-second teacher fast track

From the repository root, with the environment activated, run the daily and quantile Gradient Boosting scripts against the checked-in data:

```bash
python "ISOM 3360/ISOM3360_GB_Sullivan/gb_daily.py"
python "ISOM 3360/ISOM3360_GB_Sullivan/gb_quantile.py"
```

The scripts print the test scores and write the CSVs under `ISOM 3360/ISOM3360_GB_Sullivan/RESULT/`. The daily search takes about 8 minutes and the seven quantile fits take about 3 minutes, so a full rerun is longer than 60 seconds. The checked-in result files are the evidence from this checkout. These two commands do not require the large hourly HKO archive or the 10-minute price file.

## Environment

Python 3.12 or later is a suitable runtime. From the repository root:

```bash
python -m venv .venv
```

Activate the environment for your shell:

```bash
PowerShell: .\.venv\Scripts\Activate.ps1
macOS/Linux: source .venv/bin/activate
```

```bash
python -m pip install -r "ISOM 3360/ISOM3360_GB_Sullivan/requirements.txt"
```

The `.venv` directory is local and ignored by Git. That requirements file covers Gradient Boosting, the neural network, and k-means++.

## Transparent replication guide: Steps 1–10

Run commands from the repository root unless a step says otherwise.

### Step 1: Set up Python

Create and activate `.venv` and install `ISOM 3360/ISOM3360_GB_Sullivan/requirements.txt` using the commands above.

### Step 2: Refresh HKO daily data and build features

```bash
python "ISOM 3360/hko_build_training_set.py"
```

The builder caches the monthly HKO CSV series under `ISOM 3360/Storage/HKO/raw_hko/` and writes observations and lagged features under `ISOM 3360/Storage/HKO/processed/`. The Gradient Boosting run uses the copy at `ISOM 3360/ISOM3360_GB_Sullivan/data/hko_training_set.csv`, from 1 January 2010 through 23 November 2026. The builder's default end date is 30 September 2026. Pass `--start` and `--end` to change the window.

### Step 3: Clean the training set

```bash
python "ISOM 3360/cleaning.py"
```

Correlations use available observations. VIF and Lasso use complete predictor rows, and rows with missing selected predictors are excluded from the cleaned modeling file. The default Gradient Boosting model uses the 22 Lasso-selected columns. The tuned model keeps all 34 columns in `data/hko_training_set.csv`. The neural network and k-means++ read `ISOM 3360/Storage/HKO/cleaned/hko_training_set_cleaned.csv`.

### Step 4: Refresh Polymarket source files

This step requires network access.

```bash
python "ISOM 3360/polymarket_hk_temp_scraper.py"
```

The scraper writes market metadata, hourly Yes prices, and the HKO daily extract under `ISOM 3360/Storage/PM/`. Gradient Boosting uses the market file for bracket labels. Prices are not model inputs.

### Step 5: Clean Polymarket markets, prices, and settlements

```bash
python "ISOM 3360/clean_pm_data.py"
```

This normalizes dates, timestamps, numeric fields, and prices, and removes duplicate market keys. The original exports stay in place. The cleaned market file used by Gradient Boosting is `ISOM 3360/ISOM3360_GB_Sullivan/data/pm_markets_cleaned.csv`.

### Step 6: Train the daily Gradient Boosting models

```bash
python "ISOM 3360/ISOM3360_GB_Sullivan/gb_daily.py"
```

The split is train 2010–2022 (4,748 days), validation 2023 (365 days), and test 1 January 2024 through 23 November 2026 (1,058 days). The test model is refit on 2010–2023. The default model uses 100 trees, learning rate 0.05, and depth 2 on the 22 Lasso features. The tuned search covers depth in `{2, 3, 4, 5}` and learning rate in `{0.02, 0.05, 0.10}`, grows up to 1,500 trees, and keeps the tree count with the lowest 2023 RMSE. The selected setting is depth 4, learning rate 0.05, and 533 trees.

Results are saved under `ISOM 3360/ISOM3360_GB_Sullivan/RESULT/daily/`. The default bracket log-loss uses that model's own 2023 residual standard deviation. The metrics file also stores the suite-matched figure, which reused the tuned residual standard deviation.

### Step 7: Fit the seven quantile Gradient Boosting models

Run this after Step 6. It reads the tuned depth, learning rate, and tree count from `RESULT/daily/gb_daily_settings.csv`.

```bash
python "ISOM 3360/ISOM3360_GB_Sullivan/gb_quantile.py"
```

Seven quantile regressions are fit at 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, and 0.95. Each day's quantiles are sorted so a higher percentile cannot fall below a lower one. The distribution is a piecewise-linear CDF with normal tails. A spread multiplier from 0.80 to 2.00, in steps of 0.05, is chosen by minimizing 2023 bracket log-loss. The selected multiplier is 1.15.

Results are saved under `ISOM 3360/ISOM3360_GB_Sullivan/RESULT/quantile/`. Team-compatible copies are `outputs/daily_preds.csv` and `outputs/daily_bracket_probs.csv`.

### Step 8: Run the Gradient Boosting backtest

This step was not run. It needs `ISOM 3360/ISOM3360_GB_Sullivan/data/pm_price_10min.csv`.

```bash
python "ISOM 3360/ISOM3360_GB_Sullivan/gb_backtest.py"
```

The fee is `0.05 * price * (1 - price)`. Buy Yes edge is `model_p - price - fee`. Buy No edge is `(1 - model_p) - (1 - price) - fee`. A trade is recorded when the edge exceeds 0.05. Excluded market dates are 13 March, 14 March, 18 May, and 19 May 2026. Daily default, daily tuned, and calibrated quantile forecasts are scored at 00:10. The tuned hourly forecast is scored at `h:10`, and the same signals are also priced 70 minutes later. A 5,000-draw day-block bootstrap uses seed 0.

The summary and first-signal trades would be saved under `ISOM 3360/ISOM3360_GB_Sullivan/RESULT/backtest/`.

### Step 9: Prepare the hourly HKO dataset and run the hourly Gradient Boosting classifier

This step was not run. Obtain `hourly_frame.csv` and `daily_table.csv` from the team's hourly HKO pipeline and place them in `ISOM 3360/ISOM3360_GB_Sullivan/data/`. The multi-year archive is large and should stay out of Git.

```bash
python "ISOM 3360/ISOM3360_GB_Sullivan/gb_hourly.py"
```

At hour `h` the running maximum since midnight is known. The classifier predicts how many further degrees the final maximum will rise, in classes 0 through 8. Training days end on 30 June 2026, validation is July–August 2026, and the test period starts on 1 September 2026. The default classifier uses 100 iterations, learning rate 0.05, and depth 2. The tuned search covers learning rate in `{0.05, 0.1}`, depth in `{3, 5}`, and minimum leaf size in `{20, 100}`.

### Step 10: Read the checked-in Gradient Boosting evidence

Steps 6 and 7 already write the files a reader needs. No further suite script is required for the daily and quantile claims.

```text
ISOM 3360/ISOM3360_GB_Sullivan/RESULT/daily/gb_daily_metrics.csv
ISOM 3360/ISOM3360_GB_Sullivan/RESULT/daily/gb_daily_predictions.csv
ISOM 3360/ISOM3360_GB_Sullivan/RESULT/daily/gb_daily_settings.csv
ISOM 3360/ISOM3360_GB_Sullivan/RESULT/daily/gb_daily_tuning_log.csv
ISOM 3360/ISOM3360_GB_Sullivan/RESULT/daily/gb_daily_importance.csv
ISOM 3360/ISOM3360_GB_Sullivan/RESULT/quantile/gb_quantile_vs_normal.csv
ISOM 3360/ISOM3360_GB_Sullivan/RESULT/quantile/gb_spread_calibration.csv
ISOM 3360/ISOM3360_GB_Sullivan/RESULT/quantile/gb_reliability.csv
ISOM 3360/ISOM3360_GB_Sullivan/outputs/daily_preds.csv
ISOM 3360/ISOM3360_GB_Sullivan/outputs/daily_bracket_probs.csv
ISOM 3360/Storage/HKO/processed/hko_official_forecast.csv
ISOM 3360/RESULT/hko_forecast_reference.csv
```

The hourly classifier and the backtest still need the hourly frame, the daily table, and 10-minute prices. Those three files are not in this folder.

## Evidence map

| Evidence | Purpose | Location |
|---|---|---|
| Daily Gradient Boosting | Default and tuned day-ahead regression, tuning log, and permutation importance | `ISOM 3360/ISOM3360_GB_Sullivan/gb_daily.py` |
| Daily result tables | Test predictions, metrics, settings, tuning log, and importance | `ISOM 3360/ISOM3360_GB_Sullivan/RESULT/daily/` |
| Seven-quantile Gradient Boosting | Quantile fit, spread calibration, coverage, and reliability | `ISOM 3360/ISOM3360_GB_Sullivan/gb_quantile.py` |
| Quantile result tables | Predictions, calibration, coverage, and reliability | `ISOM 3360/ISOM3360_GB_Sullivan/RESULT/quantile/` |
| Team export | `daily_preds.csv` and `daily_bracket_probs.csv` | `ISOM 3360/ISOM3360_GB_Sullivan/outputs/` |
| Hourly Gradient Boosting | Within-day classifier. Not run in this checkout | `ISOM 3360/ISOM3360_GB_Sullivan/gb_hourly.py` |
| Gradient Boosting backtest | 00:10 daily quotes and `h:10` hourly quotes. Not run in this checkout | `ISOM 3360/ISOM3360_GB_Sullivan/gb_backtest.py` |
| Shared helpers | Paths, scores, bracket probabilities, and the backtest function | `ISOM 3360/ISOM3360_GB_Sullivan/gb_common.py` |
| Intraday feature code | Hourly feature construction used by `gb_hourly.py` | `ISOM 3360/ISOM3360_GB_Sullivan/xgb_features.py` |
| GB training table | HKO rows from 2010-01-01 through 2026-11-23 | `ISOM 3360/ISOM3360_GB_Sullivan/data/hko_training_set.csv` |
| GB market table | Cleaned Polymarket brackets | `ISOM 3360/ISOM3360_GB_Sullivan/data/pm_markets_cleaned.csv` |
| Canonical daily builder | HKO observations and lagged training set | `ISOM 3360/Storage/HKO/processed/` |
| HKO official forecast | Evening-before maximum, joined onto the prediction files as `hko_forecast_c` | `ISOM 3360/Storage/HKO/processed/hko_official_forecast.csv` |
| Forecast reference scores | RMSE, MAE, bias, and bracket hit against that forecast | `ISOM 3360/RESULT/hko_forecast_reference.csv` |
| Neural network | Continuous maximum and 1°C cutoff probabilities | `ISOM 3360/ann_models.py` |
| k-means++ | Weather-day clusters and cluster-mean forecasts | `ISOM 3360/kmeans_plus_plus.py`, `ISOM 3360/kmeans_plus_plus_predict.py` |

All Gradient Boosting scripts derive project paths from `__file__`. No `/home/claude/...` paths are required. The data-prep scripts and `.github/workflows/daily-data-update.yml` are retained.

## Gradient Boosting results from this checkout

| Run | Test rows | RMSE (°C) | MAE (°C) | Bracket log-loss | P&L |
|---|---:|---:|---:|---:|---:|
| Daily GB, default | 1,058 | 1.804 | 1.434 | 2.018 | — |
| Daily GB, tuned | 1,058 | 1.682 | 1.317 | 1.956 | — |
| Seven-quantile GB, spread ×1.15 | 1,058 | — | — | 1.997 | — |
| Hourly GB, tuned | — | 0.868 | — | 0.958 | +3.14 |

The 1,058 test days run from 1 January 2024 through 23 November 2026. The tuned setting is depth 4, learning rate 0.05, and 533 trees. Its bracket hit rate is 26.7%. The default hit rate is 21.6%. On the same days, predicting yesterday's maximum has RMSE 2.10°C and a 21.8% hit rate.

The default bracket log-loss of 2.018 uses that model's own 2023 residual standard deviation, 1.74°C. The suite-matched figure, which reused the tuned standard deviation of 1.54°C, is 2.043 and is stored in `gb_daily_metrics.csv`.

The calibrated quantile model covers the actual maximum with its nominal 80% interval on 76.7% of test days. The average width of that interval is 4.14°C. The tuned point forecast with one normal residual still has the lower bracket log-loss, 1.956 against 1.997. The quantile point forecast is the median, so this table leaves its RMSE blank and scores the distribution with bracket log-loss.

Permutation importance on 2023 is led by yesterday's mean temperature, yesterday's minimum, and the seasonal cosine. The year column has zero importance once the seasonal terms are present.

The hourly row and the published daily-quantile first-signal PnL of about +7.04 are the earlier suite figures. This checkout did not recompute them. The backtest fee is `0.05 * price * (1 - price)`, and the minimum edge is 5 percentage points.

### HKO official forecast

The evening-before HKO forecast is available for 1,035 of the 1,058 Gradient Boosting test days. The other 23 test days, and all of 2023, are blank in `hko_forecast_c`. On those 1,035 days the official forecast has RMSE 1.175°C, MAE 0.923°C, bias −0.129°C, and a 33.6% bracket hit rate.

| Run | Rows | RMSE (°C) | MAE (°C) | Bracket hit |
|---|---:|---:|---:|---:|
| HKO official forecast, evening before | 1,035 | 1.175 | 0.923 | 33.6% |
| Daily GB, default | 1,035 | 1.777 | 1.416 | 21.6% |
| Daily GB, tuned | 1,035 | 1.662 | 1.303 | 26.8% |
| Seven-quantile GB, median | 1,035 | 1.678 | 1.302 | 24.4% |

The same reference is joined onto `gb_daily_predictions.csv`, `outputs/daily_preds.csv`, and `gb_quantile_predictions.csv`. Full scores are in `ISOM 3360/RESULT/hko_forecast_reference.csv`.

## Optional hourly extension

`gb_hourly.py` needs `hourly_frame.csv` and `daily_table.csv` in `ISOM 3360/ISOM3360_GB_Sullivan/data/`. `gb_backtest.py` also needs `pm_price_10min.csv`. The published tuned hourly result is learning rate 0.1, depth 3, minimum leaf 20, 40 iterations, validation log-loss about 0.948, test log-loss about 0.958, RMSE about 0.87°C, and first-signal PnL about +3.14.

## Neural network

Run this from the repository root after Step 3. It reads the cleaned HKO table. The split is train through 2022, validation 2023, and test from 2024 onward. Each network has hidden layers of 64 and 32 units. Features are standardized on the training rows of that split. One network predicts the continuous maximum. Separate networks predict `P(maximum >= cutoff)` from 8°C through the highest observed degree, and those probabilities are made monotonic.

```bash
python "ISOM 3360/ann_models.py"
```

Results are saved under `ISOM 3360/RESULT/`:

```text
ISOM 3360/RESULT/ann_predictions.csv
ISOM 3360/RESULT/ann_metrics.csv
```

| Run | Test rows | RMSE (°C) | MAE (°C) |
|---|---:|---:|---:|
| Neural network, test from 2024 | 1,004 | 1.730 | 1.355 |
| Neural network, validation 2023 | 365 | 1.653 | 1.323 |

Cutoff Brier scores and log-loss are in `ann_metrics.csv`. This test window is the cleaned table, so it is shorter than the 1,058-day Gradient Boosting window. `ann_predictions.csv` includes `hko_forecast_c`. On the 992 test days with an evening-before forecast, the network has RMSE 1.709°C, MAE 1.339°C, and a 24.0% bracket hit rate. The HKO forecast on those same days has RMSE 1.190°C, MAE 0.938°C, and a 33.1% hit rate.

## k-means++

Run these from the repository root after Step 3. Both scripts read the cleaned HKO table, standardize the weather features, and leave out `date`, `year`, and the target.

```bash
python "ISOM 3360/kmeans_plus_plus.py"
python "ISOM 3360/kmeans_plus_plus_predict.py"
```

The first script clusters every day and chooses `k` from 2 through 8 by silhouette score. The second script predicts the daily maximum: each day is assigned to the nearest cluster, and the prediction is that cluster's mean training temperature. Cutoff probabilities are the share of training days in the cluster at or above each cutoff. When `--k` is omitted, `k` is chosen from 2 through 20 by the lowest 2023 RMSE.

Results are saved under `ISOM 3360/RESULT/kmeans/`:

```text
ISOM 3360/RESULT/kmeans/kmeans_assignments.csv
ISOM 3360/RESULT/kmeans/kmeans_cluster_summary.csv
ISOM 3360/RESULT/kmeans/kmeans_k_selection.csv
ISOM 3360/RESULT/kmeans/kmeans_predictions.csv
ISOM 3360/RESULT/kmeans/kmeans_metrics.csv
ISOM 3360/RESULT/kmeans/kmeans_prediction_clusters.csv
ISOM 3360/RESULT/kmeans/kmeans_prediction_k_selection.csv
```

| Run | Test rows | RMSE (°C) | MAE (°C) |
|---|---:|---:|---:|
| k-means++, 19 clusters, test from 2024 | 1,004 | 2.606 | 2.080 |
| k-means++, 19 clusters, validation 2023 | 365 | 2.404 | 1.941 |

Silhouette score selects 2 clusters on the full cleaned sample: 2,759 cooler days with mean maximum 21.9°C, and 3,358 warmer days with mean maximum 30.6°C. The prediction search selects 19 clusters. Pass `--k` to either script to fix the cluster count. `kmeans_predictions.csv` includes `hko_forecast_c`. On the same 992 test days, the 19-cluster forecast has RMSE 2.572°C, MAE 2.059°C, and a 14.2% bracket hit rate.
