"""Seven quantile Gradient Boosting models, then a spread calibration on 2023.

Hyperparameters come from RESULT/daily/gb_daily_settings.csv. Quantile rows are
sorted so a higher percentile cannot fall below a lower one. The piecewise-linear
CDF uses Normal tails. The spread multiplier is chosen on 2023 bracket log-loss.
"""
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

import gb_common as C

OUT = os.path.join(C.RESULT, "quantile")
DAILY = os.path.join(C.RESULT, "daily")


def fit_quantiles(train, predict, features, params):
    columns = np.zeros((len(predict), len(C.QS)))
    for index, quantile in enumerate(C.QS):
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            GradientBoostingRegressor(loss="quantile", alpha=quantile, **params),
        )
        model.fit(train[features], train[C.TARGET])
        columns[:, index] = model.predict(predict[features])
        print(f"  quantile {quantile:.2f} on {len(predict)} rows")
    columns.sort(axis=1)
    return columns


def apply_spread(quantiles, spread):
    median = quantiles[:, [3]]
    return median + spread * (quantiles - median)


def bracket_logloss(quantiles, actual):
    actual = np.asarray(actual, float)
    bracket = np.floor(actual)
    probability = C.quantile_cdf(quantiles, bracket + 1) - C.quantile_cdf(quantiles, bracket)
    return float(-np.mean(np.log(np.clip(probability, 1e-6, 1))))


def coverage_row(version, val_loss, test_loss, cover_80, cover_90, width_80):
    return {
        "version": version,
        "val_bracket_logloss": val_loss,
        "test_bracket_logloss": test_loss,
        "cover_80": cover_80,
        "cover_90": cover_90,
        "avg_80_width": width_80,
    }


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(C.OUTPUTS, exist_ok=True)
    settings = pd.read_csv(os.path.join(DAILY, "gb_daily_settings.csv"))
    tuned = settings[settings.version == "tuned"].iloc[0]
    params = dict(
        max_depth=int(tuned.max_depth),
        learning_rate=float(tuned.learning_rate),
        n_estimators=int(tuned.n_estimators),
        min_samples_leaf=3,
        max_features=0.7,
        subsample=0.8,
        random_state=42,
    )
    tuned_sigma = float(tuned.sigma)
    print("quantile hyperparameters", params)

    frame = pd.read_csv(C.TRAINING_SET, parse_dates=["date"]).dropna(subset=[C.TARGET]).reset_index(drop=True)
    features = [column for column in frame.columns if column not in {"date", C.TARGET}]
    year = frame.date.dt.year
    train = frame[year <= 2022]
    validation = frame[year == 2023]
    test = frame[(frame.date >= "2024-01-01") & (frame.date <= C.TEST_END)]
    train_validation = pd.concat([train, validation])
    daily = pd.read_csv(os.path.join(DAILY, "gb_daily_predictions.csv"), parse_dates=["date"])

    print("fitting validation quantiles")
    val_raw = fit_quantiles(train, validation, features, params)
    print("fitting test quantiles")
    test_raw = fit_quantiles(train_validation, test, features, params)

    spread_rows = []
    for spread in np.round(np.arange(0.80, 2.001, 0.05), 2):
        widened = apply_spread(val_raw, spread)
        loss = bracket_logloss(widened, validation[C.TARGET].to_numpy())
        spread_rows.append({"spread_factor": float(spread), "val_bracket_logloss": loss})
    calibration = pd.DataFrame(spread_rows)
    best_spread = float(calibration.loc[calibration.val_bracket_logloss.idxmin(), "spread_factor"])
    print("spread factor", best_spread)
    val_cal = apply_spread(val_raw, best_spread)
    test_cal = apply_spread(test_raw, best_spread)

    val_daily = daily[daily.split == "validation"]
    test_daily = daily[daily.split == "test"]
    normal_val_loss = C.gauss_bracket_logloss(val_daily.pred_tuned, tuned_sigma, val_daily.actual)
    normal_test_loss = C.gauss_bracket_logloss(test_daily.pred_tuned, tuned_sigma, test_daily.actual)
    test_actual = test[C.TARGET].to_numpy()
    comparison = pd.DataFrame([
        coverage_row(
            "Tuned GB + Normal spread",
            normal_val_loss,
            normal_test_loss,
            float(np.mean(np.abs(test_actual - test_daily.pred_tuned.to_numpy()) <= 1.2816 * tuned_sigma)),
            float(np.mean(np.abs(test_actual - test_daily.pred_tuned.to_numpy()) <= 1.645 * tuned_sigma)),
            2 * 1.2816 * tuned_sigma,
        ),
        coverage_row(
            "Quantile GB, raw",
            bracket_logloss(val_raw, validation[C.TARGET].to_numpy()),
            bracket_logloss(test_raw, test_actual),
            float(np.mean((test_actual >= test_raw[:, 1]) & (test_actual <= test_raw[:, 5]))),
            float(np.mean((test_actual >= test_raw[:, 0]) & (test_actual <= test_raw[:, 6]))),
            float(np.mean(test_raw[:, 5] - test_raw[:, 1])),
        ),
        coverage_row(
            f"Quantile GB, spread-calibrated on 2023 (x{best_spread})",
            bracket_logloss(val_cal, validation[C.TARGET].to_numpy()),
            bracket_logloss(test_cal, test_actual),
            float(np.mean((test_actual >= test_cal[:, 1]) & (test_actual <= test_cal[:, 5]))),
            float(np.mean((test_actual >= test_cal[:, 0]) & (test_actual <= test_cal[:, 6]))),
            float(np.mean(test_cal[:, 5] - test_cal[:, 1])),
        ),
    ])

    names = [f"q{int(quantile * 100):02d}" for quantile in C.QS]
    pieces = []
    for split, dates, actual, quantiles in (
        ("validation", validation.date, validation[C.TARGET], val_cal),
        ("test", test.date, test[C.TARGET], test_cal),
    ):
        piece = pd.DataFrame(quantiles, columns=names)
        piece.insert(0, "actual", actual.to_numpy())
        piece.insert(0, "split", split)
        piece.insert(0, "date", dates.to_numpy())
        pieces.append(piece)
    predictions = pd.concat(pieces, ignore_index=True)

    reliability_rows = []
    for bracket in range(10, 38):
        hit = (np.floor(test_actual) == bracket).astype(int)
        reliability_rows.append(pd.DataFrame({
            "normal": C.gauss_bracket_probs(test_daily.pred_tuned.to_numpy(), tuned_sigma, bracket, bracket + 1),
            "quantile": C.quantile_cdf(test_cal, bracket + 1) - C.quantile_cdf(test_cal, bracket),
            "hit": hit,
        }))
    reliability = pd.concat(reliability_rows, ignore_index=True)
    bins = [0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0001]
    tables = []
    for name in ("normal", "quantile"):
        grouped = reliability.groupby(pd.cut(reliability[name], bins, right=False), observed=True)
        table = pd.DataFrame({
            "model": name,
            "predicted": grouped[name].mean(),
            "actual_freq": grouped.hit.mean(),
            "n": grouped.size(),
        }).reset_index(names="bin")
        tables.append(table)
    reliability_table = pd.concat(tables, ignore_index=True)
    reliability_table["bin"] = reliability_table["bin"].astype(str)

    upgraded = pd.concat([
        pd.DataFrame({"date": validation.date.values, "split": "validation", "pred_upgraded": val_cal[:, 3]}),
        pd.DataFrame({"date": test.date.values, "split": "test", "pred_upgraded": test_cal[:, 3]}),
    ])
    export = daily.merge(upgraded, on=["date", "split"], how="left")
    export = export[["date", "split", "actual", "pred_default", "pred_tuned", "pred_upgraded"]]

    markets = C.load_markets()
    test_quantiles = predictions[predictions.split == "test"].reset_index(drop=True)
    by_date = {pd.Timestamp(row.date): index for index, row in test_quantiles.iterrows()}
    bracket_rows = []
    for date, group in markets.groupby("obs_date"):
        index = by_date.get(pd.Timestamp(date))
        if index is None:
            continue
        matrix = test_cal[[index]]
        lows = group.lo.clip(-60, 60).to_numpy()
        highs = group.hi.clip(-60, 60).to_numpy()
        probability = np.array([
            C.quantile_cdf(matrix, high)[0] - C.quantile_cdf(matrix, low)[0]
            for low, high in zip(lows, highs)
        ])
        total = probability.sum()
        if total > 0:
            probability = probability / total
        for bracket, value in zip(group.bracket, probability):
            bracket_rows.append({"date": pd.Timestamp(date), "bracket": bracket, "model_p": float(value)})

    predictions.to_csv(os.path.join(OUT, "gb_quantile_predictions.csv"), index=False)
    calibration.to_csv(os.path.join(OUT, "gb_spread_calibration.csv"), index=False)
    comparison.to_csv(os.path.join(OUT, "gb_quantile_vs_normal.csv"), index=False)
    reliability_table.to_csv(os.path.join(OUT, "gb_reliability.csv"), index=False)
    export.to_csv(os.path.join(C.OUTPUTS, "daily_preds.csv"), index=False)
    pd.DataFrame(bracket_rows).to_csv(os.path.join(C.OUTPUTS, "daily_bracket_probs.csv"), index=False)
    print(comparison.round(4).to_string(index=False))
    print("saved", OUT)


if __name__ == "__main__":
    main()
