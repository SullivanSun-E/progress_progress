"""Day-ahead Gradient Boosting for Hong Kong's daily maximum temperature.

Train 2010-2022, tune on 2023, and test from 2024-01-01 through 2026-11-23.
The default model uses the 22 Lasso-selected features. The tuned model uses all
weather features and chooses tree count from staged validation error.

The original suite scored the default model with the tuned model's residual
standard deviation. This script scores the default model with its own 2023
residual standard deviation and also records the suite-matched figure.
"""
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.pipeline import make_pipeline

import gb_common as C

OUT = os.path.join(C.RESULT, "daily")
CLEANED_22 = [
    "minT_lag1", "meanT_lag1", "minT_lag2", "cos_day", "maxT_ma3", "solar_lag1", "pres_lag2", "maxT_ma7",
    "evap_lag1", "sin_day", "maxT_change_1d", "pres_change_1d", "wind_speed_lag1", "rh_lag2", "wind_dir_cos_lag1",
    "rain_lag2", "rain_lag1", "year", "wind_dir_sin_lag1", "maxT_lag7", "rh_ma7", "pres_lag7",
]
GB_FIXED = dict(min_samples_leaf=3, max_features=0.7, subsample=0.8, random_state=42)


def gb_pipeline(**params):
    return make_pipeline(SimpleImputer(strategy="median"), GradientBoostingRegressor(**params))


def split_frame(frame):
    year = frame.date.dt.year
    train = frame[year <= 2022]
    validation = frame[year == 2023]
    test = frame[(frame.date >= "2024-01-01") & (frame.date <= C.TEST_END)]
    return train, validation, test


def staged_fit(train, validation, features, max_depth, learning_rate):
    """Fit 1,500 trees on the training years and keep the count with the lowest 2023 RMSE."""
    model = gb_pipeline(n_estimators=1500, max_depth=max_depth, learning_rate=learning_rate, **GB_FIXED)
    model.fit(train[features], train[C.TARGET])
    transformed = model[:-1].transform(validation[features])
    curve = [C.rmse(predicted, validation[C.TARGET]) for predicted in model[-1].staged_predict(transformed)]
    n_estimators = int(np.argmin(curve)) + 1
    chosen = gb_pipeline(n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate, **GB_FIXED)
    chosen.fit(train[features], train[C.TARGET])
    return chosen, n_estimators


def score_row(version, predicted, actual, sigma, suite_sigma, train_rmse, val_rmse, params):
    metrics = C.point_metrics(predicted, actual)
    metrics.update({
        "version": version,
        "bracket_logloss": C.gauss_bracket_logloss(predicted, sigma, actual),
        "suite_matched_bracket_logloss": C.gauss_bracket_logloss(predicted, suite_sigma, actual),
        "sigma": sigma,
        "train_rmse": train_rmse,
        "val_rmse": val_rmse,
        **params,
    })
    return metrics


def main():
    os.makedirs(OUT, exist_ok=True)
    frame = pd.read_csv(C.TRAINING_SET, parse_dates=["date"]).dropna(subset=[C.TARGET]).reset_index(drop=True)
    features = [column for column in frame.columns if column not in {"date", C.TARGET}]
    train, validation, test = split_frame(frame)
    train_validation = pd.concat([train, validation])
    print(
        f"train {len(train)} | val {len(validation)} | test {len(test)} "
        f"({test.date.min():%Y-%m-%d} .. {test.date.max():%Y-%m-%d}) | {len(features)} features"
    )

    default_params = dict(n_estimators=100, learning_rate=0.05, max_depth=2, **GB_FIXED)
    default_train = gb_pipeline(**default_params).fit(train[CLEANED_22], train[C.TARGET])
    default_val_pred = default_train.predict(validation[CLEANED_22])
    default_sigma = float(np.std(default_val_pred - validation[C.TARGET].to_numpy()))
    default_train_rmse = C.rmse(default_train.predict(train[CLEANED_22]), train[C.TARGET])
    default_val_rmse = C.rmse(default_val_pred, validation[C.TARGET])
    default_test_model = gb_pipeline(**default_params).fit(train_validation[CLEANED_22], train_validation[C.TARGET])

    tuning_rows = []
    best = None
    for max_depth in (2, 3, 4, 5):
        for learning_rate in (0.02, 0.05, 0.1):
            model, n_estimators = staged_fit(train, validation, features, max_depth, learning_rate)
            row = {
                "max_depth": max_depth,
                "learning_rate": learning_rate,
                "n_estimators": n_estimators,
                "train_rmse": C.rmse(model.predict(train[features]), train[C.TARGET]),
                "val_rmse": C.rmse(model.predict(validation[features]), validation[C.TARGET]),
                "chosen": False,
            }
            tuning_rows.append(row)
            print(f"  depth {max_depth} lr {learning_rate} trees {n_estimators} val {row['val_rmse']:.4f}")
            if best is None or row["val_rmse"] < best["val_rmse"]:
                best = {**row, "model": model}

    best["chosen"] = True
    for row in tuning_rows:
        row["chosen"] = row["n_estimators"] == best["n_estimators"] and row["max_depth"] == best["max_depth"] and row["learning_rate"] == best["learning_rate"]
    tuned_params = dict(
        n_estimators=best["n_estimators"],
        learning_rate=best["learning_rate"],
        max_depth=best["max_depth"],
        **GB_FIXED,
    )
    tuned_val_pred = best["model"].predict(validation[features])
    tuned_sigma = float(np.std(tuned_val_pred - validation[C.TARGET].to_numpy()))
    tuned_test_model = gb_pipeline(**tuned_params).fit(train_validation[features], train_validation[C.TARGET])

    validation_out = pd.DataFrame({
        "date": validation.date.values,
        "split": "validation",
        "actual": validation[C.TARGET].values,
        "pred_default": default_val_pred,
        "pred_tuned": tuned_val_pred,
    })
    test_out = pd.DataFrame({
        "date": test.date.values,
        "split": "test",
        "actual": test[C.TARGET].values,
        "pred_default": default_test_model.predict(test[CLEANED_22]),
        "pred_tuned": tuned_test_model.predict(test[features]),
    })
    predictions = pd.concat([validation_out, test_out], ignore_index=True)

    test_default = test_out.pred_default.to_numpy()
    test_tuned = test_out.pred_tuned.to_numpy()
    test_actual = test_out.actual.to_numpy()
    metrics = pd.DataFrame([
        score_row("default", test_default, test_actual, default_sigma, tuned_sigma, default_train_rmse, default_val_rmse,
                  {"max_depth": 2, "learning_rate": 0.05, "n_estimators": 100, "n_features": len(CLEANED_22)}),
        score_row("tuned", test_tuned, test_actual, tuned_sigma, tuned_sigma, best["train_rmse"], best["val_rmse"],
                  {"max_depth": best["max_depth"], "learning_rate": best["learning_rate"],
                   "n_estimators": best["n_estimators"], "n_features": len(features)}),
    ])
    settings = pd.DataFrame([
        {"version": "default", "sigma": default_sigma, "features": "CLEANED_22", **{k: metrics.loc[0, k] for k in ("max_depth", "learning_rate", "n_estimators")}},
        {"version": "tuned", "sigma": tuned_sigma, "features": "all", "max_depth": best["max_depth"],
         "learning_rate": best["learning_rate"], "n_estimators": best["n_estimators"],
         "min_samples_leaf": 3, "max_features": 0.7, "subsample": 0.8},
    ])
    importance = permutation_importance(
        best["model"], validation[features], validation[C.TARGET],
        scoring="neg_root_mean_squared_error", n_repeats=5, random_state=0, n_jobs=1,
    )
    importance_frame = pd.DataFrame({
        "feature": features,
        "permutation_importance": importance.importances_mean,
    }).sort_values("permutation_importance", ascending=False)

    predictions.to_csv(os.path.join(OUT, "gb_daily_predictions.csv"), index=False)
    metrics.to_csv(os.path.join(OUT, "gb_daily_metrics.csv"), index=False)
    pd.DataFrame(tuning_rows).to_csv(os.path.join(OUT, "gb_daily_tuning_log.csv"), index=False)
    settings.to_csv(os.path.join(OUT, "gb_daily_settings.csv"), index=False)
    importance_frame.to_csv(os.path.join(OUT, "gb_daily_importance.csv"), index=False)
    print(metrics[["version", "RMSE", "MAE", "bracket_hit", "bracket_logloss", "suite_matched_bracket_logloss", "val_rmse"]].round(4).to_string(index=False))
    print("saved", OUT)


if __name__ == "__main__":
    main()
