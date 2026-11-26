"""Day-ahead XGBoost for Hong Kong's daily maximum temperature.

Train 2010-2022, tune on 2023, and test from 2024-01-01 through 2026-11-23.
The default model is 400 trees, learning rate 0.05, depth 4, on every weather feature.
The tuned model searches depth, learning rate, and minimum child weight, and stops
adding trees when the 2023 validation error stops falling.

Bracket log-loss for the default model uses that model's own 2023 residual standard
deviation. The suite-matched figure, which reused the tuned standard deviation, is saved beside it.
"""
import os
from itertools import product

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.pipeline import make_pipeline
from xgboost import XGBRegressor

import xgb_common as C

OUT = os.path.join(C.RESULT, "daily")
FIXED = dict(subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=2)


def regressor(n_estimators, max_depth, learning_rate, min_child_weight, early_stopping_rounds=None):
    model = XGBRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        min_child_weight=min_child_weight,
        early_stopping_rounds=early_stopping_rounds,
        **FIXED,
    )
    return make_pipeline(SimpleImputer(strategy="median"), model)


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


def bracket_table(predictions, column, sigma, markets):
    rows = []
    indexed = predictions.set_index("date")
    for date, group in markets[markets.obs_date.isin(indexed.index)].groupby("obs_date"):
        probability = C.gauss_bracket_probs(indexed.loc[date, column], sigma, group.lo.to_numpy(), group.hi.to_numpy())
        total = probability.sum()
        if total > 0:
            probability = probability / total
        for bracket, value in zip(group.bracket, probability):
            rows.append({"date": date, "bracket": bracket, "model_p": float(value)})
    return pd.DataFrame(rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(C.OUTPUTS, exist_ok=True)
    frame = pd.read_csv(C.TRAINING_SET, parse_dates=["date"]).dropna(subset=[C.TARGET]).reset_index(drop=True)
    features = [column for column in frame.columns if column not in {"date", C.TARGET}]
    year = frame.date.dt.year
    train = frame[year <= 2022]
    validation = frame[year == 2023]
    test = frame[(frame.date >= "2024-01-01") & (frame.date <= C.TEST_END)]
    train_validation = pd.concat([train, validation])
    print(f"train {len(train)} | val {len(validation)} | test {len(test)} | {len(features)} features")

    default_spec = dict(n_estimators=400, max_depth=4, learning_rate=0.05, min_child_weight=5)
    default_train = regressor(**default_spec).fit(train[features], train[C.TARGET])
    default_val_pred = default_train.predict(validation[features])
    default_sigma = float((default_val_pred - validation[C.TARGET].to_numpy()).std())
    default_train_rmse = C.rmse(default_train.predict(train[features]), train[C.TARGET])
    default_val_rmse = C.rmse(default_val_pred, validation[C.TARGET])
    default_test = regressor(**default_spec).fit(train_validation[features], train_validation[C.TARGET])

    imputer = SimpleImputer(strategy="median").fit(train[features])
    train_x = imputer.transform(train[features])
    validation_x = imputer.transform(validation[features])
    tuning_rows = []
    best = None
    for max_depth, learning_rate, min_child_weight in product([2, 3, 4, 6], [0.03, 0.1], [1, 5, 20]):
        search = XGBRegressor(
            n_estimators=3000, max_depth=max_depth, learning_rate=learning_rate,
            min_child_weight=min_child_weight, early_stopping_rounds=100, **FIXED,
        )
        search.fit(
            train_x, train[C.TARGET],
            eval_set=[(validation_x, validation[C.TARGET])],
            verbose=False,
        )
        n_estimators = int(search.best_iteration) + 1
        spec = dict(n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate, min_child_weight=min_child_weight)
        model = regressor(**spec).fit(train[features], train[C.TARGET])
        row = {
            **spec,
            "train_rmse": C.rmse(model.predict(train[features]), train[C.TARGET]),
            "val_rmse": C.rmse(model.predict(validation[features]), validation[C.TARGET]),
            "chosen": False,
        }
        tuning_rows.append(row)
        print(f"  depth {max_depth} lr {learning_rate} child {min_child_weight} trees {n_estimators} val {row['val_rmse']:.4f}")
        if best is None or row["val_rmse"] < best["val_rmse"]:
            best = {**row, "model": model}
    for row in tuning_rows:
        row["chosen"] = (
            row["n_estimators"] == best["n_estimators"]
            and row["max_depth"] == best["max_depth"]
            and row["learning_rate"] == best["learning_rate"]
            and row["min_child_weight"] == best["min_child_weight"]
        )

    tuned_spec = dict(
        n_estimators=best["n_estimators"], max_depth=best["max_depth"],
        learning_rate=best["learning_rate"], min_child_weight=best["min_child_weight"],
    )
    tuned_val_pred = best["model"].predict(validation[features])
    tuned_sigma = float((tuned_val_pred - validation[C.TARGET].to_numpy()).std())
    tuned_test = regressor(**tuned_spec).fit(train_validation[features], train_validation[C.TARGET])

    validation_out = pd.DataFrame({
        "date": validation.date.values, "split": "validation", "actual": validation[C.TARGET].values,
        "pred_default": default_val_pred, "pred_tuned": tuned_val_pred,
    })
    test_out = pd.DataFrame({
        "date": test.date.values, "split": "test", "actual": test[C.TARGET].values,
        "pred_default": default_test.predict(test[features]),
        "pred_tuned": tuned_test.predict(test[features]),
    })
    predictions = pd.concat([validation_out, test_out], ignore_index=True)
    metrics = pd.DataFrame([
        score_row("default", test_out.pred_default, test_out.actual, default_sigma, tuned_sigma,
                  default_train_rmse, default_val_rmse, default_spec),
        score_row("tuned", test_out.pred_tuned, test_out.actual, tuned_sigma, tuned_sigma,
                  best["train_rmse"], best["val_rmse"], tuned_spec),
    ])
    settings = pd.DataFrame([
        {"version": "default", "sigma": default_sigma, **default_spec},
        {"version": "tuned", "sigma": tuned_sigma, **tuned_spec},
    ])
    importance = permutation_importance(
        best["model"], validation[features], validation[C.TARGET],
        scoring="neg_root_mean_squared_error", n_repeats=5, random_state=0, n_jobs=1,
    )
    importance_frame = pd.DataFrame({
        "feature": features,
        "permutation_importance": importance.importances_mean,
    }).sort_values("permutation_importance", ascending=False)

    export = predictions.copy()
    export["pred_upgraded"] = pd.NA
    markets = C.load_markets()
    brackets = bracket_table(test_out, "pred_tuned", tuned_sigma, markets)

    predictions.to_csv(os.path.join(OUT, "xgb_daily_predictions.csv"), index=False)
    metrics.to_csv(os.path.join(OUT, "xgb_daily_metrics.csv"), index=False)
    pd.DataFrame(tuning_rows).to_csv(os.path.join(OUT, "xgb_daily_tuning_log.csv"), index=False)
    settings.to_csv(os.path.join(OUT, "xgb_daily_settings.csv"), index=False)
    importance_frame.to_csv(os.path.join(OUT, "xgb_daily_importance.csv"), index=False)
    export[["date", "split", "actual", "pred_default", "pred_tuned", "pred_upgraded"]].to_csv(
        os.path.join(C.OUTPUTS, "daily_preds.csv"), index=False
    )
    brackets.to_csv(os.path.join(C.OUTPUTS, "daily_bracket_probs.csv"), index=False)
    print(metrics[["version", "RMSE", "MAE", "bracket_hit", "bracket_logloss", "suite_matched_bracket_logloss", "val_rmse"]].round(4).to_string(index=False))
    print("saved", OUT)


if __name__ == "__main__":
    main()
