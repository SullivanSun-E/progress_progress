"""Within-day XGBoost for the remaining rise in the daily maximum.

A day-ahead prior, trained on 2010-2019, is one input. At hour h the model predicts
d = clip(floor(final max) - floor(running max), 0, 8).
Train through 2026-06-30, validate on July-August 2026, and test from 2026-09-01.
"""
import json
import os

import numpy as np
import pandas as pd
from xgboost import XGBClassifier, XGBRegressor

import xgb_common as C
import xgb_features as F

OUT = os.path.join(C.RESULT, "hourly")
K = F.CAP + 1


def require_inputs():
    missing = [path for path in (C.HOURLY_FRAME, C.DAILY_TABLE) if not os.path.exists(path)]
    if missing:
        raise FileNotFoundError(
            "Hourly XGBoost needs these tables, and this script does not download them:\n" + "\n".join(missing)
        )


def mlogloss(probabilities, labels):
    return C.mlogloss(probabilities, labels)


def mbrier(probabilities, labels):
    one_hot = np.zeros_like(probabilities)
    one_hot[np.arange(len(labels)), labels] = 1
    return float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))


def fit_classifier(frame, params, n_trees, eval_frame=None):
    features = frame[F.HOURLY_FEATURES]
    labels = frame.y.to_numpy()
    weights = np.ones(len(frame))
    missing = sorted(set(range(K)) - set(labels))
    if missing:
        features = pd.concat([features, features.iloc[[0] * len(missing)]])
        labels = np.r_[labels, missing]
        weights = np.r_[weights, [1e-6] * len(missing)]
    model = XGBClassifier(
        objective="multi:softprob", num_class=K, n_estimators=n_trees, tree_method="hist",
        eval_metric="mlogloss", subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=4, **params,
    )
    if eval_frame is not None:
        model.set_params(early_stopping_rounds=50)
        model.fit(features, labels, sample_weight=weights, eval_set=[(eval_frame[F.HOURLY_FEATURES], eval_frame.y)], verbose=False)
    else:
        model.fit(features, labels, sample_weight=weights, verbose=False)
    return model


def main():
    require_inputs()
    os.makedirs(os.path.join(OUT, "model"), exist_ok=True)
    os.makedirs(C.OUTPUTS, exist_ok=True)
    hourly = pd.read_csv(C.HOURLY_FRAME, index_col=0, parse_dates=[0])
    hourly["date"] = pd.to_datetime(hourly["date"])
    daily = pd.read_csv(C.DAILY_TABLE, index_col=0, parse_dates=[0])
    daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max()))

    prior_inputs = F.prior_features(daily)
    history = prior_inputs.index[(prior_inputs.index.year >= 2010) & (prior_inputs.index <= "2019-12-31")]
    complete = prior_inputs.loc[history].notna().all(axis=1) & daily.loc[history, "max_temp_c"].notna()
    prior = XGBRegressor(
        n_estimators=400, learning_rate=0.05, max_depth=4, subsample=0.8,
        colsample_bytree=0.8, min_child_weight=5, random_state=42, n_jobs=4,
    )
    prior.fit(prior_inputs.loc[history][complete], daily.loc[history, "max_temp_c"][complete])
    prior_mu = pd.Series(prior.predict(prior_inputs), index=prior_inputs.index)

    frame = F.assemble(hourly, F.yesterday_features(daily), prior_mu).dropna(subset=["temp", "rmax", "final_max"])
    frame["d_raw"] = np.floor(frame.final_max) - np.floor(frame.rmax)
    frame = frame[frame.d_raw >= 0].copy()
    frame["y"] = frame.d_raw.clip(upper=F.CAP).astype(int)
    train = frame[frame.date <= "2026-06-30"]
    validation = frame[(frame.date > "2026-06-30") & (frame.date < "2026-09-01")]
    test = frame[frame.date >= "2026-09-01"].reset_index(drop=True)
    train_validation = pd.concat([train, validation])
    print(f"train {train.date.nunique()} days | val {validation.date.nunique()} | test {test.date.nunique()}")

    tuning_rows = []
    for max_depth, learning_rate, min_child_weight in ((3, 0.1, 10), (5, 0.1, 10), (7, 0.1, 10)):
        params = dict(max_depth=max_depth, learning_rate=learning_rate, min_child_weight=min_child_weight, reg_lambda=1.0)
        model = fit_classifier(train, params, 1500, eval_frame=validation)
        probabilities = model.predict_proba(validation[F.HOURLY_FEATURES])
        tuning_rows.append({
            **params,
            "best_trees": int(model.best_iteration) + 1,
            "val_logloss": mlogloss(probabilities, validation.y.to_numpy()),
        })
        print(f"  depth {max_depth} trees {tuning_rows[-1]['best_trees']} val {tuning_rows[-1]['val_logloss']:.4f}")
    tuning = pd.DataFrame(tuning_rows).sort_values("val_logloss")
    best = tuning.iloc[0]
    params = dict(
        max_depth=int(best.max_depth), learning_rate=float(best.learning_rate),
        min_child_weight=float(best.min_child_weight), reg_lambda=1.0,
    )
    model = fit_classifier(train_validation, params, int(best.best_trees))
    probabilities = model.predict_proba(test[F.HOURLY_FEATURES])
    labels = test.y.to_numpy()
    counts = pd.crosstab(train_validation.hour, train_validation.y).reindex(index=range(24), columns=range(K), fill_value=0) + 0.5
    baseline = (counts.T / counts.sum(axis=1)).T.loc[test.hour].to_numpy()
    test = test.copy()
    test["pred_final_max"] = np.floor(test.rmax) + (probabilities * np.arange(K)).sum(1) + 0.5

    metrics = [
        ("test_2026-09_onward", "log_loss", "hourly_bracket_d", mlogloss(probabilities, labels)),
        ("test_2026-09_onward", "brier_score", "hourly_bracket_d", mbrier(probabilities, labels)),
        ("test_2026-09_onward", "log_loss", "baseline_per_hour", mlogloss(baseline, labels)),
        ("test_2026-09_onward", "temperature_rmse", "hourly_predicted_final_max",
         float(np.sqrt(np.mean((test.pred_final_max - test.final_max) ** 2)))),
        ("validation_2026-07_08", "log_loss", "hourly_bracket_d", float(best.val_logloss)),
    ]
    markets = C.load_markets()
    prediction_rows = []
    for index, row in test.iterrows():
        day_markets = markets[markets.obs_date == row.date]
        if day_markets.empty:
            continue
        for bracket, probability in F.bracket_probs(probabilities[index], row.rmax, day_markets[["bracket", "lo", "hi"]]).items():
            prediction_rows.append({
                "date": row.date, "hour": int(row.hour), "time_hkt": row.time, "temp_now": row.temp,
                "running_max": row.rmax, "bracket": bracket, "model_p": float(probability), "actual_max": row.final_max,
            })

    export = test[["date", "hour", "time", "rmax", "final_max"]].rename(columns={"time": "time_hkt"})
    export["version"] = "tuned"
    for class_id in range(K):
        export[f"p_d{class_id}"] = probabilities[:, class_id]

    pd.DataFrame(metrics, columns=["split", "metric", "target", "value"]).to_csv(os.path.join(OUT, "xgb_hourly_metrics.csv"), index=False)
    tuning.to_csv(os.path.join(OUT, "xgb_hourly_tuning_log.csv"), index=False)
    pd.DataFrame(prediction_rows).to_csv(os.path.join(OUT, "xgb_predictions.csv"), index=False)
    test[["date", "hour", "temp", "rmax", "prior_mu", "pred_final_max", "final_max"]].to_csv(
        os.path.join(OUT, "xgb_hourly_temperature.csv"), index=False
    )
    gain = pd.Series(model.get_booster().get_score(importance_type="gain")).reindex(F.HOURLY_FEATURES).fillna(0)
    gain.sort_values(ascending=False).rename("gain").rename_axis("feature").to_csv(os.path.join(OUT, "xgb_feature_importance.csv"))
    export.to_csv(os.path.join(C.OUTPUTS, "hourly_probs.csv"), index=False)
    prior.save_model(os.path.join(OUT, "model", "prior_xgb.json"))
    model.save_model(os.path.join(OUT, "model", "intraday_xgb.json"))
    with open(os.path.join(OUT, "model", "model_meta.json"), "w") as handle:
        json.dump({"params": params, "trees": int(best.best_trees), "val_logloss": float(best.val_logloss)}, handle, indent=1)
    print(f"test log-loss {mlogloss(probabilities, labels):.4f} | RMSE {metrics[3][3]:.4f}")
    print("saved", OUT)


if __name__ == "__main__":
    main()
