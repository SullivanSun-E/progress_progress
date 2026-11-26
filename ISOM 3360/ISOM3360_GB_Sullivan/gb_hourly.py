"""Within-day Gradient Boosting for the remaining rise in the daily maximum.

At hour h the running maximum r is known. The target is
d = clip(floor(final max) - floor(r), 0, 8).
Train through 2026-06-30, validate on July-August 2026, and test from 2026-09-01.

The day-ahead prior that produces prior_mu is an input feature. It is fit on
2010-2019 with the same settings the hourly suite used, and it is not reported
as a separate model.
"""
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

import gb_common as C
import xgb_features as F

OUT = os.path.join(C.RESULT, "hourly")
K = F.CAP + 1


def require_inputs():
    missing = [path for path in (C.HOURLY_FRAME, C.DAILY_TABLE) if not os.path.exists(path)]
    if missing:
        joined = "\n".join(missing)
        raise FileNotFoundError(
            "Hourly Gradient Boosting needs the shared hourly tables below. "
            "They are not built by this script.\n" + joined
        )


def build_frame():
    from xgboost import XGBRegressor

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
    assembled = F.assemble(hourly, F.yesterday_features(daily), prior_mu)
    assembled = assembled.dropna(subset=["temp", "rmax", "final_max"])
    assembled["d_raw"] = np.floor(assembled.final_max) - np.floor(assembled.rmax)
    assembled = assembled[assembled.d_raw >= 0].copy()
    assembled["y"] = assembled.d_raw.clip(upper=F.CAP).astype(int)
    return assembled


def full_proba(model, features):
    probabilities = np.zeros((len(features), K))
    probabilities[:, model.classes_] = model.predict_proba(features)
    return probabilities


def staged_logloss(model, validation):
    curve = []
    for probabilities in model.staged_predict_proba(validation[F.HOURLY_FEATURES]):
        full = np.zeros((len(validation), K))
        full[:, model.classes_] = probabilities
        curve.append(C.mlogloss(full, validation.y.to_numpy()))
    return curve


def main():
    require_inputs()
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(C.OUTPUTS, exist_ok=True)
    frame = build_frame()
    train = frame[frame.date <= "2026-06-30"]
    validation = frame[(frame.date > "2026-06-30") & (frame.date < "2026-09-01")]
    test = frame[frame.date >= "2026-09-01"].reset_index(drop=True)
    train_validation = pd.concat([train, validation])
    print(f"train {train.date.nunique()} days / {len(train)} rows | val {validation.date.nunique()} | test {test.date.nunique()} days / {len(test)} rows")

    default = HistGradientBoostingClassifier(
        max_iter=100, learning_rate=0.05, max_depth=2, random_state=42, early_stopping=False,
    )
    default.fit(train[F.HOURLY_FEATURES], train.y)
    default_val = C.mlogloss(full_proba(default, validation[F.HOURLY_FEATURES]), validation.y.to_numpy())
    default_test_model = HistGradientBoostingClassifier(
        max_iter=100, learning_rate=0.05, max_depth=2, random_state=42, early_stopping=False,
    ).fit(train_validation[F.HOURLY_FEATURES], train_validation.y)
    default_test = full_proba(default_test_model, test[F.HOURLY_FEATURES])

    tuning_rows = [{
        "version": "default",
        "learning_rate": 0.05,
        "max_depth": 2,
        "min_samples_leaf": np.nan,
        "max_iter": 100,
        "val_logloss": default_val,
        "chosen": False,
    }]
    best = None
    for learning_rate in (0.05, 0.1):
        for max_depth in (3, 5):
            for min_samples_leaf in (20, 100):
                model = HistGradientBoostingClassifier(
                    max_iter=800, learning_rate=learning_rate, max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf, random_state=42, early_stopping=False,
                ).fit(train[F.HOURLY_FEATURES], train.y)
                curve = staged_logloss(model, validation)
                max_iter = int(np.argmin(curve)) + 1
                loss = float(curve[max_iter - 1])
                row = {
                    "version": "tuning",
                    "learning_rate": learning_rate,
                    "max_depth": max_depth,
                    "min_samples_leaf": min_samples_leaf,
                    "max_iter": max_iter,
                    "val_logloss": loss,
                    "chosen": False,
                }
                tuning_rows.append(row)
                print(f"  lr {learning_rate} depth {max_depth} leaf {min_samples_leaf} iter {max_iter} val {loss:.4f}")
                if best is None or loss < best["val_logloss"]:
                    best = row
    for row in tuning_rows:
        row["chosen"] = row is best or (
            row["version"] == "tuning"
            and row["learning_rate"] == best["learning_rate"]
            and row["max_depth"] == best["max_depth"]
            and row["min_samples_leaf"] == best["min_samples_leaf"]
            and row["max_iter"] == best["max_iter"]
        )
    tuned_model = HistGradientBoostingClassifier(
        max_iter=best["max_iter"],
        learning_rate=best["learning_rate"],
        max_depth=best["max_depth"],
        min_samples_leaf=best["min_samples_leaf"],
        random_state=42,
        early_stopping=False,
    ).fit(train_validation[F.HOURLY_FEATURES], train_validation.y)
    tuned_test = full_proba(tuned_model, test[F.HOURLY_FEATURES])

    def predicted_max(probabilities):
        return np.floor(test.rmax.to_numpy()) + (probabilities * np.arange(K)).sum(1) + 0.5

    labels = test.y.to_numpy()
    metrics = pd.DataFrame([
        {
            "version": "default",
            "val_logloss": default_val,
            "test_logloss": C.mlogloss(default_test, labels),
            **C.point_metrics(predicted_max(default_test), test.final_max),
            "learning_rate": 0.05,
            "max_depth": 2,
            "min_samples_leaf": np.nan,
            "max_iter": 100,
        },
        {
            "version": "tuned",
            "val_logloss": best["val_logloss"],
            "test_logloss": C.mlogloss(tuned_test, labels),
            **C.point_metrics(predicted_max(tuned_test), test.final_max),
            "learning_rate": best["learning_rate"],
            "max_depth": best["max_depth"],
            "min_samples_leaf": best["min_samples_leaf"],
            "max_iter": best["max_iter"],
        },
    ])

    markets = C.load_markets()
    bracket_rows = []
    for index, row in test.iterrows():
        day_markets = markets[markets.obs_date == row.date]
        if day_markets.empty:
            continue
        for bracket, probability in F.bracket_probs(
            tuned_test[index], row.rmax, day_markets[["bracket", "lo", "hi"]]
        ).items():
            bracket_rows.append({
                "date": row.date,
                "hour": int(row.hour),
                "time_hkt": row.time,
                "bracket": bracket,
                "model_p": float(probability),
            })

    export_rows = []
    for version, probabilities in (("default", default_test), ("tuned", tuned_test)):
        piece = test[["date", "hour", "time", "rmax", "final_max"]].copy()
        piece = piece.rename(columns={"time": "time_hkt"})
        piece["version"] = version
        for class_id in range(K):
            piece[f"p_d{class_id}"] = probabilities[:, class_id]
        export_rows.append(piece)

    point = test[["date", "hour", "time", "rmax", "final_max"]].rename(columns={"time": "time_hkt"})
    point["pred_default"] = predicted_max(default_test)
    point["pred_tuned"] = predicted_max(tuned_test)
    point.to_csv(os.path.join(OUT, "gb_hourly_predictions.csv"), index=False)
    pd.DataFrame(bracket_rows).to_csv(os.path.join(OUT, "gb_hourly_bracket_probs.csv"), index=False)
    metrics.to_csv(os.path.join(OUT, "gb_hourly_metrics.csv"), index=False)
    pd.DataFrame(tuning_rows).to_csv(os.path.join(OUT, "gb_hourly_tuning_log.csv"), index=False)
    pd.concat(export_rows, ignore_index=True).to_csv(os.path.join(C.OUTPUTS, "hourly_probs.csv"), index=False)
    print(metrics[["version", "val_logloss", "test_logloss", "RMSE", "MAE"]].round(4).to_string(index=False))
    print("saved", OUT)


if __name__ == "__main__":
    main()
