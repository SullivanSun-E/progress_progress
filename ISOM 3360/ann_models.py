"""Train neural network temperature and 1-degree cutoff models.

The split, cutoff grid, and saved prediction columns match random_forest_models.py.
Features are standardized on the training rows of each split. The network predicts
the continuous daily maximum and a separate probability for each temperature cutoff.
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, mean_absolute_error, mean_squared_error
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
HKO_CLEANED = os.path.join(SCRIPT_DIR, "Storage", "HKO", "cleaned")
MODEL_OUTPUT = os.path.join(SCRIPT_DIR, "RESULT")

RANDOM_STATE = 42
VALIDATION_YEAR = 2023
TEST_START_YEAR = 2024
HIDDEN_LAYERS = (64, 32)
MAX_ITER = 400


def positive_probability(model, features):
    if model is None:
        return np.zeros(len(features))
    probabilities = model.predict_proba(features)
    if 1 not in model.classes_:
        return np.zeros(len(features))
    return probabilities[:, list(model.classes_).index(1)]


def make_regressor():
    return MLPRegressor(
        hidden_layer_sizes=HIDDEN_LAYERS,
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=64,
        learning_rate_init=1e-3,
        max_iter=MAX_ITER,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=15,
        random_state=RANDOM_STATE,
    )


def make_classifier(early_stopping):
    return MLPClassifier(
        hidden_layer_sizes=HIDDEN_LAYERS,
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=64,
        learning_rate_init=1e-3,
        max_iter=MAX_ITER,
        early_stopping=early_stopping,
        validation_fraction=0.1,
        n_iter_no_change=15,
        random_state=RANDOM_STATE,
    )


def fit_classifier(features, labels):
    counts = np.bincount(labels, minlength=2)
    if counts.min() == 0:
        return None
    sample_weight = compute_sample_weight("balanced", labels)
    classifier = make_classifier(early_stopping=counts.min() >= 10)
    classifier.fit(features, labels, sample_weight=sample_weight)
    return classifier


def fit_predictions(train, predict, feature_columns, cutoffs):
    scaler = StandardScaler()
    train_features = scaler.fit_transform(train[feature_columns])
    predict_features = scaler.transform(predict[feature_columns])
    result = predict[["date", "target_max_temp_c"]].copy()

    target_scaler = StandardScaler()
    train_target = target_scaler.fit_transform(
        train["target_max_temp_c"].to_numpy().reshape(-1, 1)
    ).ravel()
    regressor = make_regressor()
    regressor.fit(train_features, train_target)
    predicted = regressor.predict(predict_features).reshape(-1, 1)
    result["predicted_max_temp_c"] = target_scaler.inverse_transform(predicted).ravel()

    for cutoff in cutoffs:
        labels = (train["target_max_temp_c"] >= cutoff).astype(int).to_numpy()
        classifier = fit_classifier(train_features, labels)
        if classifier is None:
            result[f"p_ge_{cutoff}c_raw"] = float(labels[0])
        else:
            result[f"p_ge_{cutoff}c_raw"] = positive_probability(classifier, predict_features)

    raw_probability_columns = [f"p_ge_{cutoff}c_raw" for cutoff in cutoffs]
    monotonic = np.minimum.accumulate(result[raw_probability_columns].to_numpy(), axis=1)
    for index, cutoff in enumerate(cutoffs):
        result[f"p_ge_{cutoff}c"] = monotonic[:, index]
        next_probability = (
            monotonic[:, index + 1]
            if index + 1 < len(cutoffs)
            else np.zeros(len(result))
        )
        result[f"p_bracket_{cutoff}c"] = np.clip(monotonic[:, index] - next_probability, 0, 1)
    return result


def evaluate(predictions, cutoffs):
    rows = []
    for split, frame in predictions.groupby("split"):
        actual = frame["target_max_temp_c"]
        predicted = frame["predicted_max_temp_c"]
        rows.append({
            "split": split,
            "metric": "temperature_rmse",
            "target": "continuous_temperature",
            "value": np.sqrt(mean_squared_error(actual, predicted)),
        })
        rows.append({
            "split": split,
            "metric": "temperature_mae",
            "target": "continuous_temperature",
            "value": mean_absolute_error(actual, predicted),
        })
        for cutoff in cutoffs:
            labels = (actual >= cutoff).astype(int)
            probabilities = frame[f"p_ge_{cutoff}c"].clip(1e-6, 1 - 1e-6)
            rows.append({
                "split": split,
                "metric": "brier_score",
                "target": f"temperature_ge_{cutoff}c",
                "value": brier_score_loss(labels, probabilities),
            })
            rows.append({
                "split": split,
                "metric": "log_loss",
                "target": f"temperature_ge_{cutoff}c",
                "value": log_loss(labels, probabilities, labels=[0, 1]),
            })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default=os.path.join(HKO_CLEANED, "hko_training_set_cleaned.csv"),
    )
    parser.add_argument("--output-dir", default=MODEL_OUTPUT)
    args = parser.parse_args()

    data = pd.read_csv(args.input)
    data["date"] = pd.to_datetime(data["date"], errors="raise")
    data = data.sort_values("date").reset_index(drop=True)
    feature_columns = [column for column in data.columns if column not in {"date", "target_max_temp_c"}]
    cutoffs = list(range(8, int(np.floor(data["target_max_temp_c"].max())) + 1))

    train = data[data.date.dt.year < VALIDATION_YEAR]
    validation = data[data.date.dt.year == VALIDATION_YEAR]
    train_through_validation = data[data.date.dt.year <= VALIDATION_YEAR]
    test = data[data.date.dt.year >= TEST_START_YEAR]

    validation_predictions = fit_predictions(train, validation, feature_columns, cutoffs)
    validation_predictions["split"] = "validation_2023"
    test_predictions = fit_predictions(train_through_validation, test, feature_columns, cutoffs)
    test_predictions["split"] = "test_2024_onward"

    predictions = pd.concat([validation_predictions, test_predictions], ignore_index=True)
    metrics = evaluate(predictions, cutoffs)

    os.makedirs(args.output_dir, exist_ok=True)
    predictions.to_csv(os.path.join(args.output_dir, "ann_predictions.csv"), index=False)
    metrics.to_csv(os.path.join(args.output_dir, "ann_metrics.csv"), index=False)

    print("training rows:", len(train))
    print("validation rows:", len(validation))
    print("test rows:", len(test))
    print("cutoffs:", cutoffs)
    temperature_metrics = metrics[metrics["target"] == "continuous_temperature"]
    print(temperature_metrics.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("saved directory:", args.output_dir)


if __name__ == "__main__":
    main()
