"""Predict daily maximum temperature with a k-means++ cluster model.

Each day is assigned to the nearest cluster. The predicted temperature is
that cluster's mean training target, and the cutoff probabilities are the
share of training days in the cluster at or above each cutoff.

The time split matches the Random Forest models: train through 2022,
validation on 2023, and test from 2024 onward. When k is not supplied, it
is chosen by validation RMSE. Year is held out because test years fall
outside the training range and would dominate Euclidean cluster assignment.
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import brier_score_loss, log_loss, mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
HKO_CLEANED = os.path.join(SCRIPT_DIR, "Storage", "HKO", "cleaned")
MODEL_OUTPUT = os.path.join(SCRIPT_DIR, "RESULT", "kmeans")

RANDOM_STATE = 42
VALIDATION_YEAR = 2023
TEST_START_YEAR = 2024
K_CANDIDATES = range(2, 21)
HELD_OUT = {"date", "year", "target_max_temp_c"}


def temperature_cutoffs(data):
    return list(range(8, int(np.floor(data["target_max_temp_c"].max())) + 1))


def cluster_statistics(targets, labels, cutoffs):
    frame = pd.DataFrame({"cluster": labels, "target": np.asarray(targets)})
    rows = []
    for cluster, group in frame.groupby("cluster"):
        values = group["target"].to_numpy()
        ge = np.array([(values >= cutoff).mean() for cutoff in cutoffs])
        ge = np.minimum.accumulate(ge)
        row = {
            "cluster": int(cluster),
            "days": int(len(values)),
            "mean_max_temp_c": float(values.mean()),
        }
        for cutoff, probability in zip(cutoffs, ge):
            row[f"p_ge_{cutoff}c"] = float(probability)
        rows.append(row)
    return pd.DataFrame(rows).set_index("cluster").sort_index()


def fit_kmeans(train, feature_columns, k):
    scaler = StandardScaler()
    scaled = scaler.fit_transform(train[feature_columns])
    model = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=RANDOM_STATE)
    labels = model.fit_predict(scaled)
    return scaler, model, labels


def predict_split(frame, feature_columns, scaler, model, stats, cutoffs):
    clusters = model.predict(scaler.transform(frame[feature_columns]))
    result = frame[["date", "target_max_temp_c"]].copy()
    result["cluster"] = clusters
    result["predicted_max_temp_c"] = stats["mean_max_temp_c"].reindex(clusters).to_numpy()
    for cutoff in cutoffs:
        result[f"p_ge_{cutoff}c"] = stats[f"p_ge_{cutoff}c"].reindex(clusters).to_numpy()
    for index, cutoff in enumerate(cutoffs):
        next_probability = (
            result[f"p_ge_{cutoffs[index + 1]}c"].to_numpy()
            if index + 1 < len(cutoffs)
            else np.zeros(len(result))
        )
        result[f"p_bracket_{cutoff}c"] = np.clip(
            result[f"p_ge_{cutoff}c"].to_numpy() - next_probability,
            0,
            1,
        )
    return result


def regression_scores(actual, predicted):
    return {
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "mae": float(mean_absolute_error(actual, predicted)),
    }


def choose_k(train, validation, feature_columns, cutoffs, k_candidates):
    rows = []
    best_k = None
    best_rmse = np.inf
    for k in k_candidates:
        scaler, model, labels = fit_kmeans(train, feature_columns, k)
        stats = cluster_statistics(train["target_max_temp_c"], labels, cutoffs)
        predicted = predict_split(validation, feature_columns, scaler, model, stats, cutoffs)
        scores = regression_scores(predicted["target_max_temp_c"], predicted["predicted_max_temp_c"])
        rows.append({"k": k, "validation_rmse": scores["rmse"], "validation_mae": scores["mae"]})
        if scores["rmse"] < best_rmse:
            best_k = k
            best_rmse = scores["rmse"]
    return best_k, pd.DataFrame(rows)


def evaluate(predictions, cutoffs):
    rows = []
    for split, frame in predictions.groupby("split"):
        actual = frame["target_max_temp_c"]
        scores = regression_scores(actual, frame["predicted_max_temp_c"])
        rows.append({
            "split": split,
            "metric": "temperature_rmse",
            "target": "continuous_temperature",
            "value": scores["rmse"],
        })
        rows.append({
            "split": split,
            "metric": "temperature_mae",
            "target": "continuous_temperature",
            "value": scores["mae"],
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
    parser.add_argument(
        "--k",
        type=int,
        default=None,
        help="Number of clusters. If omitted, pick the k with the lowest validation RMSE.",
    )
    args = parser.parse_args()

    data = pd.read_csv(args.input)
    data["date"] = pd.to_datetime(data["date"], errors="raise")
    data = data.sort_values("date").reset_index(drop=True)
    feature_columns = [column for column in data.columns if column not in HELD_OUT]
    cutoffs = temperature_cutoffs(data)

    train = data[data.date.dt.year < VALIDATION_YEAR]
    validation = data[data.date.dt.year == VALIDATION_YEAR]
    train_through_validation = data[data.date.dt.year <= VALIDATION_YEAR]
    test = data[data.date.dt.year >= TEST_START_YEAR]

    if args.k is None:
        k, selection = choose_k(train, validation, feature_columns, cutoffs, K_CANDIDATES)
    else:
        k = args.k
        selection = pd.DataFrame()

    validation_scaler, validation_model, validation_labels = fit_kmeans(train, feature_columns, k)
    validation_stats = cluster_statistics(train["target_max_temp_c"], validation_labels, cutoffs)
    validation_predictions = predict_split(
        validation, feature_columns, validation_scaler, validation_model, validation_stats, cutoffs
    )
    validation_predictions["split"] = "validation_2023"

    test_scaler, test_model, test_labels = fit_kmeans(train_through_validation, feature_columns, k)
    test_stats = cluster_statistics(
        train_through_validation["target_max_temp_c"], test_labels, cutoffs
    )
    test_predictions = predict_split(
        test, feature_columns, test_scaler, test_model, test_stats, cutoffs
    )
    test_predictions["split"] = "test_2024_onward"

    predictions = pd.concat([validation_predictions, test_predictions], ignore_index=True)
    metrics = evaluate(predictions, cutoffs)

    os.makedirs(args.output_dir, exist_ok=True)
    predictions.to_csv(os.path.join(args.output_dir, "kmeans_predictions.csv"), index=False)
    metrics.to_csv(os.path.join(args.output_dir, "kmeans_metrics.csv"), index=False)
    test_stats.reset_index().to_csv(
        os.path.join(args.output_dir, "kmeans_prediction_clusters.csv"),
        index=False,
    )
    if not selection.empty:
        selection.to_csv(os.path.join(args.output_dir, "kmeans_prediction_k_selection.csv"), index=False)

    print("training rows:", len(train))
    print("validation rows:", len(validation))
    print("test rows:", len(test))
    print("k:", k)
    if not selection.empty:
        print(selection.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    temperature_metrics = metrics[metrics["target"] == "continuous_temperature"]
    print(temperature_metrics.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("saved directory:", args.output_dir)


if __name__ == "__main__":
    main()
