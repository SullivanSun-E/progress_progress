"""Cluster cleaned HKO weather days with k-means++.

The target temperature is held out of the fit and used only to describe
each cluster after assignment. Year is also held out so clusters reflect
weather state rather than the calendar year.
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
HKO_CLEANED = os.path.join(SCRIPT_DIR, "Storage", "HKO", "cleaned")
MODEL_OUTPUT = os.path.join(SCRIPT_DIR, "RESULT", "kmeans")

RANDOM_STATE = 42
K_CANDIDATES = range(2, 9)
HELD_OUT = {"date", "year", "target_max_temp_c"}


def choose_k(features, k_candidates):
    rows = []
    best_k = None
    best_score = -np.inf
    for k in k_candidates:
        model = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=RANDOM_STATE)
        labels = model.fit_predict(features)
        score = silhouette_score(features, labels)
        rows.append({
            "k": k,
            "inertia": model.inertia_,
            "silhouette": score,
        })
        if score > best_score:
            best_k = k
            best_score = score
    return best_k, pd.DataFrame(rows)


def cluster_summary(assignments, feature_columns):
    grouped = assignments.groupby("cluster", sort=True)
    summary = grouped["target_max_temp_c"].agg(
        days="size",
        mean_max_temp_c="mean",
        median_max_temp_c="median",
        min_max_temp_c="min",
        max_max_temp_c="max",
    )
    feature_means = grouped[feature_columns].mean().add_prefix("mean_")
    return summary.join(feature_means).reset_index()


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
        help="Number of clusters. If omitted, pick the k with the best silhouette score.",
    )
    args = parser.parse_args()

    data = pd.read_csv(args.input)
    data["date"] = pd.to_datetime(data["date"], errors="raise")
    data = data.sort_values("date").reset_index(drop=True)
    feature_columns = [column for column in data.columns if column not in HELD_OUT]

    scaler = StandardScaler()
    scaled = scaler.fit_transform(data[feature_columns])

    if args.k is None:
        k, selection = choose_k(scaled, K_CANDIDATES)
    else:
        k = args.k
        selection = pd.DataFrame()

    model = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=RANDOM_STATE)
    labels = model.fit_predict(scaled)

    assignments = data[["date", "year", "target_max_temp_c"]].copy()
    assignments["cluster"] = labels
    summary = cluster_summary(assignments.join(data[feature_columns]), feature_columns)

    os.makedirs(args.output_dir, exist_ok=True)
    assignments.to_csv(os.path.join(args.output_dir, "kmeans_assignments.csv"), index=False)
    summary.to_csv(os.path.join(args.output_dir, "kmeans_cluster_summary.csv"), index=False)
    if not selection.empty:
        selection.to_csv(os.path.join(args.output_dir, "kmeans_k_selection.csv"), index=False)

    print("rows:", len(data))
    print("features:", len(feature_columns))
    print("k:", k)
    print("inertia:", round(model.inertia_, 2))
    if not selection.empty:
        print(selection.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    preview = summary[["cluster", "days", "mean_max_temp_c", "median_max_temp_c"]]
    print(preview.to_string(index=False, float_format=lambda value: f"{value:.2f}"))
    print("saved directory:", args.output_dir)


if __name__ == "__main__":
    main()
