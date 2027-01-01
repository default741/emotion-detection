"""Explore the text with K-Means and compare clusters with emotion labels."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)

from emotion_detection.data import LABELS
from emotion_detection.models import build_kmeans


def agreement(labels: np.ndarray, clusters: np.ndarray) -> dict[str, float]:
    """Measure how closely clusters follow the emotion labels."""
    return {
        "adjusted_rand_index": float(adjusted_rand_score(labels, clusters)),
        "normalised_mutual_information": float(
            normalized_mutual_info_score(labels, clusters)
        ),
    }


def project_and_cluster(
    features: csr_matrix, clusters: int, seed: int, restarts: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Cluster a two-dimensional projection, as the original notebook did.

    Returns:
        The 2-D points, cluster numbers, centroids and share of variance kept.

    """
    svd = TruncatedSVD(n_components=2, random_state=seed)
    points = svd.fit_transform(features)
    model = build_kmeans(clusters, seed, restarts)
    assigned = model.fit_predict(points)
    kept = float(svd.explained_variance_ratio_.sum())
    return points, assigned, model.cluster_centers_, kept


def _fit_k(
    features: csr_matrix,
    labels: np.ndarray,
    clusters: int,
    seed: int,
    restarts: int,
    silhouette_rows: int | None,
) -> dict[str, float]:
    model = build_kmeans(clusters, seed, restarts).fit(features)
    row: dict[str, float] = {
        "k": clusters,
        "inertia": float(model.inertia_),
        **agreement(labels, model.labels_),
    }
    if silhouette_rows and clusters > 1:
        row["silhouette"] = float(
            silhouette_score(
                features,
                model.labels_,
                sample_size=min(silhouette_rows, features.shape[0]),
                random_state=seed,
            )
        )
    return row


def sweep(
    features: csr_matrix,
    labels: np.ndarray,
    seed: int,
    restarts: int,
    jobs: int,
    max_clusters: int = 14,
    silhouette_rows: int | None = None,
) -> list[dict[str, float]]:
    """Fit K-Means for each ``k`` from 1 to ``max_clusters`` on full TF-IDF data."""
    return Parallel(n_jobs=jobs)(
        delayed(_fit_k)(features, labels, k, seed, restarts, silhouette_rows)
        for k in range(1, max_clusters + 1)
    )


def composition(labels: np.ndarray, clusters: np.ndarray) -> list[dict[str, Any]]:
    """Return the emotion mix of each cluster, as shares of its rows."""
    table = pd.crosstab(clusters, labels).reindex(columns=LABELS, fill_value=0)
    return [
        {
            "cluster": int(number) + 1,
            "rows": int(row.sum()),
            "shares": {label: float(row[label] / row.sum()) for label in LABELS},
        }
        for number, row in table.iterrows()
    ]


def top_terms(
    features: csr_matrix, clusters: np.ndarray, names: np.ndarray, count: int = 6
) -> list[list[str]]:
    """Return the tokens with the highest mean TF-IDF weight in each cluster."""
    terms = []
    for number in np.unique(clusters):
        weights = np.asarray(features[clusters == number].mean(axis=0)).ravel()
        terms.append([str(names[i]) for i in np.argsort(-weights)[:count]])
    return terms
