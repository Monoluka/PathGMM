from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def clustering_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    classes = max(y_true.max(), y_pred.max()) + 1
    contingency = np.zeros((classes, classes), dtype=np.int64)
    for prediction, target in zip(y_pred, y_true):
        contingency[prediction, target] += 1
    rows, cols = linear_sum_assignment(contingency.max() - contingency)
    return float(contingency[rows, cols].sum() / len(y_true))


def cluster_and_evaluate(features: np.ndarray, num_clusters: int, n_init: int, labels: np.ndarray | None) -> tuple[np.ndarray, dict[str, float]]:
    prediction = KMeans(n_clusters=num_clusters, n_init=n_init, random_state=42).fit_predict(features)
    return prediction, evaluate_labels(prediction, labels)


def evaluate_labels(prediction: np.ndarray, labels: np.ndarray | None) -> dict[str, float]:
    if labels is None:
        return {}
    return {"acc": clustering_accuracy(labels, prediction), "nmi": float(normalized_mutual_info_score(labels, prediction)),
            "ari": float(adjusted_rand_score(labels, prediction))}
