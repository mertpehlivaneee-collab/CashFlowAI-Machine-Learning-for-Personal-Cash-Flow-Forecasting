"""Metric calculations shared by evaluation, tests and the dashboard."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def mae(actual: Sequence[float], predicted: Sequence[float]) -> float:
    a = np.asarray(actual, dtype="float64")
    p = np.asarray(predicted, dtype="float64")
    if len(a) == 0 or len(a) != len(p):
        raise ValueError("MAE requires equal-length non-empty arrays")
    return float(np.mean(np.abs(a - p)))


def rmse(actual: Sequence[float], predicted: Sequence[float]) -> float:
    a = np.asarray(actual, dtype="float64")
    p = np.asarray(predicted, dtype="float64")
    if len(a) == 0 or len(a) != len(p):
        raise ValueError("RMSE requires equal-length non-empty arrays")
    return float(np.sqrt(np.mean((a - p) ** 2)))


def mean_signed_error(
    actual: Sequence[float], predicted: Sequence[float]
) -> float:
    a = np.asarray(actual, dtype="float64")
    p = np.asarray(predicted, dtype="float64")
    if len(a) == 0 or len(a) != len(p):
        raise ValueError("Signed error requires equal-length non-empty arrays")
    return float(np.mean(a - p))


def percentage_change(baseline: float, candidate: float) -> float | None:
    if baseline == 0 or not math.isfinite(baseline):
        return None
    return float((candidate - baseline) / baseline * 100)


def regression_metrics(
    actual: Sequence[float], predicted: Sequence[float]
) -> dict[str, float]:
    return {
        "mae": mae(actual, predicted),
        "rmse": rmse(actual, predicted),
        "mean_signed_error": mean_signed_error(actual, predicted),
        "rows": int(len(actual)),
    }


def customer_metrics(
    customer_ids: Sequence[str],
    actual: Sequence[float],
    predicted: Sequence[float],
) -> dict[str, dict[str, float]]:
    groups: dict[str, list[tuple[float, float]]] = {}
    for customer_id, target, prediction in zip(
        customer_ids, actual, predicted, strict=True
    ):
        groups.setdefault(str(customer_id), []).append(
            (float(target), float(prediction))
        )
    output = {}
    for customer_id, values in groups.items():
        targets = [value[0] for value in values]
        predictions = [value[1] for value in values]
        output[customer_id] = regression_metrics(targets, predictions)
    return output


def macro_customer_mae(metrics: dict[str, dict[str, float]]) -> float:
    if not metrics:
        return float("nan")
    return float(math.fsum(item["mae"] for item in metrics.values()) / len(metrics))


def classification_metrics(
    actual_negative: Sequence[bool],
    predicted_alert: Sequence[bool],
) -> dict[str, float | int]:
    actual = np.asarray(actual_negative, dtype=bool)
    predicted = np.asarray(predicted_alert, dtype=bool)
    tp = int(np.sum(actual & predicted))
    tn = int(np.sum(~actual & ~predicted))
    fp = int(np.sum(~actual & predicted))
    fn = int(np.sum(actual & ~predicted))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
        "false_negative_rate": float(fn / (fn + tp)) if fn + tp else 0.0,
        "alert_prevalence": float(np.mean(predicted)),
        "actual_negative_prevalence": float(np.mean(actual)),
    }
