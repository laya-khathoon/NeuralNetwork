from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def evaluate_classification(y_true: ArrayLike, y_pred: ArrayLike,
                            threshold: float = 0.5) -> dict[str, float]:
    """Calculate binary classification evaluation metrics."""

    y_true = np.asarray(y_true).reshape(-1).astype(int)
    y_pred = np.asarray(y_pred).reshape(-1)

    if y_true.size == 0:
        raise ValueError("The dataset cannot be empty.")

    if y_true.shape != y_pred.shape:
        raise ValueError("Labels and predictions must have matching shapes.")

    if not np.all(np.isin(y_true, [0, 1])):
        raise ValueError("True labels must contain only 0 or 1.")

    if not np.all(np.isfinite(y_pred)):
        raise ValueError("Predictions must be finite numbers.")

    if not np.all((y_pred >= 0) & (y_pred <= 1)):
        raise ValueError("Predictions must be probabilities between 0 and 1.")

    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    predicted_classes = (y_pred >= threshold).astype(int)

    true_positive = np.sum((y_true == 1) & (predicted_classes == 1))
    true_negative = np.sum((y_true == 0) & (predicted_classes == 0))
    false_positive = np.sum((y_true == 0) & (predicted_classes == 1))
    false_negative = np.sum((y_true == 1) & (predicted_classes == 0))

    accuracy = (true_positive + true_negative) / y_true.size

    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive > 0 else 0.0
    )

    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative > 0 else 0.0
    )

    specificity = (
        true_negative / (true_negative + false_positive)
        if true_negative + false_positive > 0 else 0.0
    )

    negative_predictive_value = (
        true_negative / (true_negative + false_negative)
        if true_negative + false_negative > 0 else 0.0
    )

    false_positive_rate = (
        false_positive / (false_positive + true_negative)
        if false_positive + true_negative > 0 else 0.0
    )

    false_negative_rate = (
        false_negative / (false_negative + true_positive)
        if false_negative + true_positive > 0 else 0.0
    )

    false_discovery_rate = (
        false_positive / (false_positive + true_positive)
        if false_positive + true_positive > 0 else 0.0
    )

    prevalence = (true_positive + false_negative) / y_true.size

    f1_score = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0.0
    )

    mcc_denominator = np.sqrt(
        float(true_positive + false_positive)
        * float(true_positive + false_negative)
        * float(true_negative + false_positive)
        * float(true_negative + false_negative)
    )
    matthews_corrcoef = (
        (float(true_positive) * float(true_negative)
         - float(false_positive) * float(false_negative)) / mcc_denominator
        if mcc_denominator > 0 else 0.0
    )

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1_score),
        "specificity": float(specificity),
        "balanced_accuracy": float((recall + specificity) / 2),
        "youden_j": float(recall + specificity - 1),
        "false_positive_rate": float(false_positive_rate),
        "false_negative_rate": float(false_negative_rate),
        "false_discovery_rate": float(false_discovery_rate),
        "prevalence": float(prevalence),
        "negative_predictive_value": float(negative_predictive_value),
        "matthews_corrcoef": float(matthews_corrcoef),
        "brier_score": brier_score(y_true, y_pred),
        "true_positive": int(true_positive),
        "true_negative": int(true_negative),
        "false_positive": int(false_positive),
        "false_negative": int(false_negative),
    }

def brier_score(y_true: ArrayLike, y_prob: ArrayLike) -> float:
    """Mean squared error between predicted probabilities and true labels.

    Lower is better, 0 is perfect and 0.25 is what always answering 0.5 gives
    on a balanced set. Unlike accuracy it uses the probabilities themselves,
    so it rewards being confidently right and punishes being confidently wrong.
    """
    y_true = np.asarray(y_true).reshape(-1).astype(int)
    y_prob = np.asarray(y_prob).reshape(-1)

    if y_true.size == 0:
        raise ValueError("The dataset cannot be empty.")

    if y_true.shape != y_prob.shape:
        raise ValueError("Labels and predictions must have matching shapes.")

    if not np.all(np.isin(y_true, [0, 1])):
        raise ValueError("True labels must contain only 0 or 1.")

    if not np.all(np.isfinite(y_prob)):
        raise ValueError("Predictions must be finite numbers.")

    if not np.all((y_prob >= 0) & (y_prob <= 1)):
        raise ValueError("Predictions must be probabilities between 0 and 1.")

    return float(np.mean((y_prob - y_true) ** 2))
