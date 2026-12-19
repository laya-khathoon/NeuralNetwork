from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def evaluate_classification(y_true: ArrayLike, y_pred: ArrayLike,
                            threshold: float = 0.5) -> dict[str, float]:
    """Calculate binary classification evaluation metrics.

    Returns accuracy, precision, recall, F1, specificity, balanced accuracy,
    Youden's J, the error rates, prevalence, negative predictive value, the
    Matthews correlation coefficient and the Brier score. When the labels hold
    both a 0 and a 1 it also returns the ROC AUC and the expected calibration
    error, which are undefined for a single-class set.
    """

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

    counts = confusion_matrix_counts(y_true, predicted_classes)

    true_positive = counts["true_positive"]
    true_negative = counts["true_negative"]
    false_positive = counts["false_positive"]
    false_negative = counts["false_negative"]

    accuracy = (true_positive + true_negative) / y_true.size

    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive > 0 else 0.0
    )

    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative > 0 else 0.0
    )

    specificity = specificity_score(y_true, predicted_classes)

    negative_predictive = negative_predictive_value(y_true, predicted_classes)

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

    matthews = _mcc_from_counts(true_positive, true_negative,
                                false_positive, false_negative)

    metrics = {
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
        "negative_predictive_value": float(negative_predictive),
        "matthews_corrcoef": float(matthews),
        "brier_score": brier_score(y_true, y_pred),
        "true_positive": int(true_positive),
        "true_negative": int(true_negative),
        "false_positive": int(false_positive),
        "false_negative": int(false_negative),
    }

    # The two ranking metrics need a positive and a negative label to be
    # defined, so a single-class set reports only the threshold metrics.
    if 0 < int(np.sum(y_true)) < y_true.size:
        metrics["roc_auc"] = roc_auc_score(y_true, y_pred)
        metrics["expected_calibration_error"] = expected_calibration_error(y_true, y_pred)

    return metrics

def threshold_sweep(y_true: ArrayLike, y_prob: ArrayLike,
                    thresholds: ArrayLike | None = None) -> list[dict[str, float]]:
    """Report precision, recall and F1 at several thresholds.

    The threshold decides how confident a model has to be before it says yes,
    and 0.5 is only a default. The sweep runs the same predictions through a
    list of thresholds (0.1 to 0.9 in steps of 0.1 unless given) and returns one
    row per threshold, lowest first, each with the predicted-positive count so
    the cost of a lower threshold is visible.
    """
    y_true, y_prob = _validate_probabilities(y_true, y_prob)

    if thresholds is None:
        values = [round(0.1 * step, 1) for step in range(1, 10)]
    else:
        values = [float(value) for value in np.asarray(thresholds).reshape(-1)]
        if not values:
            raise ValueError("Give at least one threshold.")
        if any(not 0 <= value <= 1 for value in values):
            raise ValueError("Thresholds must be between 0 and 1.")

    rows = []
    for value in sorted(set(values)):
        predicted = (y_prob >= value).astype(int)
        counts = confusion_matrix_counts(y_true, predicted)
        true_positive = counts["true_positive"]
        positive_calls = true_positive + counts["false_positive"]
        actual_positive = true_positive + counts["false_negative"]
        precision = true_positive / positive_calls if positive_calls else 0.0
        recall = true_positive / actual_positive if actual_positive else 0.0
        f1_score = (2 * precision * recall / (precision + recall)
                    if precision + recall else 0.0)
        rows.append({
            "threshold": float(value),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1_score),
            "predicted_positive": int(positive_calls),
        })
    return rows


def best_threshold(y_true: ArrayLike, y_prob: ArrayLike,
                   metric: str = "f1_score") -> dict[str, float]:
    """Return the threshold that scores best on one metric.

    The sweep runs from 0.05 to 0.95 in steps of 0.05 and the highest value of
    `metric` wins. When several thresholds tie, the middle one of the winning
    run is returned: on a clean separation every threshold between the two
    groups scores the same, and the middle leaves the most room on either side
    for data that is not quite so tidy. Only precision, recall and F1 are
    offered, because accuracy on an imbalanced set rewards always saying no,
    which is the choice a threshold is meant to make deliberate.
    """
    allowed = ("precision", "recall", "f1_score")

    if metric not in allowed:
        raise ValueError("Pick precision, recall or f1_score.")

    rows = threshold_sweep(y_true, y_prob,
                           [round(0.05 * step, 2) for step in range(1, 20)])

    best_value = max(row[metric] for row in rows)
    winners = [row["threshold"] for row in rows if row[metric] == best_value]

    return {
        "threshold": winners[len(winners) // 2],
        "metric": metric,
        "value": best_value,
    }


def confusion_matrix_counts(y_true: ArrayLike, y_pred: ArrayLike) -> dict[str, int]:
    """Count the four cells of the confusion matrix.

    `y_true` holds the real 0/1 labels and `y_pred` the predicted 0/1 classes,
    so compare probabilities with a threshold first (`predict` does that). The
    counts are the same four numbers `evaluate_classification` reports, for the
    times only the matrix is wanted.
    """
    truth = np.asarray(y_true).reshape(-1).astype(int)
    predicted = np.asarray(y_pred).reshape(-1).astype(int)

    if truth.size == 0:
        raise ValueError("The dataset cannot be empty.")

    if truth.shape != predicted.shape:
        raise ValueError("Labels and predictions must have matching shapes.")

    if not np.all(np.isin(truth, [0, 1])):
        raise ValueError("True labels must contain only 0 or 1.")

    if not np.all(np.isin(predicted, [0, 1])):
        raise ValueError("Predicted classes must contain only 0 or 1.")

    return {
        "true_positive": int(np.sum((truth == 1) & (predicted == 1))),
        "true_negative": int(np.sum((truth == 0) & (predicted == 0))),
        "false_positive": int(np.sum((truth == 0) & (predicted == 1))),
        "false_negative": int(np.sum((truth == 1) & (predicted == 0))),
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


def _validate_probabilities(y_true: ArrayLike, y_prob: ArrayLike):
    """Return the labels and probabilities as flat arrays, or raise ValueError."""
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

    return y_true, y_prob


def roc_auc_score(y_true: ArrayLike, y_score: ArrayLike) -> float:
    """Area under the ROC curve, from the ranks of the predicted probabilities.

    1.0 means every positive is ranked above every negative, 0.0 means the
    ranking is exactly reversed, and 0.5 is a coin flip. Tied scores share
    their average rank, so a model that gives every sample the same score
    lands on 0.5 instead of an arbitrary answer. Unlike accuracy it does not
    depend on the threshold, so it still says something useful on an
    imbalanced set.
    """
    y_true, y_score = _validate_probabilities(y_true, y_score)

    positive_count = int(np.sum(y_true))
    negative_count = int(y_true.size - positive_count)

    if positive_count == 0 or negative_count == 0:
        raise ValueError("AUC needs at least one positive and one negative label.")

    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    ranks = np.empty(y_score.size, dtype=float)

    start = 0
    while start < sorted_scores.size:
        end = start
        while end + 1 < sorted_scores.size and sorted_scores[end + 1] == sorted_scores[start]:
            end += 1
        average_rank = (start + end) / 2.0 + 1.0
        ranks[order[start:end + 1]] = average_rank
        start = end + 1

    positive_rank_sum = float(np.sum(ranks[y_true == 1]))
    return float(
        (positive_rank_sum - positive_count * (positive_count + 1) / 2.0)
        / (positive_count * negative_count)
    )


def expected_calibration_error(y_true: ArrayLike, y_prob: ArrayLike,
                               bins: int = 10) -> float:
    """Weighted average gap between confidence and accuracy, over `bins` bins.

    Each sample falls into one probability bin; inside a bin the mean
    confidence is compared with the observed share of positives, and the gaps
    are weighted by how many samples the bin holds. 0.0 is perfectly
    calibrated. A model that says 0.9 and is right 60% of the time scores
    about 0.3 here, which the Brier score alone does not name.
    """
    if not isinstance(bins, int) or isinstance(bins, bool):
        raise ValueError("The number of bins must be a whole number.")

    if not 1 <= bins <= 100:
        raise ValueError("The number of bins must be between 1 and 100.")

    y_true, y_prob = _validate_probabilities(y_true, y_prob)

    edges = np.linspace(0.0, 1.0, bins + 1)
    bin_index = np.clip(np.digitize(y_prob, edges[1:-1]), 0, bins - 1)

    error = 0.0
    for index in range(bins):
        mask = bin_index == index
        if not np.any(mask):
            continue
        gap = abs(float(np.mean(y_prob[mask])) - float(np.mean(y_true[mask])))
        error += float(np.sum(mask)) / y_true.size * gap

    return float(error)


def _validate_labels(y_true: ArrayLike, y_pred: ArrayLike):
    """Check two label sets are 0/1 of the same non-zero length."""
    y_true = np.asarray(y_true).reshape(-1).astype(int)
    y_pred = np.asarray(y_pred).reshape(-1).astype(int)

    if y_true.size == 0:
        raise ValueError("The dataset cannot be empty.")

    if y_true.shape != y_pred.shape:
        raise ValueError("Labels and predictions must have matching shapes.")

    if not np.all(np.isin(y_true, [0, 1])):
        raise ValueError("True labels must contain only 0 or 1.")

    if not np.all(np.isin(y_pred, [0, 1])):
        raise ValueError("Predicted labels must contain only 0 or 1.")

    return y_true, y_pred


def _mcc_from_counts(true_positive: int, true_negative: int,
                     false_positive: int, false_negative: int) -> float:
    """Matthews correlation from a confusion matrix; 0.0 when a row is empty."""
    denominator = np.sqrt(
        float(true_positive + false_positive)
        * float(true_positive + false_negative)
        * float(true_negative + false_positive)
        * float(true_negative + false_negative)
    )
    if denominator == 0:
        return 0.0
    return float(
        (float(true_positive) * float(true_negative)
         - float(false_positive) * float(false_negative)) / denominator
    )


def matthews_corrcoef(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Correlation between true and predicted labels, from -1 to 1.

    1.0 is perfect agreement, -1.0 is perfect disagreement and 0.0 is what an
    uninformed guesser scores. It uses all four cells of the confusion matrix,
    so a model that only ever predicts the common class scores 0.0 here even
    though its accuracy looks high on an imbalanced set. When a row or column
    of the matrix is empty the coefficient is undefined, and 0.0 is returned.
    """
    y_true, y_pred = _validate_labels(y_true, y_pred)

    true_positive = int(np.sum((y_true == 1) & (y_pred == 1)))
    true_negative = int(np.sum((y_true == 0) & (y_pred == 0)))
    false_positive = int(np.sum((y_true == 0) & (y_pred == 1)))
    false_negative = int(np.sum((y_true == 1) & (y_pred == 0)))

    return _mcc_from_counts(true_positive, true_negative,
                            false_positive, false_negative)


def cohens_kappa(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Agreement between true and predicted labels, corrected for chance.

    1.0 is perfect agreement, 0.0 is exactly what chance would give, and a
    negative value means the predictions disagree more than chance would. The
    correction matters on an imbalanced set: a model that always predicts the
    common class agrees with the labels a lot, but it agrees exactly as often
    as guessing that class every time, so it scores 0.0 here.
    """
    y_true, y_pred = _validate_labels(y_true, y_pred)

    observed = float(np.mean(y_true == y_pred))
    true_positive_share = float(np.mean(y_true == 1))
    predicted_positive_share = float(np.mean(y_pred == 1))
    expected = (
        true_positive_share * predicted_positive_share
        + (1.0 - true_positive_share) * (1.0 - predicted_positive_share)
    )

    if expected >= 1.0:
        return 0.0

    return float((observed - expected) / (1.0 - expected))


def specificity_score(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Share of the real negatives the model also called negative, from 0 to 1.

    1.0 means every negative was caught, and 0.0 means every negative was
    flagged as a positive. It is the true negative rate, the mirror image of
    recall, and it is the number to read when a false alarm is the expensive
    mistake. When the labels hold no negatives at all the rate is undefined,
    so 0.0 is returned instead of raising.
    """
    y_true, y_pred = _validate_labels(y_true, y_pred)

    true_negative = int(np.sum((y_true == 0) & (y_pred == 0)))
    false_positive = int(np.sum((y_true == 0) & (y_pred == 1)))

    if true_negative + false_positive == 0:
        return 0.0

    return float(true_negative / (true_negative + false_positive))


def negative_predictive_value(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Share of the predicted negatives that really are negative, from 0 to 1.

    It answers the question a cleared case asks: when the model says no, how
    often is it right? A high value on an imbalanced set can sit next to a
    low recall, because the few positives are easy to miss. When the model
    predicted no negatives at all the value is undefined, so 0.0 is returned.
    """
    y_true, y_pred = _validate_labels(y_true, y_pred)

    true_negative = int(np.sum((y_true == 0) & (y_pred == 0)))
    false_negative = int(np.sum((y_true == 1) & (y_pred == 0)))

    if true_negative + false_negative == 0:
        return 0.0

    return float(true_negative / (true_negative + false_negative))
