"""evaluate_classification reports the ranking metrics when they are defined."""
from evaluation import (
    evaluate_classification,
    expected_calibration_error,
    roc_auc_score,
)


def test_both_classes_give_the_ranking_metrics():
    metrics = evaluate_classification([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert metrics["roc_auc"] == 1.0
    assert metrics["expected_calibration_error"] == 0.15


def test_the_reported_values_match_the_standalone_functions():
    labels = [0, 1, 0, 1, 1]
    probabilities = [0.2, 0.9, 0.4, 0.6, 0.7]
    metrics = evaluate_classification(labels, probabilities)
    assert metrics["roc_auc"] == roc_auc_score(labels, probabilities)
    assert metrics["expected_calibration_error"] == expected_calibration_error(
        labels, probabilities
    )


def test_a_single_class_set_leaves_the_ranking_metrics_out():
    metrics = evaluate_classification([0, 0, 0], [0.1, 0.2, 0.3])
    assert "roc_auc" not in metrics
    assert "expected_calibration_error" not in metrics


def test_the_threshold_metrics_are_unchanged():
    metrics = evaluate_classification([0, 0, 1, 1], [0.1, 0.4, 0.8, 0.9])
    assert metrics["accuracy"] == 1.0
    assert metrics["f1_score"] == 1.0
