"""confusion_matrix_counts: the four cells, and the same numbers as evaluate."""
import numpy as np
import pytest

from evaluation import confusion_matrix_counts, evaluate_classification


def test_the_four_cells_are_counted():
    counts = confusion_matrix_counts([1, 1, 1, 0, 0, 0], [1, 1, 0, 1, 0, 0])

    assert counts == {
        "true_positive": 2,
        "true_negative": 2,
        "false_positive": 1,
        "false_negative": 1,
    }


def test_perfect_predictions_have_no_false_cells():
    counts = confusion_matrix_counts([1, 0, 1, 0], [1, 0, 1, 0])

    assert counts["false_positive"] == 0
    assert counts["false_negative"] == 0
    assert counts["true_positive"] == 2
    assert counts["true_negative"] == 2


def test_the_counts_are_the_ones_evaluate_reports():
    truth = [1, 0, 1, 1, 0, 0, 1]
    probabilities = [0.9, 0.2, 0.4, 0.8, 0.6, 0.1, 0.3]
    classes = (np.asarray(probabilities) >= 0.5).astype(int)

    counts = confusion_matrix_counts(truth, classes)
    metrics = evaluate_classification(truth, probabilities)

    for key, value in counts.items():
        assert metrics[key] == value


def test_the_same_counts_come_back_for_the_same_data():
    counts = confusion_matrix_counts([1, 0], [0, 1])

    assert counts["false_negative"] == 1
    assert counts["false_positive"] == 1
    assert counts["true_positive"] == 0
    assert counts["true_negative"] == 0


def test_an_empty_set_is_refused():
    with pytest.raises(ValueError, match="cannot be empty"):
        confusion_matrix_counts([], [])


def test_mismatched_shapes_are_refused():
    with pytest.raises(ValueError, match="matching shapes"):
        confusion_matrix_counts([1, 0, 1], [1, 0])


def test_labels_other_than_zero_and_one_are_refused():
    with pytest.raises(ValueError, match="True labels must contain only 0 or 1"):
        confusion_matrix_counts([1, 2], [1, 0])


def test_predicted_classes_other_than_zero_and_one_are_refused():
    with pytest.raises(ValueError, match="Predicted classes must contain only 0 or 1"):
        confusion_matrix_counts([1, 0], [1, 2])
