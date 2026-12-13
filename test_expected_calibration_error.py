"""Expected calibration error: confident right, confident wrong and bins."""
import numpy as np
import pytest

from evaluation import expected_calibration_error


def test_perfectly_confident_and_correct_scores_zero():
    assert expected_calibration_error([0, 0, 1, 1], [0.0, 0.0, 1.0, 1.0]) == 0.0


def test_confident_and_wrong_scores_the_whole_gap():
    assert expected_calibration_error([0, 0], [0.9, 0.9]) == pytest.approx(0.9)


def test_confident_and_wrong_the_other_way_also_counts():
    assert expected_calibration_error([1, 1], [0.1, 0.1]) == pytest.approx(0.9)


def test_a_single_bin_compares_the_means():
    labels = [0, 1, 1, 1]
    probabilities = [0.2, 0.4, 0.6, 0.8]
    assert expected_calibration_error(labels, probabilities, bins=1) == pytest.approx(
        abs(np.mean(probabilities) - np.mean(labels))
    )


def test_bins_are_weighted_by_how_many_samples_they_hold():
    labels = [0, 0, 0, 1]
    probabilities = [0.05, 0.05, 0.05, 0.95]
    # Three samples in the lowest bin with a 0.05 gap, one in the highest with 0.05.
    assert expected_calibration_error(labels, probabilities, bins=10) == pytest.approx(0.05)


def test_the_error_is_never_negative_or_above_one():
    error = expected_calibration_error([0, 1, 1, 0, 1], [0.2, 0.9, 0.4, 0.7, 0.6])
    assert 0.0 <= error <= 1.0


def test_more_bins_never_hides_a_bad_model():
    labels = [0] * 50 + [1] * 50
    probabilities = [0.6] * 100
    assert expected_calibration_error(labels, probabilities, bins=5) == pytest.approx(0.1)
    assert expected_calibration_error(labels, probabilities, bins=20) == pytest.approx(0.1)


def test_an_empty_set_is_refused():
    with pytest.raises(ValueError, match="cannot be empty"):
        expected_calibration_error([], [])


def test_mismatched_shapes_are_refused():
    with pytest.raises(ValueError, match="matching shapes"):
        expected_calibration_error([0, 1, 1], [0.2, 0.8])


def test_labels_other_than_zero_and_one_are_refused():
    with pytest.raises(ValueError, match="only 0 or 1"):
        expected_calibration_error([0, 3], [0.2, 0.8])


def test_probabilities_outside_zero_to_one_are_refused():
    with pytest.raises(ValueError, match="between 0 and 1"):
        expected_calibration_error([0, 1], [0.2, -0.1])


def test_zero_bins_are_refused():
    with pytest.raises(ValueError, match="between 1 and 100"):
        expected_calibration_error([0, 1], [0.2, 0.8], bins=0)


def test_too_many_bins_are_refused():
    with pytest.raises(ValueError, match="between 1 and 100"):
        expected_calibration_error([0, 1], [0.2, 0.8], bins=101)


def test_a_fractional_bin_count_is_refused():
    with pytest.raises(ValueError, match="whole number"):
        expected_calibration_error([0, 1], [0.2, 0.8], bins=2.5)
