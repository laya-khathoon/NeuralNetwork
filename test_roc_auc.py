"""ROC AUC: perfect, reversed and tied rankings, and the refusals."""
import numpy as np
import pytest

from evaluation import roc_auc_score


def test_a_perfect_ranking_scores_one():
    assert roc_auc_score([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0


def test_an_exactly_reversed_ranking_scores_zero():
    assert roc_auc_score([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0


def test_the_same_score_everywhere_is_a_coin_flip():
    assert roc_auc_score([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5


def test_one_tied_pair_is_half_credit():
    assert roc_auc_score([0, 1], [0.5, 0.5]) == 0.5


def test_the_order_of_the_rows_does_not_matter():
    first = roc_auc_score([0, 1, 0, 1], [0.1, 0.9, 0.4, 0.6])
    second = roc_auc_score([1, 0, 1, 0], [0.9, 0.1, 0.6, 0.4])
    assert first == second


def test_a_monotone_shift_keeps_the_same_auc():
    assert roc_auc_score([0, 0, 1, 1], [0.2, 0.3, 0.4, 0.45]) == 1.0


def test_an_imbalanced_set_still_rewards_ranking_the_positive_top():
    labels = [0] * 9 + [1]
    scores = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9]
    assert roc_auc_score(labels, scores) == 1.0


def test_numpy_arrays_are_accepted():
    labels = np.array([0, 1, 1, 0])
    scores = np.array([0.1, 0.7, 0.8, 0.2])
    assert roc_auc_score(labels, scores) == 1.0


def test_an_empty_set_is_refused():
    with pytest.raises(ValueError, match="cannot be empty"):
        roc_auc_score([], [])


def test_mismatched_shapes_are_refused():
    with pytest.raises(ValueError, match="matching shapes"):
        roc_auc_score([0, 1], [0.1])


def test_labels_other_than_zero_and_one_are_refused():
    with pytest.raises(ValueError, match="only 0 or 1"):
        roc_auc_score([0, 2], [0.1, 0.9])


def test_probabilities_outside_zero_to_one_are_refused():
    with pytest.raises(ValueError, match="between 0 and 1"):
        roc_auc_score([0, 1], [0.1, 1.4])


def test_infinite_scores_are_refused():
    with pytest.raises(ValueError, match="finite"):
        roc_auc_score([0, 1], [0.1, float("nan")])


def test_a_single_class_is_refused():
    with pytest.raises(ValueError, match="at least one positive"):
        roc_auc_score([1, 1, 1], [0.2, 0.6, 0.9])
