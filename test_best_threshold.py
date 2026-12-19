"""best_threshold: the winning threshold, the tie rule and the refusals."""
import pytest

from evaluation import best_threshold

SEPARATED = ([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1])
OVERLAPPING = ([1, 1, 1, 0, 0, 0], [0.9, 0.6, 0.4, 0.7, 0.2, 0.1])


def test_a_clean_separation_wins_in_the_middle_of_the_gap():
    best = best_threshold(*SEPARATED)

    assert best["threshold"] == 0.55
    assert best["value"] == 1.0
    assert best["metric"] == "f1_score"


def test_a_tie_returns_the_middle_threshold_of_the_winning_run():
    best = best_threshold([1, 0], [0.9, 0.1])

    assert best["threshold"] == 0.55
    assert best["value"] == 1.0


def test_recall_prefers_a_lower_threshold_than_precision():
    recall_best = best_threshold(*OVERLAPPING, metric="recall")
    precision_best = best_threshold(*OVERLAPPING, metric="precision")

    assert recall_best["threshold"] <= precision_best["threshold"]


def test_the_reported_value_matches_the_sweep_row():
    from evaluation import threshold_sweep
    best = best_threshold(*OVERLAPPING, metric="precision")
    rows = {row["threshold"]: row for row in threshold_sweep(
        OVERLAPPING[0], OVERLAPPING[1], [best["threshold"]])}

    assert rows[best["threshold"]]["precision"] == best["value"]


def test_the_default_metric_is_f1():
    assert best_threshold(*OVERLAPPING)["metric"] == "f1_score"


def test_an_unknown_metric_is_refused():
    with pytest.raises(ValueError, match="Pick precision, recall or f1_score"):
        best_threshold(*OVERLAPPING, metric="accuracy")


def test_bad_probabilities_are_refused():
    with pytest.raises(ValueError, match="cannot be empty"):
        best_threshold([], [])
