"""threshold_sweep: one row per threshold, in order, with the trade-off visible."""
import pytest

from evaluation import threshold_sweep

TRUTH = [1, 1, 1, 0, 0, 0]
PROBABILITIES = [0.9, 0.6, 0.4, 0.7, 0.2, 0.1]


def test_the_default_sweep_runs_from_one_tenth_to_nine_tenths():
    rows = threshold_sweep(TRUTH, PROBABILITIES)

    assert [row["threshold"] for row in rows] == [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def test_a_higher_threshold_calls_fewer_positives():
    rows = threshold_sweep(TRUTH, PROBABILITIES)
    counts = [row["predicted_positive"] for row in rows]

    assert counts == sorted(counts, reverse=True)


def test_a_low_threshold_buys_recall_and_costs_precision():
    rows = {row["threshold"]: row for row in threshold_sweep(TRUTH, PROBABILITIES)}

    assert rows[0.4]["recall"] == 1.0
    assert rows[0.4]["precision"] < rows[0.9]["precision"]


def test_a_perfect_separation_scores_one_at_the_middle_threshold():
    rows = {row["threshold"]: row for row in threshold_sweep([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1])}

    assert rows[0.5]["precision"] == 1.0
    assert rows[0.5]["recall"] == 1.0
    assert rows[0.5]["f1_score"] == 1.0


def test_custom_thresholds_are_sorted_and_deduplicated():
    rows = threshold_sweep(TRUTH, PROBABILITIES, [0.8, 0.2, 0.8])

    assert [row["threshold"] for row in rows] == [0.2, 0.8]


def test_an_empty_threshold_list_is_refused():
    with pytest.raises(ValueError, match="at least one threshold"):
        threshold_sweep(TRUTH, PROBABILITIES, [])


def test_a_threshold_outside_zero_to_one_is_refused():
    with pytest.raises(ValueError, match="between 0 and 1"):
        threshold_sweep(TRUTH, PROBABILITIES, [0.5, 1.5])


def test_bad_probabilities_are_refused_by_the_shared_checks():
    with pytest.raises(ValueError, match="matching shapes"):
        threshold_sweep([1, 0], [0.5])
    with pytest.raises(ValueError, match="probabilities between 0 and 1"):
        threshold_sweep([1, 0], [1.5, 0.5])
