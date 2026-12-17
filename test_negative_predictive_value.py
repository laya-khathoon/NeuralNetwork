"""Negative predictive value: when the model says no, how often it is right."""
import unittest

from evaluation import negative_predictive_value


class NegativePredictiveValueTests(unittest.TestCase):
    def test_every_cleared_case_is_really_negative(self):
        self.assertEqual(negative_predictive_value([0, 0, 1], [0, 0, 1]), 1.0)

    def test_a_cleared_case_that_was_positive_lowers_the_value(self):
        self.assertEqual(negative_predictive_value([1, 0], [0, 0]), 0.5)

    def test_no_predicted_negatives_returns_zero(self):
        self.assertEqual(negative_predictive_value([0, 1], [1, 1]), 0.0)

    def test_a_missed_positive_counts_against_the_cleared_cases(self):
        # Two real negatives cleared and one positive cleared: 2 of 3 are right.
        self.assertAlmostEqual(negative_predictive_value([0, 0, 1], [0, 0, 0]),
                               2 / 3)

    def test_it_matches_the_value_in_the_full_report(self):
        from evaluation import evaluate_classification
        y_true = [0, 1, 0, 1, 0]
        y_pred = [0.1, 0.7, 0.3, 0.2, 0.4]
        metrics = evaluate_classification(y_true, y_pred)
        labels = [1 if p >= 0.5 else 0 for p in y_pred]
        self.assertAlmostEqual(metrics["negative_predictive_value"],
                               negative_predictive_value(y_true, labels))


if __name__ == "__main__":
    unittest.main()
