"""The Matthews correlation coefficient on its own, not only inside the report."""
import unittest

import numpy as np

from evaluation import evaluate_classification, matthews_corrcoef


class MatthewsCorrcoefTests(unittest.TestCase):
    def test_perfect_agreement_is_one(self):
        self.assertEqual(matthews_corrcoef([1, 1, 0, 0], [1, 1, 0, 0]), 1.0)

    def test_perfect_disagreement_is_minus_one(self):
        self.assertEqual(matthews_corrcoef([1, 1, 0, 0], [0, 0, 1, 1]), -1.0)

    def test_a_single_class_has_no_correlation(self):
        self.assertEqual(matthews_corrcoef([1, 1, 1], [1, 1, 1]), 0.0)
        self.assertEqual(matthews_corrcoef([0, 0, 0], [1, 0, 0]), 0.0)

    def test_one_wrong_positive_scores_between_zero_and_one(self):
        value = matthews_corrcoef([1, 1, 0, 0], [1, 1, 0, 1])
        self.assertAlmostEqual(value, 1 / np.sqrt(3), places=12)

    def test_always_predicting_the_common_class_scores_zero(self):
        # 90 of 100 labels are 0, so accuracy alone would look good.
        y_true = [0] * 90 + [1] * 10
        y_pred = [0] * 100
        self.assertEqual(matthews_corrcoef(y_true, y_pred), 0.0)
        self.assertGreater(evaluate_classification(y_true, [0.1] * 100)["accuracy"], 0.8)

    def test_the_report_uses_the_same_number(self):
        y_true = [1, 0, 1, 1, 0, 0]
        y_prob = [0.9, 0.2, 0.6, 0.4, 0.3, 0.1]
        report = evaluate_classification(y_true, y_prob)
        labels = [1 if p >= 0.5 else 0 for p in y_prob]
        self.assertAlmostEqual(report["matthews_corrcoef"],
                               matthews_corrcoef(y_true, labels), places=12)

    def test_bad_labels_are_refused(self):
        with self.assertRaises(ValueError):
            matthews_corrcoef([1, 2], [1, 0])
        with self.assertRaises(ValueError):
            matthews_corrcoef([1, 0], [1, 0, 1])
        with self.assertRaises(ValueError):
            matthews_corrcoef([], [])


if __name__ == "__main__":
    unittest.main()
