"""Specificity: the share of real negatives the model also called negative."""
import unittest

from evaluation import specificity_score


class SpecificityScoreTests(unittest.TestCase):
    def test_every_negative_caught_is_one(self):
        self.assertEqual(specificity_score([1, 0, 1, 0], [1, 0, 1, 0]), 1.0)

    def test_every_negative_flagged_is_zero(self):
        self.assertEqual(specificity_score([0, 0, 0, 0], [1, 1, 1, 1]), 0.0)

    def test_half_the_negatives_caught_is_one_half(self):
        self.assertEqual(specificity_score([0, 0, 1, 1], [0, 1, 1, 1]), 0.5)

    def test_no_negatives_in_the_labels_returns_zero(self):
        self.assertEqual(specificity_score([1, 1, 1], [1, 1, 1]), 0.0)

    def test_it_complements_the_false_positive_rate(self):
        from evaluation import evaluate_classification
        metrics = evaluate_classification([0, 0, 1, 1], [0.2, 0.6, 0.8, 0.4])
        self.assertAlmostEqual(metrics["specificity"]
                               + metrics["false_positive_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
