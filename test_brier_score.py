"""The Brier score: probability error, not just right or wrong."""
import unittest

import numpy as np

from evaluation import brier_score


class BrierScoreTests(unittest.TestCase):
    def test_perfect_probabilities_score_zero(self):
        self.assertEqual(brier_score([0, 1, 1], [0.0, 1.0, 1.0]), 0.0)

    def test_always_half_scores_a_quarter(self):
        self.assertAlmostEqual(brier_score([0, 1], [0.5, 0.5]), 0.25)

    def test_confident_mistakes_score_higher_than_hesitant_ones(self):
        confident = brier_score([0, 0], [0.9, 0.9])
        hesitant = brier_score([0, 0], [0.55, 0.55])
        self.assertGreater(confident, hesitant)

    def test_probabilities_are_used_not_thresholded(self):
        # Same classes at a 0.5 threshold, different probability error.
        self.assertNotEqual(brier_score([0, 1], [0.4, 0.6]),
                            brier_score([0, 1], [0.01, 0.99]))

    def test_two_dimensional_input_is_flattened(self):
        self.assertAlmostEqual(brier_score([[0], [1]], [[0.2], [0.8]]), 0.04)


class BrierScoreErrorTests(unittest.TestCase):
    def test_empty_input_is_refused(self):
        with self.assertRaisesRegex(ValueError, "cannot be empty"):
            brier_score([], [])

    def test_mismatched_shapes_are_refused(self):
        with self.assertRaisesRegex(ValueError, "matching shapes"):
            brier_score([0, 1], [0.5])

    def test_labels_must_be_zero_or_one(self):
        with self.assertRaisesRegex(ValueError, "only 0 or 1"):
            brier_score([0, 2], [0.1, 0.9])

    def test_probabilities_must_be_between_zero_and_one(self):
        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            brier_score([0, 1], [0.5, 1.5])

    def test_infinite_probability_is_refused(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            brier_score([0, 1], [0.5, np.inf])


if __name__ == "__main__":
    unittest.main()
