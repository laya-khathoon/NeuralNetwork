"""Cohen's kappa: agreement that has the chance level taken out."""
import unittest

from evaluation import cohens_kappa


class CohensKappaTests(unittest.TestCase):
    def test_perfect_agreement_is_one(self):
        self.assertEqual(cohens_kappa([1, 0, 1, 0], [1, 0, 1, 0]), 1.0)

    def test_always_predicting_one_class_is_chance(self):
        # Half the labels are 1 and every prediction is 1: no better than chance.
        self.assertEqual(cohens_kappa([1, 0, 1, 0], [1, 1, 1, 1]), 0.0)

    def test_reversed_labels_disagree_more_than_chance(self):
        self.assertEqual(cohens_kappa([1, 1, 0, 0], [0, 0, 1, 1]), -1.0)

    def test_partial_agreement_sits_between(self):
        value = cohens_kappa([1, 1, 0, 0, 0], [1, 0, 0, 0, 0])
        self.assertGreater(value, 0.0)
        self.assertLess(value, 1.0)

    def test_an_all_positive_label_set_cannot_be_corrected(self):
        self.assertEqual(cohens_kappa([1, 1, 1], [1, 1, 1]), 0.0)

    def test_bad_labels_are_refused(self):
        with self.assertRaises(ValueError):
            cohens_kappa([1, 0], [1, 2])
        with self.assertRaises(ValueError):
            cohens_kappa([1, 0], [1])
        with self.assertRaises(ValueError):
            cohens_kappa([], [])


if __name__ == "__main__":
    unittest.main()
