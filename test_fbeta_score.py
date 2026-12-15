"""F-beta: precision and recall weighted by how much a miss costs."""
import unittest

from evaluation import evaluate_classification, fbeta_score


class FbetaScoreTests(unittest.TestCase):
    def test_perfect_predictions_are_one(self):
        self.assertEqual(fbeta_score([1, 0, 1, 0], [1, 0, 1, 0]), 1.0)

    def test_beta_one_is_the_f1_score(self):
        y_true = [1, 1, 0, 0, 1, 0, 1, 1]
        y_pred = [1, 0, 0, 1, 0, 0, 1, 1]
        metrics = evaluate_classification(y_true, y_pred)
        self.assertAlmostEqual(fbeta_score(y_true, y_pred, beta=1.0),
                               metrics["f1_score"], places=12)

    def test_beta_above_one_rewards_recall(self):
        # Three of four positives found, but two false alarms: recall beats
        # precision, so the recall-leaning score is the higher one.
        y_true = [1, 1, 1, 1, 0, 0]
        y_pred = [1, 1, 1, 0, 1, 1]
        self.assertGreater(fbeta_score(y_true, y_pred, beta=2.0),
                           fbeta_score(y_true, y_pred, beta=1.0))

    def test_beta_below_one_rewards_precision(self):
        y_true = [1, 1, 1, 1, 0, 0]
        y_pred = [1, 1, 1, 0, 1, 1]
        self.assertLess(fbeta_score(y_true, y_pred, beta=0.5),
                        fbeta_score(y_true, y_pred, beta=1.0))

    def test_hand_computed_value(self):
        # TP=2, FP=1, FN=1 with beta=2: 5*2 / (5*2 + 4*1 + 1) = 10/15.
        y_true = [1, 1, 1, 0, 0]
        y_pred = [1, 1, 0, 1, 0]
        self.assertAlmostEqual(fbeta_score(y_true, y_pred, beta=2.0),
                               10.0 / 15.0, places=12)

    def test_no_positive_predictions_scores_zero(self):
        self.assertEqual(fbeta_score([1, 0, 1, 0], [0, 0, 0, 0]), 0.0)

    def test_missing_every_positive_scores_zero(self):
        self.assertEqual(fbeta_score([1, 1, 0, 0], [0, 0, 0, 0], beta=2.0), 0.0)

    def test_bad_beta_is_refused(self):
        for bad in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                fbeta_score([1, 0], [1, 0], beta=bad)

    def test_bad_labels_are_refused(self):
        with self.assertRaises(ValueError):
            fbeta_score([1, 0], [1, 2])
        with self.assertRaises(ValueError):
            fbeta_score([1, 0], [1])
        with self.assertRaises(ValueError):
            fbeta_score([], [])


if __name__ == "__main__":
    unittest.main()
