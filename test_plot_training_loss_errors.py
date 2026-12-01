import unittest

from visualization import plot_training_loss


class PlotTrainingLossErrorTests(unittest.TestCase):
    def test_empty_history_raises(self):
        with self.assertRaises(ValueError):
            plot_training_loss([])

    def test_negative_loss_raises(self):
        with self.assertRaises(ValueError):
            plot_training_loss([0.5, -0.1])


if __name__ == "__main__":
    unittest.main()
