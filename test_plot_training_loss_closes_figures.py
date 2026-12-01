import unittest

import matplotlib.pyplot as plt

from visualization import plot_training_loss


class PlotTrainingLossCleanupTests(unittest.TestCase):
    def test_no_figures_are_left_open(self):
        before = len(plt.get_fignums())
        for _ in range(3):
            plot_training_loss([0.9, 0.4, 0.1])
        self.assertEqual(len(plt.get_fignums()), before)


if __name__ == "__main__":
    unittest.main()
