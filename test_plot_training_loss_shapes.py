import os
import tempfile
import unittest

from visualization import plot_training_loss


class PlotTrainingLossShapeTests(unittest.TestCase):
    def test_single_epoch_is_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            plot_training_loss([0.7], save_path=os.path.join(tmp, "one.png"))
            self.assertTrue(os.path.exists(os.path.join(tmp, "one.png")))

    def test_zero_loss_is_not_negative(self):
        with tempfile.TemporaryDirectory() as tmp:
            plot_training_loss([0.5, 0.0], save_path=os.path.join(tmp, "zero.png"))
            self.assertTrue(os.path.exists(os.path.join(tmp, "zero.png")))

    def test_numpy_arrays_work(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            plot_training_loss(np.array([0.8, 0.4]), save_path=os.path.join(tmp, "np.png"))
            self.assertTrue(os.path.exists(os.path.join(tmp, "np.png")))


if __name__ == "__main__":
    unittest.main()
