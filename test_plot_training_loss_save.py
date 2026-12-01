import os
import tempfile
import unittest

from visualization import plot_training_loss


class PlotTrainingLossSaveTests(unittest.TestCase):
    def test_saves_a_png_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "loss.png")
            plot_training_loss([0.9, 0.5, 0.2], save_path=path)
            self.assertTrue(os.path.getsize(path) > 0)

    def test_without_a_path_nothing_is_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            cwd = os.getcwd()
            os.chdir(tmp)
            try:
                plot_training_loss([0.9, 0.5])
                self.assertEqual(os.listdir(tmp), [])
            finally:
                os.chdir(cwd)


if __name__ == "__main__":
    unittest.main()
