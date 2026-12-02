import os
import tempfile
import unittest

import numpy as np

from model import NeuralNetwork


class SaveLoadWeightsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "weights.npz")
        self.inputs = np.array([[0.0, 1.0], [1.0, 0.0]])

    def test_round_trip_gives_identical_predictions(self):
        net = NeuralNetwork(2, 3, seed=1)
        expected = net.forward(self.inputs).copy()
        net.save_weights(self.path)
        loaded = NeuralNetwork(2, 3, seed=99)
        loaded.load_weights(self.path)
        np.testing.assert_array_equal(loaded.forward(self.inputs), expected)

    def test_saved_file_contains_all_four_arrays(self):
        NeuralNetwork(2, 3, seed=1).save_weights(self.path)
        with np.load(self.path) as data:
            self.assertEqual(
                sorted(data.files),
                ["hidden_biases", "hidden_weights", "output_biases", "output_weights"],
            )

    def test_wrong_architecture_is_refused(self):
        NeuralNetwork(2, 3, seed=1).save_weights(self.path)
        wider = NeuralNetwork(2, 5, seed=1)
        with self.assertRaises(ValueError):
            wider.load_weights(self.path)
        # A failed load must leave the existing weights untouched.
        untouched = wider.hidden_layer.weights.copy()
        with self.assertRaises(ValueError):
            wider.load_weights(self.path)
        np.testing.assert_array_equal(wider.hidden_layer.weights, untouched)

    def test_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            NeuralNetwork(2, 3).load_weights(os.path.join(self.tmp.name, "nope.npz"))


if __name__ == "__main__":
    unittest.main()
