import unittest

import numpy as np

from model import NeuralNetwork


class ForwardOutputRangeTests(unittest.TestCase):
    def test_predictions_are_probabilities(self):
        net = NeuralNetwork(3, 4, seed=1)
        inputs = np.random.default_rng(0).standard_normal((20, 3)) * 5
        predictions = net.forward(inputs)
        self.assertEqual(predictions.shape, (20, 1))
        self.assertTrue(np.all(predictions > 0))
        self.assertTrue(np.all(predictions < 1))

    def test_same_seed_gives_same_predictions(self):
        inputs = np.array([[0.5, -1.0, 2.0]])
        first = NeuralNetwork(3, 4, seed=7).forward(inputs)
        second = NeuralNetwork(3, 4, seed=7).forward(inputs)
        self.assertTrue(np.array_equal(first, second))


if __name__ == "__main__":
    unittest.main()
