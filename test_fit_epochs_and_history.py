import unittest

import numpy as np

from model import NeuralNetwork


class FitEpochTests(unittest.TestCase):
    def setUp(self):
        self.inputs = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
        self.labels = np.array([[0], [1], [1], [1]])

    def test_zero_epochs_raises(self):
        with self.assertRaises(ValueError):
            NeuralNetwork(2, 3).fit(self.inputs, self.labels, epochs=0, verbose=False)

    def test_history_has_one_loss_per_epoch(self):
        net = NeuralNetwork(2, 3)
        history = net.fit(self.inputs, self.labels, epochs=25, verbose=False)
        self.assertEqual(len(history), 25)
        self.assertEqual(history, net.loss_history)

    def test_refitting_resets_the_history(self):
        net = NeuralNetwork(2, 3)
        net.fit(self.inputs, self.labels, epochs=10, verbose=False)
        net.fit(self.inputs, self.labels, epochs=4, verbose=False)
        self.assertEqual(len(net.loss_history), 4)


if __name__ == "__main__":
    unittest.main()
