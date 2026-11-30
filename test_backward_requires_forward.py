import unittest

import numpy as np

from model import NeuralNetwork


class BackwardOrderTests(unittest.TestCase):
    def test_backward_before_forward_raises(self):
        net = NeuralNetwork(2, 3)
        with self.assertRaises(ValueError):
            net.backward([1, 0])

    def test_backward_with_wrong_label_count_raises(self):
        net = NeuralNetwork(2, 3)
        net.forward(np.array([[0.0, 1.0], [1.0, 0.0]]))
        with self.assertRaises(ValueError):
            net.backward([1, 0, 1])

    def test_backward_with_matching_labels_sets_gradients(self):
        net = NeuralNetwork(2, 3)
        net.forward(np.array([[0.0, 1.0], [1.0, 0.0]]))
        net.backward([1, 0])
        self.assertEqual(net.hidden_layer.dweights.shape, (2, 3))
        self.assertEqual(net.output_layer.dweights.shape, (3, 1))


if __name__ == "__main__":
    unittest.main()
