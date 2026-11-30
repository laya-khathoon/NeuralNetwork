import unittest

import numpy as np

from layers import DenseLayer


class UpdateParametersTests(unittest.TestCase):
    def test_step_moves_weights_against_the_gradient(self):
        layer = DenseLayer(2, 2, seed=3)
        layer.forward(np.array([[1.0, 2.0]]))
        layer.backward(np.array([[1.0, -1.0]]))
        before = layer.weights.copy()
        layer.update_parameters(0.5)
        self.assertTrue(np.allclose(layer.weights, before - 0.5 * layer.dweights))

    def test_zero_learning_rate_changes_nothing(self):
        layer = DenseLayer(2, 2, seed=3)
        layer.forward(np.array([[1.0, 2.0]]))
        layer.backward(np.array([[1.0, -1.0]]))
        before = layer.weights.copy()
        layer.update_parameters(0.0)
        self.assertTrue(np.array_equal(layer.weights, before))

    def test_biases_start_at_zero(self):
        self.assertTrue(np.all(DenseLayer(3, 4).biases == 0))


if __name__ == "__main__":
    unittest.main()
