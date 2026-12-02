import unittest

import numpy as np

from predictor import predict

X = np.array([[1.0, 2.0], [3.0, 4.0]])


class FixedNetwork:
    def __init__(self, output):
        self.output = output

    def forward(self, X):
        return self.output


class PredictorNetworkOutputTests(unittest.TestCase):
    def test_wrong_row_count_is_refused(self):
        net = FixedNetwork(np.array([[0.5]]))
        with self.assertRaises(ValueError):
            predict(net, X)

    def test_non_finite_output_is_refused(self):
        net = FixedNetwork(np.array([[np.nan], [0.5]]))
        with self.assertRaises(ValueError):
            predict(net, X)

    def test_output_above_one_is_refused(self):
        net = FixedNetwork(np.array([[1.5], [0.5]]))
        with self.assertRaises(ValueError):
            predict(net, X)

    def test_negative_output_is_refused(self):
        net = FixedNetwork(np.array([[-0.1], [0.5]]))
        with self.assertRaises(ValueError):
            predict(net, X)

    def test_flat_output_is_reshaped_to_a_column(self):
        net = FixedNetwork(np.array([0.2, 0.8]))
        probabilities, classes = predict(net, X)
        self.assertEqual(probabilities.shape, (2, 1))
        np.testing.assert_array_equal(classes, [[0], [1]])


if __name__ == "__main__":
    unittest.main()
