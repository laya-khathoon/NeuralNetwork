import unittest

import numpy as np

from predictor import predict


class DummyNetwork:
    """Returns one fixed probability per input row, like a trained network."""

    def forward(self, X):
        return np.full((len(X), 1), 0.7)


class PredictorInputDimensionTests(unittest.TestCase):
    def test_one_dimensional_input_is_one_sample(self):
        probabilities, classes = predict(DummyNetwork(), np.array([1.0, 2.0, 3.0]))
        self.assertEqual(probabilities.shape, (1, 1))
        self.assertEqual(classes.shape, (1, 1))
        self.assertEqual(classes[0, 0], 1)

    def test_three_dimensional_input_is_refused(self):
        with self.assertRaises(ValueError):
            predict(DummyNetwork(), np.zeros((2, 2, 2)))

    def test_zero_columns_is_refused(self):
        with self.assertRaises(ValueError):
            predict(DummyNetwork(), np.zeros((3, 0)))

    def test_scalar_input_is_refused(self):
        with self.assertRaises(ValueError):
            predict(DummyNetwork(), np.array(5.0))


if __name__ == "__main__":
    unittest.main()
