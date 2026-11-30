import unittest

from model import NeuralNetwork


class OutputSizeTests(unittest.TestCase):
    def test_two_outputs_are_rejected(self):
        with self.assertRaises(ValueError):
            NeuralNetwork(2, 3, output_size=2)

    def test_default_output_is_one_neuron(self):
        net = NeuralNetwork(2, 3)
        self.assertEqual(net.output_layer.weights.shape, (3, 1))

    def test_layers_use_different_seeds(self):
        net = NeuralNetwork(2, 2, seed=5)
        self.assertNotEqual(float(net.hidden_layer.weights[0, 0]),
                            float(net.output_layer.weights[0, 0]))


if __name__ == "__main__":
    unittest.main()
