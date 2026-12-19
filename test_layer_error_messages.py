"""DenseLayer explains a wrong input and a wrong call order in plain words."""
import numpy as np
import pytest

from layers import DenseLayer


def test_a_one_dimensional_input_is_refused_by_name():
    layer = DenseLayer(3, 2, seed=1)

    with pytest.raises(ValueError, match="2D array"):
        layer.forward([1.0, 2.0, 3.0])


def test_the_wrong_number_of_features_names_both_counts():
    layer = DenseLayer(3, 2, seed=1)

    with pytest.raises(ValueError, match="Input has 2 feature\\(s\\), this layer expects 3"):
        layer.forward(np.ones((4, 2)))


def test_an_empty_batch_is_refused():
    layer = DenseLayer(3, 2, seed=1)

    with pytest.raises(ValueError, match="at least one sample"):
        layer.forward(np.ones((0, 3)))


def test_backward_before_forward_is_refused():
    layer = DenseLayer(3, 2, seed=1)

    with pytest.raises(ValueError, match="Run forward\\(\\) before backward\\(\\)"):
        layer.backward(np.ones((4, 2)))


def test_update_before_backward_is_refused():
    layer = DenseLayer(3, 2, seed=1)
    layer.forward(np.ones((4, 3)))

    with pytest.raises(ValueError, match="Run backward\\(\\) before update_parameters\\(\\)"):
        layer.update_parameters(0.1)


def test_a_correct_call_still_works_after_the_checks():
    layer = DenseLayer(3, 2, seed=1)
    output = layer.forward(np.ones((4, 3)))
    gradients = layer.backward(np.ones((4, 2)))
    layer.update_parameters(0.1)

    assert output.shape == (4, 2)
    assert gradients.shape == (4, 3)
