import numpy as np
import pytest

from numpy_neural_network import Dense, ReLU, SoftmaxCrossEntropy


def test_dense_layer_shapes() -> None:
    layer = Dense(3, 2, np.random.default_rng(1))
    output = layer.forward(np.ones((4, 3)), training=True)
    input_gradient = layer.backward(np.ones((4, 2)))
    assert output.shape == (4, 2)
    assert input_gradient.shape == (4, 3)
    assert layer.weight_gradient.shape == (3, 2)


def test_dense_rejects_wrong_feature_count() -> None:
    with pytest.raises(ValueError, match="Expected shape"):
        Dense(3, 2).forward(np.ones((2, 4)), training=False)


def test_relu_backward_masks_negative_inputs() -> None:
    layer = ReLU()
    layer.forward(np.array([[-1.0, 2.0]]), training=True)
    assert np.array_equal(layer.backward(np.ones((1, 2))), np.array([[0.0, 1.0]]))


def test_cross_entropy_is_stable_for_large_logits() -> None:
    loss = SoftmaxCrossEntropy()
    value = loss.forward(np.array([[1000.0, -1000.0]]), np.array([0]))
    assert np.isfinite(value)
    assert value == pytest.approx(0.0)
