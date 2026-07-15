from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


class Layer(ABC):
    """Base class for differentiable model layers."""

    @abstractmethod
    def forward(self, inputs: Array, *, training: bool) -> Array: ...

    @abstractmethod
    def backward(self, output_gradient: Array) -> Array: ...

    def parameters_and_gradients(self) -> list[tuple[Array, Array]]:
        return []


@dataclass
class Dense(Layer):
    input_features: int
    output_features: int
    rng: np.random.Generator | None = None

    def __post_init__(self) -> None:
        if self.input_features < 1 or self.output_features < 1:
            raise ValueError("Dense layer dimensions must be positive")
        generator = self.rng or np.random.default_rng()
        scale = np.sqrt(2.0 / self.input_features)
        self.weights: Array = generator.normal(
            0.0, scale, (self.input_features, self.output_features)
        )
        self.bias: Array = np.zeros((1, self.output_features), dtype=np.float64)
        self.weight_gradient: Array = np.zeros_like(self.weights)
        self.bias_gradient: Array = np.zeros_like(self.bias)
        self._inputs: Array | None = None

    def forward(self, inputs: Array, *, training: bool) -> Array:
        if inputs.ndim != 2 or inputs.shape[1] != self.input_features:
            raise ValueError(
                f"Expected shape (batch, {self.input_features}), received {inputs.shape}"
            )
        if training:
            self._inputs = inputs
        return inputs @ self.weights + self.bias

    def backward(self, output_gradient: Array) -> Array:
        if self._inputs is None:
            raise RuntimeError("forward(training=True) must be called before backward")
        self.weight_gradient = self._inputs.T @ output_gradient
        self.bias_gradient = output_gradient.sum(axis=0, keepdims=True)
        return output_gradient @ self.weights.T

    def parameters_and_gradients(self) -> list[tuple[Array, Array]]:
        return [
            (self.weights, self.weight_gradient),
            (self.bias, self.bias_gradient),
        ]


class ReLU(Layer):
    def __init__(self) -> None:
        self._positive_mask: NDArray[np.bool_] | None = None

    def forward(self, inputs: Array, *, training: bool) -> Array:
        if training:
            self._positive_mask = inputs > 0
        return np.maximum(inputs, 0.0)

    def backward(self, output_gradient: Array) -> Array:
        if self._positive_mask is None:
            raise RuntimeError("forward(training=True) must be called before backward")
        return output_gradient * self._positive_mask


class Sigmoid(Layer):
    def __init__(self) -> None:
        self._output: Array | None = None

    def forward(self, inputs: Array, *, training: bool) -> Array:
        clipped = np.clip(inputs, -500.0, 500.0)
        output = 1.0 / (1.0 + np.exp(-clipped))
        if training:
            self._output = output
        return output

    def backward(self, output_gradient: Array) -> Array:
        if self._output is None:
            raise RuntimeError("forward(training=True) must be called before backward")
        return output_gradient * self._output * (1.0 - self._output)


class Tanh(Layer):
    def __init__(self) -> None:
        self._output: Array | None = None

    def forward(self, inputs: Array, *, training: bool) -> Array:
        output = np.tanh(inputs)
        if training:
            self._output = output
        return output

    def backward(self, output_gradient: Array) -> Array:
        if self._output is None:
            raise RuntimeError("forward(training=True) must be called before backward")
        return output_gradient * (1.0 - self._output**2)
