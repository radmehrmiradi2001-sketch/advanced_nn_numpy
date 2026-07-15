from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .layers import Array, Layer
from .losses import Loss, SoftmaxCrossEntropy
from .optimizers import Optimizer


@dataclass(frozen=True, slots=True)
class TrainingHistory:
    losses: tuple[float, ...]

    @property
    def final_loss(self) -> float:
        return self.losses[-1]


class Sequential:
    """A sequential stack of differentiable layers."""

    def __init__(self, layers: list[Layer]) -> None:
        if not layers:
            raise ValueError("A model requires at least one layer")
        self.layers = layers

    def forward(self, inputs: Array, *, training: bool = False) -> Array:
        output = np.asarray(inputs, dtype=np.float64)
        for layer in self.layers:
            output = layer.forward(output, training=training)
        return output

    def backward(self, gradient: Array) -> Array:
        for layer in reversed(self.layers):
            gradient = layer.backward(gradient)
        return gradient

    def parameters_and_gradients(self) -> list[tuple[Array, Array]]:
        return [item for layer in self.layers for item in layer.parameters_and_gradients()]

    def fit(
        self,
        features: Array,
        targets: Array,
        *,
        loss: Loss,
        optimizer: Optimizer,
        epochs: int = 100,
        batch_size: int = 32,
        shuffle: bool = True,
        seed: int = 42,
        verbose: bool = False,
    ) -> TrainingHistory:
        features = np.asarray(features, dtype=np.float64)
        targets = np.asarray(targets)
        if len(features) != len(targets) or not len(features):
            raise ValueError("Features and targets require the same non-zero sample count")
        if epochs < 1 or batch_size < 1:
            raise ValueError("epochs and batch_size must be positive")
        rng = np.random.default_rng(seed)
        losses: list[float] = []

        for epoch in range(epochs):
            indices = rng.permutation(len(features)) if shuffle else np.arange(len(features))
            weighted_loss = 0.0
            for start in range(0, len(features), batch_size):
                batch_indices = indices[start : start + batch_size]
                predictions = self.forward(features[batch_indices], training=True)
                batch_loss = loss.forward(predictions, targets[batch_indices])
                weighted_loss += batch_loss * len(batch_indices)
                self.backward(loss.backward())
                optimizer.step(self.parameters_and_gradients())
            epoch_loss = weighted_loss / len(features)
            losses.append(epoch_loss)
            if verbose and (epoch == 0 or (epoch + 1) % max(1, epochs // 10) == 0):
                print(f"Epoch {epoch + 1:4d}/{epochs} | loss {epoch_loss:.6f}")
        return TrainingHistory(tuple(losses))

    def predict(self, features: Array) -> Array:
        return self.forward(features, training=False)

    def predict_classes(self, features: Array) -> np.ndarray:
        return self.predict(features).argmax(axis=1)

    def predict_probabilities(self, features: Array) -> Array:
        return SoftmaxCrossEntropy.probabilities(self.predict(features))
