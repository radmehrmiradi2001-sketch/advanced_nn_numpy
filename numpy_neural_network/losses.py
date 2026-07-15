from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from .layers import Array


class Loss(ABC):
    @abstractmethod
    def forward(self, predictions: Array, targets: Array) -> float: ...

    @abstractmethod
    def backward(self) -> Array: ...


class MeanSquaredError(Loss):
    def __init__(self) -> None:
        self._difference: Array | None = None

    def forward(self, predictions: Array, targets: Array) -> float:
        if predictions.shape != targets.shape:
            raise ValueError("Predictions and targets must have matching shapes")
        self._difference = predictions - targets
        return float(np.mean(self._difference**2))

    def backward(self) -> Array:
        if self._difference is None:
            raise RuntimeError("forward must be called before backward")
        return 2.0 * self._difference / self._difference.size


class SoftmaxCrossEntropy(Loss):
    """Numerically stable softmax and cross-entropy operating on logits."""

    def __init__(self) -> None:
        self._probabilities: Array | None = None
        self._targets: Array | None = None

    def forward(self, logits: Array, targets: Array) -> float:
        if logits.ndim != 2:
            raise ValueError("Logits must have shape (batch, classes)")
        labels = self._labels(targets, logits.shape[1])
        if len(labels) != len(logits):
            raise ValueError("Targets must contain one label per sample")
        shifted = logits - logits.max(axis=1, keepdims=True)
        exponentials = np.exp(shifted)
        probabilities = exponentials / exponentials.sum(axis=1, keepdims=True)
        self._probabilities = probabilities
        self._targets = labels
        negative_log_likelihood = -np.log(
            np.clip(probabilities[np.arange(len(labels)), labels], 1e-12, 1.0)
        )
        return float(negative_log_likelihood.mean())

    def backward(self) -> Array:
        if self._probabilities is None or self._targets is None:
            raise RuntimeError("forward must be called before backward")
        gradient = self._probabilities.copy()
        gradient[np.arange(len(self._targets)), self._targets] -= 1.0
        return gradient / len(self._targets)

    @staticmethod
    def probabilities(logits: Array) -> Array:
        shifted = logits - logits.max(axis=1, keepdims=True)
        exponentials = np.exp(shifted)
        return exponentials / exponentials.sum(axis=1, keepdims=True)

    @staticmethod
    def _labels(targets: Array, class_count: int) -> np.ndarray:
        if targets.ndim == 1:
            labels = targets.astype(np.int64)
        elif targets.ndim == 2 and targets.shape[1] == class_count:
            labels = targets.argmax(axis=1)
        else:
            raise ValueError("Targets must be class indices or one-hot encoded rows")
        if np.any(labels < 0) or np.any(labels >= class_count):
            raise ValueError("A target label is outside the class range")
        return labels
