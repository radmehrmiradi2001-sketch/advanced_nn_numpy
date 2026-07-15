from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from .layers import Array

ParameterGradient = tuple[Array, Array]


class Optimizer(ABC):
    @abstractmethod
    def step(self, parameters: list[ParameterGradient]) -> None: ...


class StochasticGradientDescent(Optimizer):
    def __init__(self, learning_rate: float = 0.01, momentum: float = 0.0) -> None:
        if learning_rate <= 0 or not 0 <= momentum < 1:
            raise ValueError("learning_rate must be positive and momentum in [0, 1)")
        self.learning_rate = learning_rate
        self.momentum = momentum
        self._velocities: dict[int, Array] = {}

    def step(self, parameters: list[ParameterGradient]) -> None:
        for parameter, gradient in parameters:
            velocity = self._velocities.setdefault(id(parameter), np.zeros_like(parameter))
            velocity *= self.momentum
            velocity -= self.learning_rate * gradient
            parameter += velocity


class Adam(Optimizer):
    def __init__(
        self,
        learning_rate: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
    ) -> None:
        if learning_rate <= 0 or not 0 <= beta1 < 1 or not 0 <= beta2 < 1:
            raise ValueError("Invalid Adam hyperparameters")
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self._step = 0
        self._first_moment: dict[int, Array] = {}
        self._second_moment: dict[int, Array] = {}

    def step(self, parameters: list[ParameterGradient]) -> None:
        self._step += 1
        for parameter, gradient in parameters:
            key = id(parameter)
            first = self._first_moment.setdefault(key, np.zeros_like(parameter))
            second = self._second_moment.setdefault(key, np.zeros_like(parameter))
            first *= self.beta1
            first += (1.0 - self.beta1) * gradient
            second *= self.beta2
            second += (1.0 - self.beta2) * gradient**2
            corrected_first = first / (1.0 - self.beta1**self._step)
            corrected_second = second / (1.0 - self.beta2**self._step)
            parameter -= self.learning_rate * corrected_first / (
                np.sqrt(corrected_second) + self.epsilon
            )
