"""A compact neural-network toolkit implemented with NumPy."""

from .layers import Dense, ReLU, Sigmoid, Tanh
from .losses import MeanSquaredError, SoftmaxCrossEntropy
from .model import Sequential
from .optimizers import Adam, StochasticGradientDescent

__all__ = [
    "Adam",
    "Dense",
    "MeanSquaredError",
    "ReLU",
    "Sequential",
    "Sigmoid",
    "SoftmaxCrossEntropy",
    "StochasticGradientDescent",
    "Tanh",
]

__version__ = "1.0.0"
