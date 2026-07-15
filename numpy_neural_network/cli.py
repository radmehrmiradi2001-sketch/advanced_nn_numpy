from __future__ import annotations

import argparse

import numpy as np

from .layers import Dense, Tanh
from .losses import SoftmaxCrossEntropy
from .model import Sequential
from .optimizers import Adam


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a NumPy neural network on XOR.")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    features = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)
    targets = np.array([0, 1, 1, 0])
    rng = np.random.default_rng(args.seed)
    model = Sequential([Dense(2, 8, rng), Tanh(), Dense(8, 2, rng)])
    history = model.fit(
        features,
        targets,
        loss=SoftmaxCrossEntropy(),
        optimizer=Adam(learning_rate=0.03),
        epochs=args.epochs,
        batch_size=4,
        seed=args.seed,
        verbose=not args.quiet,
    )
    predictions = model.predict_classes(features)
    accuracy = float(np.mean(predictions == targets))
    print(f"Final loss: {history.final_loss:.6f}")
    print(f"Training accuracy: {accuracy:.1%}")
    print(f"Predictions: {predictions.tolist()}")


if __name__ == "__main__":
    main()
