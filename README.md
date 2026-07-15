# NumPy Neural Network

A compact, tested neural-network toolkit built from first principles with NumPy. The project emphasizes numerical stability, explicit gradient flow, reproducible experiments, and an API small enough to understand completely.

## Highlights

- Composable `Sequential` models
- Dense layers with He initialization
- ReLU, sigmoid, and tanh activations
- Numerically stable softmax cross-entropy operating directly on logits
- Mean-squared error for regression experiments
- SGD with optional momentum and Adam
- Deterministic mini-batch shuffling and injected random generators
- Clear shape validation and lifecycle errors
- Automated convergence and numerical-stability tests

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

## Run the XOR demonstration

```bash
numpy-nn-demo --epochs 1000 --seed 42
```

The original filename remains a compatible launcher:

```bash
python advanced_nn_numpy.py --epochs 1000
```

## Python API

```python
import numpy as np

from numpy_neural_network import Adam, Dense, Sequential, SoftmaxCrossEntropy, Tanh

features = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
targets = np.array([0, 1, 1, 0])
rng = np.random.default_rng(42)

model = Sequential([
    Dense(2, 8, rng),
    Tanh(),
    Dense(8, 2, rng),
])

history = model.fit(
    features,
    targets,
    loss=SoftmaxCrossEntropy(),
    optimizer=Adam(learning_rate=0.03),
    epochs=1000,
    batch_size=4,
    seed=42,
)

print(history.final_loss)
print(model.predict_classes(features))
```

The final dense layer returns logits. `SoftmaxCrossEntropy` combines stable softmax and cross-entropy during training; call `predict_probabilities` when probabilities are needed for presentation.

## Architecture

```text
numpy_neural_network/
  layers.py       # Parameters, forward passes, and local gradients
  losses.py       # Scalar objectives and prediction gradients
  optimizers.py   # Parameter update strategies
  model.py        # Training orchestration and inference
  cli.py          # Reproducible XOR demonstration
tests/            # Shape, stability, and convergence checks
```

## Development

```bash
pytest
ruff check .
```

This library is designed for education and small experiments. For production-scale workloads, automatic differentiation, accelerators, and mature ecosystem tooling make established frameworks the better choice.
