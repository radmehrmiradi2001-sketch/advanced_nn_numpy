import numpy as np

from numpy_neural_network import Adam, Dense, Sequential, SoftmaxCrossEntropy, Tanh


def test_xor_training_converges() -> None:
    features = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    targets = np.array([0, 1, 1, 0])
    rng = np.random.default_rng(7)
    model = Sequential([Dense(2, 8, rng), Tanh(), Dense(8, 2, rng)])
    history = model.fit(
        features,
        targets,
        loss=SoftmaxCrossEntropy(),
        optimizer=Adam(learning_rate=0.03),
        epochs=600,
        batch_size=4,
        seed=7,
    )
    assert history.final_loss < 0.02
    assert np.array_equal(model.predict_classes(features), targets)
