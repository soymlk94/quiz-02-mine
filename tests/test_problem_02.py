"""Checks for the adversarial attack problem without downloading MNIST."""

from typing import Any

import numpy as np
import pytest
from art.attacks import evasion
from numpy.typing import NDArray

import assignment.problem_02 as problem


def test_problem_02_attacks_samples_with_classifier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A small, separable MNIST-shaped dataset keeps this check fast and offline.
    x_train = np.zeros((40, 28, 28, 1), dtype=np.float32)
    x_train[20:] = 1
    y_train = np.eye(2)[np.repeat([0, 1], 20)]
    x_test = np.zeros((24, 28, 28, 1), dtype=np.float32)
    x_test[20:] = 1
    y_test = np.eye(2)[np.array([0] * 20 + [1] * 4)]
    monkeypatch.setattr(
        problem,
        "load_mnist",
        lambda: ((x_train, y_train), (x_test, y_test), 0.0, 1.0),
    )

    calls = []

    class FakeAttack:
        def __init__(self, classifier: Any, *args: Any, **kwargs: Any) -> None:
            assert isinstance(classifier.model, problem.RandomForestClassifier)
            assert classifier.predict(np.zeros((1, 28 * 28))).shape == (1, 2)
            calls.append("initialized")

        def generate(self, x: NDArray[np.float32]) -> NDArray[np.float32]:
            np.testing.assert_array_equal(x, x_test[:20].reshape(20, 28 * 28))
            calls.append("generated")
            return np.ones_like(x)

    monkeypatch.setattr(problem, "HopSkipJump", FakeAttack)
    monkeypatch.setattr(evasion, "HopSkipJump", FakeAttack)

    assert problem.problem_02() == 0.0
    assert calls == ["initialized", "generated"]
