"""Checks for the LIME explanation problem."""

from types import SimpleNamespace

import numpy as np
import pytest
from lime.lime_tabular import LimeTabularExplainer

from assignment.problem_01 import problem_01


def test_problem_01_returns_expected_feature_key() -> None:
    # Dataset generation and LIME both draw from NumPy's global random state.
    state = np.random.get_state()
    try:
        np.random.seed(42)
        assert problem_01() == 1
    finally:
        np.random.set_state(state)


def test_problem_01_uses_feature_weights_within_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Class 1's smallest absolute weight belongs to the third feature.
    explanation = SimpleNamespace(local_exp={1: [(0, -0.8), (2, -0.01)]})
    monkeypatch.setattr(
        LimeTabularExplainer,
        "explain_instance",
        lambda *args, **kwargs: explanation,
    )
    assert problem_01() == 3
