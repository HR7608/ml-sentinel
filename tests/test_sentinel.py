import numpy as np
import pytest

from ml_sentinel.sentinel import compute_confidence_score


def test_1d_binary_is_many_samples():
    score = compute_confidence_score(np.array([0.9, 0.2, 0.6]))
    assert score == pytest.approx((0.9 + 0.8 + 0.6) / 3)


def test_2d_probabilities():
    probs = np.array([[0.9, 0.1], [0.4, 0.6]])
    assert compute_confidence_score(probs) == pytest.approx(0.75)


def test_unknown_method():
    with pytest.raises(ValueError):
        compute_confidence_score(np.array([[0.9, 0.1]]), method="nope")