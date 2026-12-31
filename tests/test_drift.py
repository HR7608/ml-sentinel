import numpy as np
import pytest

from ml_sentinel import (
    chi2_scores,
    ks_drift,
    ks_scores,
    psi_drift,
    psi_scores,
    wasserstein_scores,
    DriftDetector,
    mmd_drift,
)


def test_ks_identical_is_zero():
    X = np.random.default_rng(0).normal(size=(500, 3))
    assert ks_drift(X, X) == 0.0


def test_ks_finds_the_shifted_feature():
    X_ref = np.random.default_rng(0).normal(size=(500, 3))
    X_test = X_ref.copy()
    X_test[:, 1] += 2.0
    scores = ks_scores(X_ref, X_test)
    assert scores[1] > 0.5
    assert scores[0] == scores[2] == 0.0


def test_ks_accepts_1d_input():
    x = np.arange(100.0)
    assert ks_scores(x, x).shape == (1,)


def test_psi_finds_the_shifted_feature():
    X_ref = np.random.default_rng(0).normal(size=(500, 3))
    X_test = X_ref.copy()
    X_test[:, 1] += 2.0
    scores = psi_scores(X_ref, X_test)
    assert scores[1] > 0.25
    assert scores[0] == scores[2] == 0.0
    assert psi_drift(X_ref, X_test) == scores[1]


def test_wasserstein_and_chi2_find_the_shifted_feature():
    X_ref = np.random.default_rng(0).normal(size=(500, 3))
    X_test = X_ref.copy()
    X_test[:, 1] += 2.0
    assert np.allclose(wasserstein_scores(X_ref, X_test), [0.0, 2.0, 0.0])
    scores = chi2_scores(X_ref, X_test)
    assert scores[1] > 3.0
    assert scores[0] == scores[2] == 0.0


def test_mmd_detects_shift_and_is_reproducible():
    rng = np.random.default_rng(0)
    X_ref, X_test = rng.normal(size=(500, 3)), rng.normal(2.0, 1.0, size=(500, 3))
    assert mmd_drift(X_ref, X_ref) == 0.0
    first = mmd_drift(X_ref, X_test, n_samples=200)
    assert first > 0.05
    assert first == mmd_drift(X_ref, X_test, n_samples=200)


def test_drift_detector():
    X = np.random.default_rng(0).normal(size=(500, 3))
    for method in DriftDetector.METHODS:
        assert DriftDetector(method).alert(X, X + 2.0)
    assert not DriftDetector("ks").alert(X, X)
    assert DriftDetector("ks", threshold=0).threshold == 0
    with pytest.raises(ValueError):
        DriftDetector("unknown")
