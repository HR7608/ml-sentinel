import numpy as np

from ml_sentinel import (
    chi2_scores,
    ks_drift,
    ks_scores,
    psi_drift,
    psi_scores,
    wasserstein_scores,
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
