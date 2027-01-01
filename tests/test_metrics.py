import numpy as np
import pytest

from ml_sentinel import (
    bootstrap_ci,
    compute_correlation,
    compute_roc_auc,
    compute_tpr_at_threshold,
)


def test_correlation():
    x = np.arange(20.0)
    for method in ["pearson", "spearman"]:
        assert compute_correlation(x, 2 * x, method)[0] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        compute_correlation(x, x, "unknown")


def test_roc_auc_and_rates():
    scores = np.array([0.1, 0.4, 0.6, 0.9])
    assert compute_roc_auc(scores, np.array([0, 0, 1, 1]))[0] == 1.0
    assert compute_tpr_at_threshold(scores, np.array([0, 1, 0, 1]), 0.5) == (0.5, 0.5)


def test_bootstrap_ci():
    rng = np.random.default_rng(0)
    x = rng.normal(size=100)
    y = x + 0.5 * rng.normal(size=100)
    r, lo, hi = bootstrap_ci(x, y, n_bootstrap=200)
    assert 0.5 < lo < r < hi <= 1.0
