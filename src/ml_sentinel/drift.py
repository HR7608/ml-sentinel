"""Input-drift scores"""

from typing import Literal, Optional

import numpy as np
from scipy.stats import chi2_contingency, ks_2samp, wasserstein_distance


def _as_2d(X: np.ndarray) -> np.ndarray:
    """Treat a 1-D array as a single feature column."""
    X = np.asarray(X)
    return X.reshape(-1, 1) if X.ndim == 1 else X


def ks_scores(X_ref: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """Two-sample Kolmogorov-Smirnov statistic for each feature."""
    X_ref, X_test = _as_2d(X_ref), _as_2d(X_test)
    return np.array([ks_2samp(X_ref[:, i], X_test[:, i])[0] for i in range(X_ref.shape[1])])


def ks_drift(X_ref: np.ndarray, X_test: np.ndarray) -> float:
    """Maximum per-feature KS statistic."""
    return float(np.max(ks_scores(X_ref, X_test)))


def psi_scores(X_ref: np.ndarray, X_test: np.ndarray, n_bins: int = 10) -> np.ndarray:
    """Population Stability Index for each feature, using reference quantile bins."""
    X_ref, X_test = _as_2d(X_ref), _as_2d(X_test)
    scores = []
    for i in range(X_ref.shape[1]):
        edges = np.percentile(X_ref[:, i], np.linspace(0, 100, n_bins + 1))
        edges[0], edges[-1] = -np.inf, np.inf
        ref_counts, _ = np.histogram(X_ref[:, i], bins=edges)
        test_counts, _ = np.histogram(X_test[:, i], bins=edges)
        p_ref = (ref_counts + 1) / (len(X_ref) + n_bins)
        p_test = (test_counts + 1) / (len(X_test) + n_bins)
        scores.append(np.sum((p_test - p_ref) * np.log(p_test / p_ref)))
    return np.array(scores)


def psi_drift(X_ref: np.ndarray, X_test: np.ndarray, n_bins: int = 10) -> float:
    """Maximum per-feature PSI."""
    return float(np.max(psi_scores(X_ref, X_test, n_bins)))


def wasserstein_scores(X_ref: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """1-D Wasserstein distance for each feature, in feature units."""
    X_ref, X_test = _as_2d(X_ref), _as_2d(X_test)
    return np.array(
        [wasserstein_distance(X_ref[:, i], X_test[:, i]) for i in range(X_ref.shape[1])]
    )


def wasserstein_drift(X_ref: np.ndarray, X_test: np.ndarray) -> float:
    """Maximum per-feature Wasserstein distance."""
    return float(np.max(wasserstein_scores(X_ref, X_test)))


def chi2_scores(X_ref: np.ndarray, X_test: np.ndarray, n_bins: int = 10) -> np.ndarray:
    """Chi-square statistic per degree of freedom for each feature."""
    X_ref, X_test = _as_2d(X_ref), _as_2d(X_test)
    scores = []
    for i in range(X_ref.shape[1]):
        combined = np.concatenate([X_ref[:, i], X_test[:, i]])
        edges = np.percentile(combined, np.linspace(0, 100, n_bins + 1))
        edges[0], edges[-1] = -np.inf, np.inf
        ref_counts, _ = np.histogram(X_ref[:, i], bins=edges)
        test_counts, _ = np.histogram(X_test[:, i], bins=edges)
        table = np.array([ref_counts, test_counts])
        table = table[:, table.sum(axis=0) > 0]  # drop empty bins
        dof = table.shape[1] - 1
        if dof < 1:
            scores.append(0.0)
            continue
        scores.append(chi2_contingency(table)[0] / dof)
    return np.array(scores)


def chi2_drift(X_ref: np.ndarray, X_test: np.ndarray, n_bins: int = 10) -> float:
    """Maximum per-feature chi-square statistic (per degree of freedom)."""
    return float(np.max(chi2_scores(X_ref, X_test, n_bins)))


def mmd_drift(
    X_ref: np.ndarray,
    X_test: np.ndarray,
    kernel: Literal["rbf", "linear"] = "rbf",
    gamma: Optional[float] = None,
    n_samples: int = 1000,
    random_state: Optional[int] = 0,
) -> float:
    """Unbiased squared Maximum Mean Discrepancy between the two samples."""
    X_ref, X_test = _as_2d(X_ref).astype(float), _as_2d(X_test).astype(float)
    rng = np.random.default_rng(random_state)
    if len(X_ref) > n_samples:
        X_ref = X_ref[rng.choice(len(X_ref), n_samples, replace=False)]
    if len(X_test) > n_samples:
        X_test = X_test[rng.choice(len(X_test), n_samples, replace=False)]
    if gamma is None:
        gamma = 1.0 / X_ref.shape[1]

    def k(A, B):
        if kernel == "linear":
            return A @ B.T
        sq = np.sum(A**2, 1)[:, None] + np.sum(B**2, 1)[None, :] - 2 * A @ B.T
        return np.exp(-gamma * sq)

    n, m = len(X_ref), len(X_test)
    K_xx, K_yy, K_xy = k(X_ref, X_ref), k(X_test, X_test), k(X_ref, X_test)
    mmd2 = (
        (K_xx.sum() - np.trace(K_xx)) / (n * (n - 1))
        + (K_yy.sum() - np.trace(K_yy)) / (m * (m - 1))
        - 2 * K_xy.sum() / (n * m)
    )
    return float(max(0.0, mmd2))


class DriftDetector:
    """Raise an alert when a drift score is above a threshold."""

    METHODS = {
        "ks": ks_drift,
        "psi": psi_drift,
        "wasserstein": wasserstein_drift,
        "chi2": chi2_drift,
        "mmd": mmd_drift,
    }

    DEFAULT_THRESHOLDS = {
        "ks": 0.10,
        "psi": 0.25,
        "wasserstein": 0.1,
        "chi2": 3.0,
        "mmd": 0.01,
    }

    def __init__(self, method: str = "ks", threshold: Optional[float] = None, **kwargs) -> None:
        if method not in self.METHODS:
            raise ValueError(f"Unknown method: {method}. Choose from {list(self.METHODS)}")
        self.method = method
        self.threshold = self.DEFAULT_THRESHOLDS[method] if threshold is None else threshold
        self.kwargs = kwargs
        self._drift_fn = self.METHODS[method]

    def score(self, X_ref: np.ndarray, X_test: np.ndarray) -> float:
        """Drift score (higher means more drift)."""
        return self._drift_fn(X_ref, X_test, **self.kwargs)

    def alert(self, X_ref: np.ndarray, X_test: np.ndarray) -> bool:
        """True if the drift score is above the threshold."""
        return bool(self.score(X_ref, X_test) > self.threshold)

    def __repr__(self):
        return f"DriftDetector(method='{self.method}', threshold={self.threshold})"
