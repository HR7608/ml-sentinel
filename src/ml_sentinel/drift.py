"""Input-drift scores"""

from typing import Literal, Optional

import numpy as np
from scipy.stats import ks_2samp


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
    raise NotImplementedError


def psi_drift(X_ref: np.ndarray, X_test: np.ndarray, n_bins: int = 10) -> float:
    raise NotImplementedError


def wasserstein_scores(X_ref: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    raise NotImplementedError


def wasserstein_drift(X_ref: np.ndarray, X_test: np.ndarray) -> float:
    raise NotImplementedError


def chi2_scores(X_ref: np.ndarray, X_test: np.ndarray, n_bins: int = 10) -> np.ndarray:
    raise NotImplementedError


def chi2_drift(X_ref: np.ndarray, X_test: np.ndarray, n_bins: int = 10) -> float:
    raise NotImplementedError


def mmd_drift(
    X_ref: np.ndarray,
    X_test: np.ndarray,
    kernel: Literal["rbf", "linear"] = "rbf",
    gamma: Optional[float] = None,
    n_samples: int = 1000,
    random_state: Optional[int] = 0,
) -> float:
    raise NotImplementedError


class DriftDetector:
    def __init__(self, method: str = "ks", threshold: Optional[float] = None, **kwargs) -> None:
        raise NotImplementedError

    def score(self, X_ref: np.ndarray, X_test: np.ndarray) -> float:
        raise NotImplementedError

    def alert(self, X_ref: np.ndarray, X_test: np.ndarray) -> bool:
        raise NotImplementedError
