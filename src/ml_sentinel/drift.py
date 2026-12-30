"""Input-drift scores. Owner: Person A."""

from typing import Literal, Optional

import numpy as np


def ks_scores(X_ref: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    raise NotImplementedError


def ks_drift(X_ref: np.ndarray, X_test: np.ndarray) -> float:
    raise NotImplementedError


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
