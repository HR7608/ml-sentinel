"""Evaluation metrics for drift scores. Owner: Person A."""

from typing import Optional, Tuple

import numpy as np


def compute_correlation(
    scores: np.ndarray, degradation: np.ndarray, method: str = "pearson"
) -> Tuple[float, float]:
    raise NotImplementedError


def compute_roc_auc(
    scores: np.ndarray, labels: np.ndarray
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    raise NotImplementedError


def compute_tpr_at_threshold(
    scores: np.ndarray, labels: np.ndarray, threshold: float
) -> Tuple[float, float]:
    raise NotImplementedError


def bootstrap_ci(
    scores: np.ndarray,
    degradation: np.ndarray,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    method: str = "pearson",
    random_state: Optional[int] = 0,
) -> Tuple[float, float, float]:
    raise NotImplementedError
