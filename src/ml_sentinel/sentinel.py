"""Label-free accuracy monitoring from model confidence."""

from typing import Any, Callable, Optional

import numpy as np
from scipy.special import softmax


def _as_two_columns(predictions: np.ndarray) -> np.ndarray:
    """Turn binary probabilities, shape (n,) or (n, 1), into shape (n, 2)."""
    predictions = np.asarray(predictions)
    if predictions.ndim == 1:
        predictions = predictions.reshape(-1, 1)
    if predictions.shape[1] == 1:
        predictions = np.column_stack([1 - predictions, predictions])
    return predictions


def compute_confidence_score(predictions: np.ndarray, method: str = "max_prob") -> float:
    """Return the mean confidence; higher means more confident."""
    predictions = _as_two_columns(predictions)

    # Values outside 0..1 are raw model scores (logits): convert to probabilities
    if predictions.min() < 0 or predictions.max() > 1:
        predictions = softmax(predictions, axis=1)

    if method == "max_prob":
        confidence = np.max(predictions, axis=1)
    elif method == "entropy":
        eps = 1e-10  # avoids log(0)
        entropy = -np.sum(predictions * np.log(predictions + eps), axis=1)
        confidence = 1 - entropy / np.log(predictions.shape[1])
    elif method == "margin":
        sorted_probs = np.sort(predictions, axis=1)
        confidence = sorted_probs[:, -1] - sorted_probs[:, -2]
    else:
        raise ValueError(f"Unknown method: {method}")

    return float(np.mean(confidence))


class SentinelMonitor:
    def __init__(
        self,
        method: str = "max_prob",
        baseline_score: Optional[float] = None,
        threshold: float = 0.05,
    ):
        raise NotImplementedError

    def compute_baseline(
        self, model: Any, X: np.ndarray, predict_fn: Optional[Callable] = None
    ) -> float:
        raise NotImplementedError

    def score(self, model: Any, X: np.ndarray, predict_fn: Optional[Callable] = None) -> float:
        raise NotImplementedError

    def score_from_predictions(self, predictions: np.ndarray) -> float:
        raise NotImplementedError

    def alert(self, model: Any, X: np.ndarray, predict_fn: Optional[Callable] = None) -> bool:
        raise NotImplementedError

    def degradation_estimate(
        self, model: Any, X: np.ndarray, predict_fn: Optional[Callable] = None
    ) -> float:
        raise NotImplementedError


def atc_threshold(predictions: np.ndarray, labels: np.ndarray) -> float:
    raise NotImplementedError


def atc_accuracy(predictions: np.ndarray, threshold: float) -> float:
    raise NotImplementedError


def compute_sentinel_scores(predictions_list: list, method: str = "max_prob") -> np.ndarray:
    raise NotImplementedError


def calibration_error(predictions: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    raise NotImplementedError
