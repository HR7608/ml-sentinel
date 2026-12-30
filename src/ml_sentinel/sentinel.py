"""Label-free accuracy estimation. Owner: Person B."""

from typing import Any, Callable, Optional

import numpy as np


def compute_confidence_score(predictions: np.ndarray, method: str = "max_prob") -> float:
    raise NotImplementedError


class SentinelMonitor:
    def __init__(
        self,
        method: str = "max_prob",
        baseline_score: Optional[float] = None,
        threshold: float = 0.05,
    ) -> None:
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
