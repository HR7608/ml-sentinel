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
    """Detect degradation as a drop in mean confidence from a baseline."""

    def __init__(
        self,
        method: str = "max_prob",
        baseline_score: Optional[float] = None,
        threshold: float = 0.05,
    ):
        self.method = method
        self.baseline_score = baseline_score
        self.threshold = threshold

    def compute_baseline(
        self, model: Any, X: np.ndarray, predict_fn: Optional[Callable] = None
    ) -> float:
        """Save and return the confidence on trusted data."""
        self.baseline_score = self.score(model, X, predict_fn)
        return self.baseline_score

    def score(self, model: Any, X: np.ndarray, predict_fn: Optional[Callable] = None) -> float:
        """Return the model's confidence on X."""
        predictions = self._get_predictions(model, X, predict_fn)
        return self.score_from_predictions(predictions)

    def score_from_predictions(self, predictions: np.ndarray) -> float:
        """Return the confidence for predictions you already have."""
        return compute_confidence_score(predictions, self.method)

    def alert(self, model: Any, X: np.ndarray, predict_fn: Optional[Callable] = None) -> bool:
        """Return True if confidence dropped by more than the threshold."""
        return self.degradation_estimate(model, X, predict_fn) > self.threshold

    def degradation_estimate(
        self, model: Any, X: np.ndarray, predict_fn: Optional[Callable] = None
    ) -> float:
        """Return baseline minus current confidence (positive means worse)."""
        if self.baseline_score is None:
            raise ValueError("Baseline score not set. Call compute_baseline() first.")
        return self.baseline_score - self.score(model, X, predict_fn)

    def _get_predictions(
        self, model: Any, X: np.ndarray, predict_fn: Optional[Callable] = None
    ) -> np.ndarray:
        if predict_fn is not None:
            return predict_fn(X)
        if hasattr(model, "predict_proba"):
            return model.predict_proba(X)
        if hasattr(model, "predict"):
            return model.predict(X)
        raise ValueError("Model needs predict_proba or predict, or pass predict_fn.")

    def __repr__(self):
        return (
            f"SentinelMonitor(method='{self.method}', "
            f"baseline={self.baseline_score}, threshold={self.threshold})"
        )


def atc_threshold(predictions: np.ndarray, labels: np.ndarray) -> float:
    """Find the confidence cut-off using data that has correct answers."""
    predictions = _as_two_columns(predictions)
    confidences = np.max(predictions, axis=1)
    accuracy = np.mean(np.argmax(predictions, axis=1) == labels)
    return float(np.quantile(confidences, 1.0 - accuracy))


def atc_accuracy(predictions: np.ndarray, threshold: float) -> float:
    """Estimate accuracy: the share of confidences above the cut-off."""
    predictions = _as_two_columns(predictions)
    return float(np.mean(np.max(predictions, axis=1) > threshold))


def compute_sentinel_scores(predictions_list: list, method: str = "max_prob") -> np.ndarray:
    """Return one confidence score for each set of predictions."""
    return np.array([compute_confidence_score(p, method) for p in predictions_list])


def calibration_error(predictions: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Return the Expected Calibration Error (0 is perfect)."""
    predictions = _as_two_columns(predictions)
    confidences = np.max(predictions, axis=1)
    accuracies = (np.argmax(predictions, axis=1) == labels).astype(float)

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        if in_bin.sum() > 0:
            gap = np.abs(accuracies[in_bin].mean() - confidences[in_bin].mean())
            ece += in_bin.sum() * gap

    return float(ece / len(labels))
