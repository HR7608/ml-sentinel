"""Evaluation metrics for drift scores."""

from typing import Optional, Tuple

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve


def compute_correlation(
    scores: np.ndarray, degradation: np.ndarray, method: str = "pearson"
) -> Tuple[float, float]:
    """Correlation (r, p-value) between a signal and the accuracy drop."""
    if method == "pearson":
        r, p = stats.pearsonr(scores, degradation)
    elif method == "spearman":
        r, p = stats.spearmanr(scores, degradation)
    else:
        raise ValueError(f"Unknown method: {method}")
    return float(r), float(p)


def compute_roc_auc(
    scores: np.ndarray, labels: np.ndarray
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """AUROC and ROC curve (auc, fpr, tpr, thresholds). Label 1 means degraded."""
    auc = roc_auc_score(labels, scores)
    fpr, tpr, thresholds = roc_curve(labels, scores)
    return float(auc), fpr, tpr, thresholds


def compute_tpr_at_threshold(
    scores: np.ndarray, labels: np.ndarray, threshold: float
) -> Tuple[float, float]:
    """True and false positive rates of the alarm ``scores > threshold``."""
    alarm = scores > threshold
    pos, neg = labels == 1, labels == 0
    tpr = np.sum(alarm & pos) / np.sum(pos) if np.sum(pos) > 0 else 0.0
    fpr = np.sum(alarm & neg) / np.sum(neg) if np.sum(neg) > 0 else 0.0
    return float(tpr), float(fpr)


def bootstrap_ci(
    scores: np.ndarray,
    degradation: np.ndarray,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    method: str = "pearson",
    random_state: Optional[int] = 0,
) -> Tuple[float, float, float]:
    """Correlation with a percentile bootstrap interval: (r, lower, upper)."""
    rng = np.random.default_rng(random_state)
    n = len(scores)
    rs = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        r, _ = compute_correlation(scores[idx], degradation[idx], method)
        if not np.isnan(r):
            rs.append(r)
    r_point, _ = compute_correlation(scores, degradation, method)
    alpha = 1 - ci
    lo, hi = np.percentile(rs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(r_point), float(lo), float(hi)
