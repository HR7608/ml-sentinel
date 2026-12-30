"""
ML Sentinel: label-free monitoring of model accuracy under distribution shift.

Replication of https://github.com/krishdef7/ml-sentinel by Krish Garg,
made with his permission.
"""

__version__ = "1.1.0"
__author__ = "Krish Garg"

from .drift import (
    DriftDetector,
    chi2_drift,
    chi2_scores,
    ks_drift,
    ks_scores,
    mmd_drift,
    psi_drift,
    psi_scores,
    wasserstein_drift,
    wasserstein_scores,
)
from .sentinel import (
    SentinelMonitor,
    atc_accuracy,
    atc_threshold,
    calibration_error,
    compute_confidence_score,
)
from .metrics import (
    bootstrap_ci,
    compute_correlation,
    compute_roc_auc,
    compute_tpr_at_threshold,
)

__all__ = [
    # Input drift
    "DriftDetector",
    "ks_drift",
    "ks_scores",
    "psi_drift",
    "psi_scores",
    "wasserstein_drift",
    "wasserstein_scores",
    "chi2_drift",
    "chi2_scores",
    "mmd_drift",
    # Label-free accuracy estimation
    "SentinelMonitor",
    "compute_confidence_score",
    "atc_threshold",
    "atc_accuracy",
    "calibration_error",
    # Metrics
    "compute_correlation",
    "compute_roc_auc",
    "compute_tpr_at_threshold",
    "bootstrap_ci",
]
