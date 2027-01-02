import numpy as np
import pytest

from ml_sentinel.sentinel import (
    SentinelMonitor,
    atc_accuracy,
    atc_threshold,
    compute_confidence_score,
    calibration_error,
    compute_sentinel_scores,
)


def test_1d_binary_is_many_samples():
    score = compute_confidence_score(np.array([0.9, 0.2, 0.6]))
    assert score == pytest.approx((0.9 + 0.8 + 0.6) / 3)


def test_2d_probabilities():
    probs = np.array([[0.9, 0.1], [0.4, 0.6]])
    assert compute_confidence_score(probs) == pytest.approx(0.75)


def test_unknown_method():
    with pytest.raises(ValueError):
        compute_confidence_score(np.array([[0.9, 0.1]]), method="nope")


class FakeModel:
    def predict_proba(self, X):
        return X


def test_monitor_alerts_on_confidence_drop():
    monitor = SentinelMonitor()
    good = np.array([[0.9, 0.1], [0.1, 0.9]])
    worse = np.array([[0.6, 0.4], [0.4, 0.6]])

    assert monitor.compute_baseline(FakeModel(), good) == pytest.approx(0.9)
    assert monitor.degradation_estimate(FakeModel(), worse) == pytest.approx(0.3)
    assert monitor.alert(FakeModel(), worse)
    assert not monitor.alert(FakeModel(), good)


def test_alert_without_baseline():
    with pytest.raises(ValueError):
        SentinelMonitor().alert(FakeModel(), np.array([[0.9, 0.1]]))


def test_atc_matches_source_accuracy():
    probs = np.array([0.9, 0.2, 0.7, 0.6])
    labels = np.array([1, 0, 1, 0])  # the model gets 3 of 4 right

    threshold = atc_threshold(probs, labels)

    assert threshold == pytest.approx(0.675)
    assert atc_accuracy(probs, threshold) == pytest.approx(0.75)


def test_calibration_error_with_1d_input():
    probs = np.array([0.9, 0.2, 0.7, 0.6])
    labels = np.array([1, 0, 1, 0])

    assert calibration_error(probs, labels) == pytest.approx(0.3)


def test_scores_for_several_sets():
    sets = [np.array([[0.9, 0.1]]), np.array([[0.6, 0.4]])]

    assert compute_sentinel_scores(sets) == pytest.approx([0.9, 0.6])
