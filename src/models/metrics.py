"""Image-level alert metrics and choice of the alert threshold (pure NumPy, no model needed).

mAP measures the quality of the boxes. The operator needs another answer: "does the
camera raise an alert?". One image raises an alert when its best box score reaches the
threshold, so the best score per image is enough to compute both rates below.
"""

from __future__ import annotations

import numpy as np

THRESHOLDS = np.round(np.arange(0.01, 0.96, 0.01), 2)


def alert_rate(scores: np.ndarray, threshold: float) -> float:
    """Share of images whose best score reaches the threshold (0.0 when there is no image)."""
    scores = np.asarray(scores, dtype=float)
    return float((scores >= threshold).mean()) if scores.size else 0.0


def choose_threshold(negative_scores: np.ndarray, max_false_alarm_rate: float) -> float:
    """Lowest threshold whose false-alarm rate respects the limit.

    A lower threshold always detects at least as many fires, so the lowest acceptable one
    gives the best detection rate. Call it on VAL scores only, never on TEST.
    """
    for threshold in THRESHOLDS:
        if alert_rate(negative_scores, threshold) <= max_false_alarm_rate:
            return float(threshold)
    return float(THRESHOLDS[-1])


def alert_metrics(scores: dict[str, np.ndarray], threshold: float) -> dict[str, float]:
    """`scores` holds the best score per image for: negative, positive, smoke and fire images."""
    return {
        "false_alarm_rate": alert_rate(scores["negative"], threshold),
        "fire_event_detection_rate": alert_rate(scores["positive"], threshold),
        "smoke_image_recall": alert_rate(scores["smoke"], threshold),
        "fire_image_recall": alert_rate(scores["fire"], threshold),
    }
