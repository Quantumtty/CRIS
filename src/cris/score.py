"""Risk score calculation and banding (replaces legacy confidence * 0.95)."""

from __future__ import annotations

import numpy as np


def compute_risk_score(calibrated_prob: np.ndarray | float) -> np.ndarray | float:
    """Risk score = 100 * calibrated P(fraud), bounded in [0, 100]."""
    arr = np.clip(np.asarray(calibrated_prob, dtype=float), 0.0, 1.0) * 100.0
    if np.ndim(calibrated_prob) == 0:
        return float(arr)
    return arr


def assign_risk_band(
    risk_score: float,
    review_threshold: float,
    high_threshold: float,
) -> str:
    """Assign Low / Review / High band from validation-derived score thresholds (0-100)."""
    if risk_score >= high_threshold:
        return "High"
    if risk_score >= review_threshold:
        return "Review"
    return "Low"
