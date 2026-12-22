"""Probability calibration and threshold selection utilities."""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) with equal-width bins."""
    y_true = np.asarray(y_true).astype(float)
    y_prob = np.asarray(y_prob).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        if np.any(mask):
            conf = float(np.mean(y_prob[mask]))
            acc = float(np.mean(y_true[mask]))
            ece += (np.sum(mask) / n) * abs(acc - conf)
    return float(ece)


def fit_platt_calibrator(p_train: np.ndarray, y_train: np.ndarray) -> LogisticRegression:
    """Fit Platt scaling (sigmoid) on logit-clipped probabilities."""
    p_clip = np.clip(np.asarray(p_train), 1e-6, 1.0 - 1e-6)
    logits = np.log(p_clip / (1.0 - p_clip)).reshape(-1, 1)
    lr = LogisticRegression(C=1.0, solver="lbfgs")
    lr.fit(logits, y_train)
    return lr


def apply_platt_calibrator(cal: LogisticRegression, p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(np.asarray(p), 1e-6, 1.0 - 1e-6)
    logits = np.log(p_clip / (1.0 - p_clip)).reshape(-1, 1)
    return cal.predict_proba(logits)[:, 1]


def fit_isotonic_calibrator(p_train: np.ndarray, y_train: np.ndarray) -> IsotonicRegression:
    """Fit isotonic regression calibrator with out_of_bounds='clip'."""
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(np.asarray(p_train), y_train)
    return iso


def apply_isotonic_calibrator(cal: IsotonicRegression, p: np.ndarray) -> np.ndarray:
    return np.asarray(cal.predict(np.asarray(p)), dtype=float)
