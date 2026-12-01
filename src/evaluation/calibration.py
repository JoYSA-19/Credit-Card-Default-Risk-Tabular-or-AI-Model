"""Validation-only post-hoc probability recalibration (DEC-007)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression

from src.evaluation.metrics import (
    DEFAULT_EPS,
    fit_unpenalized_logit_regression,
    prob_to_logit,
)


def fit_platt_scaler(
    y_val: np.ndarray,
    p_val: np.ndarray,
    eps: float = DEFAULT_EPS,
) -> dict[str, float]:
    """Fit Platt scaling (unpenalized logistic regression on logit(p_val)) strictly on val."""
    logits = prob_to_logit(p_val, eps=eps)
    intercept, slope = fit_unpenalized_logit_regression(logits, y_val)
    if not (np.isfinite(intercept) and np.isfinite(slope)):
        raise ValueError("Platt scaling failed to converge on validation predictions.")
    return {"intercept": intercept, "slope": slope, "eps": float(eps)}


def apply_platt_scaler(p: np.ndarray, params: dict[str, float]) -> np.ndarray:
    """Apply fitted Platt scaling parameters to raw probabilities."""
    eps = float(params.get("eps", DEFAULT_EPS))
    logits = prob_to_logit(p, eps=eps)
    calibrated = expit(float(params["intercept"]) + float(params["slope"]) * logits)
    return np.clip(calibrated, 0.0, 1.0).astype(np.float64)


def fit_isotonic_calibrator(
    y_val: np.ndarray,
    p_val: np.ndarray,
) -> IsotonicRegression:
    """Fit non-parametric Isotonic Regression strictly on validation predictions."""
    y = np.asarray(y_val, dtype=np.float64)
    p = np.asarray(p_val, dtype=np.float64)
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(p, y)
    return iso


def apply_isotonic_calibrator(
    p: np.ndarray,
    calibrator: IsotonicRegression,
) -> np.ndarray:
    """Apply fitted Isotonic Regression calibrator and clip to [0, 1]."""
    preds = calibrator.predict(np.asarray(p, dtype=np.float64))
    return np.clip(preds, 0.0, 1.0).astype(np.float64)


def recalibrate_predictions(
    y_val: np.ndarray,
    p_val: np.ndarray,
    p_test: np.ndarray,
    eps: float = DEFAULT_EPS,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Fit Platt & Isotonic on validation predictions and return raw + recalibrated test probs."""
    p_val_arr = np.asarray(p_val, dtype=np.float64)
    p_test_arr = np.asarray(p_test, dtype=np.float64)

    platt_params = fit_platt_scaler(y_val, p_val_arr, eps=eps)
    p_test_platt = apply_platt_scaler(p_test_arr, platt_params)

    iso_calibrator = fit_isotonic_calibrator(y_val, p_val_arr)
    p_test_iso = apply_isotonic_calibrator(p_test_arr, iso_calibrator)

    variants = {
        "raw": p_test_arr,
        "platt": p_test_platt,
        "isotonic": p_test_iso,
    }
    metadata = {
        "platt": platt_params,
        "isotonic": {
            "n_thresholds": int(len(iso_calibrator.X_thresholds_)),
        },
    }
    return variants, metadata
