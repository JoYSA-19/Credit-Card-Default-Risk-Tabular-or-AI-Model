"""Validation-only post-hoc probability recalibration (DEC-007)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression

if TYPE_CHECKING:
    import pandas as pd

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


def fit_subgroup_platt_scalers(
    y_val: np.ndarray,
    p_val: np.ndarray,
    val_subgroups: np.ndarray | pd.Series,
    eps: float = DEFAULT_EPS,
) -> dict[str, dict[str, float]]:
    """Fit independent validation-only Platt scalers per delinquency subgroup."""
    y = np.asarray(y_val, dtype=np.int64)
    p = np.asarray(p_val, dtype=np.float64)
    groups = np.asarray([str(g) for g in val_subgroups], dtype=object)
    if not (len(y) == len(p) == len(groups)):
        raise ValueError("y_val, p_val, and val_subgroups must have identical length.")

    params_by_group: dict[str, dict[str, float]] = {}
    for group in sorted(set(groups.tolist())):
        mask = groups == group
        y_sub = y[mask]
        if np.unique(y_sub).size < 2:
            raise ValueError(
                f"Subgroup '{group}' must contain both classes in validation predictions."
            )
        params_by_group[group] = fit_platt_scaler(y_sub, p[mask], eps=eps)
    return params_by_group


def apply_subgroup_platt_scalers(
    p: np.ndarray,
    subgroups: np.ndarray | pd.Series,
    params_by_group: dict[str, dict[str, float]],
) -> np.ndarray:
    """Apply subgroup-specific Platt parameters to raw probabilities."""
    p_arr = np.asarray(p, dtype=np.float64)
    groups = np.asarray([str(g) for g in subgroups], dtype=object)
    if len(p_arr) != len(groups):
        raise ValueError("p and subgroups must have identical length.")

    unknown = sorted(set(groups.tolist()) - set(params_by_group))
    if unknown:
        raise ValueError(
            f"Unseen subgroup labels without fitted Platt parameters: {unknown}"
        )

    calibrated = np.empty(len(p_arr), dtype=np.float64)
    for group, params in params_by_group.items():
        mask = groups == group
        if np.any(mask):
            calibrated[mask] = apply_platt_scaler(p_arr[mask], params)
    return np.clip(calibrated, 0.0, 1.0).astype(np.float64)
