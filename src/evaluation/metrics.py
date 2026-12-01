"""Discrimination and probability calibration metrics for credit-default risk."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


DEFAULT_EPS = 1e-6


def clip_probs(y_prob: np.ndarray, eps: float = DEFAULT_EPS) -> np.ndarray:
    """Clip probabilities into (0, 1) to keep logit transforms finite."""
    arr = np.asarray(y_prob, dtype=np.float64)
    return np.clip(arr, eps, 1.0 - eps)


def prob_to_logit(y_prob: np.ndarray, eps: float = DEFAULT_EPS) -> np.ndarray:
    """Transform probabilities into log-odds after clipping."""
    return logit(clip_probs(y_prob, eps=eps))


def fit_unpenalized_logit_regression(
    logits: np.ndarray,
    y_true: np.ndarray,
    init_params: tuple[float, float] = (0.0, 1.0),
) -> tuple[float, float]:
    """Fit unpenalized logistic regression: logit(P(Y=1)) = intercept + slope * logits."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)
    if len(y) < 2 or len(np.unique(y)) < 2 or float(np.std(z)) < 1e-12:
        return (float("nan"), float("nan"))

    def objective_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        intercept, slope = params[0], params[1]
        eta = intercept + slope * z
        loss = float(np.mean(np.logaddexp(0.0, eta) - y * eta))
        diff = expit(eta) - y
        grad = np.array([np.mean(diff), np.mean(diff * z)], dtype=np.float64)
        return loss, grad

    res = minimize(
        objective_and_grad,
        x0=np.asarray(init_params, dtype=np.float64),
        jac=True,
        method="BFGS",
    )
    if not np.all(np.isfinite(res.x)):
        return (float("nan"), float("nan"))
    return (float(res.x[0]), float(res.x[1]))


def fit_calibration_intercept(
    logits: np.ndarray,
    y_true: np.ndarray,
) -> float:
    """Fit calibration-in-the-large (CITL): logit(P(Y=1)) = alpha + logits (slope fixed at 1)."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)
    if len(y) < 2 or len(np.unique(y)) < 2:
        return float("nan")

    def objective_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        alpha = params[0]
        eta = alpha + z
        loss = float(np.mean(np.logaddexp(0.0, eta) - y * eta))
        grad = np.array([np.mean(expit(eta) - y)], dtype=np.float64)
        return loss, grad

    res = minimize(
        objective_and_grad,
        x0=np.array([0.0], dtype=np.float64),
        jac=True,
        method="BFGS",
    )
    if not np.isfinite(res.x[0]):
        return float("nan")
    return float(res.x[0])


def compute_calibration_curve_bins(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Compute equal-width [0, 1] calibration bins for reliability diagrams and ECE."""
    if n_bins <= 0:
        raise ValueError("n_bins must be a positive integer.")
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_prob, dtype=np.float64)
    if len(y) != len(p):
        raise ValueError("y_true and y_prob must have identical length.")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for idx in range(n_bins):
        lower = float(edges[idx])
        upper = float(edges[idx + 1])
        if idx < n_bins - 1:
            mask = (p >= lower) & (p < upper)
        else:
            mask = (p >= lower) & (p <= upper)
        count = int(np.sum(mask))
        if count > 0:
            mean_pred = float(np.mean(p[mask]))
            obs_rate = float(np.mean(y[mask]))
            abs_gap = abs(obs_rate - mean_pred)
        else:
            mean_pred = float("nan")
            obs_rate = float("nan")
            abs_gap = float("nan")
        rows.append({
            "bin_idx": idx,
            "bin_lower": lower,
            "bin_upper": upper,
            "n": count,
            "mean_pred_pd": mean_pred,
            "obs_default_rate": obs_rate,
            "abs_gap": abs_gap,
        })
    return pd.DataFrame(rows)


def compute_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error across equal-width probability bins."""
    bins = compute_calibration_curve_bins(y_true, y_prob, n_bins=n_bins)
    total = int(bins["n"].sum())
    if total == 0:
        return float("nan")
    non_empty = bins[bins["n"] > 0]
    return float((non_empty["n"] * non_empty["abs_gap"]).sum() / total)


def compute_calibration_slope_intercept(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    eps: float = DEFAULT_EPS,
) -> tuple[float, float]:
    """Compute Van Calster et al. (2019) calibration slope and CITL intercept."""
    logits = prob_to_logit(y_prob, eps=eps)
    _, slope = fit_unpenalized_logit_regression(logits, y_true)
    intercept = fit_calibration_intercept(logits, y_true)
    return slope, intercept


def compute_discrimination_and_calibration(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
    eps: float = DEFAULT_EPS,
) -> dict[str, float | int]:
    """Compute discrimination (AUROC, PR-AUC) and calibration (Brier, ECE, Slope/Intercept, E/O)."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    if len(y) != len(p):
        raise ValueError("y_true and y_prob must have identical length.")
    if len(y) == 0:
        raise ValueError("Cannot evaluate empty prediction arrays.")
    if not np.all(np.isfinite(p)) or np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("Probabilities must be finite and within [0.0, 1.0].")

    n = int(len(y))
    n_events = int(np.sum(y))
    obs_rate = float(np.mean(y))
    mean_pred = float(np.mean(p))
    has_two_classes = len(np.unique(y)) >= 2

    auroc = float(roc_auc_score(y, p)) if has_two_classes else float("nan")
    pr_auc = float(average_precision_score(y, p)) if has_two_classes else float("nan")
    brier = float(brier_score_loss(y, p))
    ece = compute_ece(y, p, n_bins=n_bins)
    cal_slope, cal_intercept = compute_calibration_slope_intercept(y, p, eps=eps)
    eo_ratio = float(np.sum(p) / n_events) if n_events > 0 else float("nan")

    return {
        "n": n,
        "n_events": n_events,
        "obs_default_rate": obs_rate,
        "mean_pred_pd": mean_pred,
        "auroc": auroc,
        "pr_auc": pr_auc,
        "brier_score": brier,
        "ece": ece,
        "cal_slope": cal_slope,
        "cal_intercept": cal_intercept,
        "eo_ratio": eo_ratio,
    }
