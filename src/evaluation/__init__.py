"""Evaluation, post-hoc recalibration, subgroup stratification, and Expected Loss utilities."""

from src.evaluation.calibration import (
    apply_isotonic_calibrator,
    apply_platt_scaler,
    fit_isotonic_calibrator,
    fit_platt_scaler,
    recalibrate_predictions,
)
from src.evaluation.metrics import (
    clip_probs,
    compute_calibration_curve_bins,
    compute_calibration_slope_intercept,
    compute_discrimination_and_calibration,
    compute_ece,
    prob_to_logit,
)
from src.evaluation.subgroups import (
    assign_binary_subgroups,
    assign_three_tier_subgroups,
    compute_expected_loss,
    evaluate_portfolio_el,
    evaluate_subgroups,
)

__all__ = [
    "apply_isotonic_calibrator",
    "apply_platt_scaler",
    "assign_binary_subgroups",
    "assign_three_tier_subgroups",
    "clip_probs",
    "compute_calibration_curve_bins",
    "compute_calibration_slope_intercept",
    "compute_discrimination_and_calibration",
    "compute_ece",
    "compute_expected_loss",
    "evaluate_portfolio_el",
    "evaluate_subgroups",
    "fit_isotonic_calibrator",
    "fit_platt_scaler",
    "prob_to_logit",
    "recalibrate_predictions",
]
