"""Delinquency subgroup risk stratification and illustrative Expected Loss analysis."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.evaluation.metrics import compute_discrimination_and_calibration


BINARY_SUBGROUP_ORDER = ("recent_delinquency", "no_recent_delinquency")
THREE_TIER_SUBGROUP_ORDER = (
    "never_delinquent",
    "past_only_delinquent",
    "currently_delinquent",
)
DEFAULT_PAY_COLS = ("PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6")


def assign_binary_subgroups(df: pd.DataFrame) -> pd.Series:
    """Assign DEC-008 binary delinquency subgroups using PAY_0 >= 1 vs PAY_0 <= 0."""
    if "PAY_0" not in df.columns:
        raise KeyError("DataFrame must include 'PAY_0' for binary subgroup assignment.")
    pay_0 = df["PAY_0"].to_numpy()
    if np.any(~np.isfinite(pay_0)):
        raise ValueError("PAY_0 contains non-finite values.")
    labels = np.where(pay_0 >= 1, "recent_delinquency", "no_recent_delinquency")
    return pd.Series(labels, index=df.index, name="subgroup")


def assign_three_tier_subgroups(
    df: pd.DataFrame,
    pay_cols: Sequence[str] = DEFAULT_PAY_COLS,
) -> pd.Series:
    """Assign DEC-008 3-tier delinquency trajectory subgroups."""
    cols = list(pay_cols)
    missing = [col for col in cols if col not in df.columns]
    if missing:
        raise KeyError(f"DataFrame missing repayment columns: {missing}")
    if "PAY_0" not in cols:
        raise ValueError("pay_cols must include 'PAY_0'.")

    past_cols = [col for col in cols if col != "PAY_0"]
    pay_0 = df["PAY_0"].to_numpy()
    all_max = df[cols].to_numpy().max(axis=1)
    past_max = df[past_cols].to_numpy().max(axis=1) if past_cols else pay_0

    conditions = [
        pay_0 >= 1,
        (pay_0 <= 0) & (past_max >= 1),
        all_max <= 0,
    ]
    choices = [
        "currently_delinquent",
        "past_only_delinquent",
        "never_delinquent",
    ]
    assigned = np.select(conditions, choices, default="")
    if np.any(assigned == ""):
        raise ValueError("Three-tier subgroup assignment failed to classify all rows.")
    return pd.Series(assigned, index=df.index, name="subgroup")


def compute_expected_loss(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    ead: np.ndarray,
    lgd: float = 0.80,
    clamp_min: float = 0.0,
) -> dict[str, float]:
    """Compute illustrative Expected Loss (EL = PD * LGD * EAD) vs realized loss."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_prob, dtype=np.float64)
    exposure = np.maximum(np.asarray(ead, dtype=np.float64), float(clamp_min))
    if not (len(y) == len(p) == len(exposure)):
        raise ValueError("y_true, y_prob, and ead must have identical length.")

    total_ead = float(np.sum(exposure))
    pred_el = float(np.sum(p * float(lgd) * exposure))
    realized_loss = float(np.sum(y * float(lgd) * exposure))
    el_abs_error = pred_el - realized_loss
    el_pct_error = (
        float(100.0 * el_abs_error / realized_loss)
        if realized_loss > 0.0
        else float("nan")
    )
    return {
        "lgd": float(lgd),
        "total_ead": total_ead,
        "pred_el": pred_el,
        "realized_loss": realized_loss,
        "el_abs_error": el_abs_error,
        "el_pct_error": el_pct_error,
    }


def evaluate_portfolio_el(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    """Compute portfolio Expected Loss for primary (BILL_AMT1) and secondary (LIMIT_BAL) EAD."""
    el_cfg = config["evaluation"]["expected_loss"]
    lgd = float(el_cfg["lgd_illustrative"])
    clamp_min = float(el_cfg["clamp_ead_min"])
    primary_col = str(el_cfg["primary_ead_col"])
    secondary_col = str(el_cfg["secondary_ead_col"])

    rows: list[dict[str, Any]] = []
    for ead_type, col in (
        ("primary_bill_amt1", primary_col),
        ("secondary_limit_bal", secondary_col),
    ):
        el_stats = compute_expected_loss(
            y_true=y_true,
            y_prob=y_prob,
            ead=df[col].to_numpy(),
            lgd=lgd,
            clamp_min=clamp_min,
        )
        rows.append({
            "ead_type": ead_type,
            "ead_col": col,
            **el_stats,
        })
    return rows


def evaluate_subgroups(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    scheme: str,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Compute subgroup discrimination, calibration, and EL metrics."""
    n_bins = int(config["evaluation"]["n_bins"])
    pay_cols = config["preprocessing"]["pay_cols"]
    el_cfg = config["evaluation"]["expected_loss"]
    lgd = float(el_cfg["lgd_illustrative"])
    clamp_min = float(el_cfg["clamp_ead_min"])
    primary_col = str(el_cfg["primary_ead_col"])
    secondary_col = str(el_cfg["secondary_ead_col"])

    if scheme == "binary":
        labels = assign_binary_subgroups(df)
        order = BINARY_SUBGROUP_ORDER
    elif scheme == "three_tier":
        labels = assign_three_tier_subgroups(df, pay_cols=pay_cols)
        order = THREE_TIER_SUBGROUP_ORDER
    else:
        raise ValueError(f"Unsupported subgroup scheme '{scheme}'.")

    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.asarray(y_prob, dtype=np.float64)
    rows: list[dict[str, Any]] = []
    for subgroup_name in order:
        mask = (labels == subgroup_name).to_numpy()
        if not np.any(mask):
            continue
        metrics = compute_discrimination_and_calibration(
            y_arr[mask],
            p_arr[mask],
            n_bins=n_bins,
        )
        el_bill = compute_expected_loss(
            y_arr[mask],
            p_arr[mask],
            df.loc[mask, primary_col].to_numpy(),
            lgd=lgd,
            clamp_min=clamp_min,
        )
        el_limit = compute_expected_loss(
            y_arr[mask],
            p_arr[mask],
            df.loc[mask, secondary_col].to_numpy(),
            lgd=lgd,
            clamp_min=clamp_min,
        )
        rows.append({
            "scheme": scheme,
            "subgroup": subgroup_name,
            **metrics,
            "total_ead_bill": el_bill["total_ead"],
            "pred_el_bill": el_bill["pred_el"],
            "realized_loss_bill": el_bill["realized_loss"],
            "el_abs_error_bill": el_bill["el_abs_error"],
            "el_pct_error_bill": el_bill["el_pct_error"],
            "total_ead_limit": el_limit["total_ead"],
            "pred_el_limit": el_limit["pred_el"],
            "realized_loss_limit": el_limit["realized_loss"],
            "el_abs_error_limit": el_limit["el_abs_error"],
            "el_pct_error_limit": el_limit["el_pct_error"],
        })
    return pd.DataFrame(rows)
