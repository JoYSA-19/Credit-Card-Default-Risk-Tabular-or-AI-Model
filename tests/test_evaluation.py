"""Unit and integration tests for src/evaluation/ and src/viz/."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from src.evaluation.calibration import (
    apply_subgroup_platt_scalers,
    fit_subgroup_platt_scalers,
    recalibrate_predictions,
)
from src.evaluation.metrics import (
    compute_calibration_curve_bins,
    compute_calibration_slope_intercept,
    compute_discrimination_and_calibration,
    compute_ece,
)
from src.evaluation.run_eval import run_evaluation
from src.evaluation.subgroups import (
    assign_binary_subgroups,
    assign_three_tier_subgroups,
    compute_expected_loss,
    evaluate_subgroups,
)
from src.viz.plots import generate_all_figures


def test_calibration_metrics_and_bin_boundaries():
    rng = np.random.default_rng(7)
    logits = rng.normal(0.0, 1.2, size=2000)
    probs = expit(logits)
    y_true = rng.binomial(1, probs)

    metrics = compute_discrimination_and_calibration(y_true, probs, n_bins=10)
    assert 0.65 < metrics["auroc"] < 0.90
    assert 0.0 <= metrics["ece"] < 0.04
    assert 0.85 < metrics["cal_slope"] < 1.15
    assert abs(metrics["cal_intercept"]) < 0.15
    assert abs(metrics["eo_ratio"] - 1.0) < 0.08

    # Overconfident probabilities: slope < 1, higher ECE
    overconf = expit(2.5 * logits)
    slope_oc, _ = compute_calibration_slope_intercept(y_true, overconf)
    assert slope_oc < 0.6
    assert compute_ece(y_true, overconf, n_bins=10) > metrics["ece"]

    # Boundary probability 1.0 must be captured in the final bin
    bins = compute_calibration_curve_bins(
        np.array([0, 1, 1]), np.array([0.0, 0.5, 1.0]), n_bins=10
    )
    assert bins["n"].sum() == 3
    assert bins.iloc[-1]["n"] == 1


def test_recalibration_val_only_improves_shift_and_preserves_auroc():
    rng = np.random.default_rng(123)
    raw_logits_val = rng.normal(-1.0, 1.0, size=1000)
    true_probs_val = expit(0.7 * raw_logits_val + 0.8)
    y_val = rng.binomial(1, true_probs_val)
    p_val = expit(raw_logits_val)

    raw_logits_test = rng.normal(-1.0, 1.0, size=1500)
    true_probs_test = expit(0.7 * raw_logits_test + 0.8)
    y_test = rng.binomial(1, true_probs_test)
    p_test = expit(raw_logits_test)

    variants, cal_meta = recalibrate_predictions(y_val, p_val, p_test)
    assert set(variants) == {"raw", "platt", "isotonic"}
    assert cal_meta["platt"]["slope"] > 0.0

    for probs in variants.values():
        assert np.all((probs >= 0.0) & (probs <= 1.0))

    raw_auroc = roc_auc_score(y_test, variants["raw"])
    platt_auroc = roc_auc_score(y_test, variants["platt"])
    assert np.isclose(raw_auroc, platt_auroc, atol=1e-6)

    raw_metrics = compute_discrimination_and_calibration(y_test, variants["raw"])
    platt_metrics = compute_discrimination_and_calibration(y_test, variants["platt"])
    assert platt_metrics["brier_score"] < raw_metrics["brier_score"]
    assert abs(platt_metrics["eo_ratio"] - 1.0) < abs(raw_metrics["eo_ratio"] - 1.0)


def test_subgroup_platt_corrects_opposing_stratum_biases():
    rng = np.random.default_rng(2026)

    def _make_split(n_per_group: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        logits_hi = rng.normal(0.0, 0.9, size=n_per_group)
        logits_lo = rng.normal(-1.5, 0.9, size=n_per_group)
        # Opposing biases: recent_delinquency under-predicts, no_recent_delinquency over-predicts
        y_hi = rng.binomial(1, expit(logits_hi + 0.8))
        y_lo = rng.binomial(1, expit(logits_lo - 0.8))
        y = np.concatenate([y_hi, y_lo])
        p = expit(np.concatenate([logits_hi, logits_lo]))
        groups = np.array(
            ["recent_delinquency"] * n_per_group + ["no_recent_delinquency"] * n_per_group
        )
        return y, p, groups

    y_val, p_val, g_val = _make_split(1000)
    y_test, p_test, g_test = _make_split(1500)

    global_variants, _ = recalibrate_predictions(y_val, p_val, p_test)
    p_global = global_variants["platt"]

    subg_params = fit_subgroup_platt_scalers(y_val, p_val, g_val)
    assert set(subg_params) == {"recent_delinquency", "no_recent_delinquency"}
    p_subg = apply_subgroup_platt_scalers(p_test, g_test, subg_params)
    assert np.all((p_subg >= 0.0) & (p_subg <= 1.0))

    for label in ("recent_delinquency", "no_recent_delinquency"):
        mask = g_test == label
        global_eo = compute_discrimination_and_calibration(y_test[mask], p_global[mask])["eo_ratio"]
        subg_eo = compute_discrimination_and_calibration(y_test[mask], p_subg[mask])["eo_ratio"]
        assert abs(subg_eo - 1.0) < abs(global_eo - 1.0)

    with pytest.raises(ValueError, match="Unseen subgroup labels"):
        apply_subgroup_platt_scalers(p_test[:2], np.array(["recent_delinquency", "unknown"]), subg_params)


def test_delinquency_subgroup_definitions_match_dec008():
    df = pd.DataFrame({
        "PAY_0": [-2, -1, 0, 0, 1, 2],
        "PAY_2": [-2, -1, 0, 2, -1, 1],
        "PAY_3": [-2, 0, -1, 0, 0, 1],
        "PAY_4": [0, 0, 0, 0, 0, 0],
        "PAY_5": [0, 0, 0, 0, 0, 0],
        "PAY_6": [0, 0, 0, 0, 0, 0],
    })
    binary = assign_binary_subgroups(df)
    assert binary.tolist() == [
        "no_recent_delinquency",
        "no_recent_delinquency",
        "no_recent_delinquency",
        "no_recent_delinquency",
        "recent_delinquency",
        "recent_delinquency",
    ]

    three_tier = assign_three_tier_subgroups(df)
    assert three_tier.tolist() == [
        "never_delinquent",
        "never_delinquent",
        "never_delinquent",
        "past_only_delinquent",
        "currently_delinquent",
        "currently_delinquent",
    ]


def test_expected_loss_clamps_negative_bills_and_evaluates_subgroups():
    y_true = np.array([0, 1, 1, 0])
    y_prob = np.array([0.1, 0.5, 0.8, 0.2])
    bill_amt1 = np.array([-5000.0, 10000.0, 20000.0, 0.0])

    el = compute_expected_loss(y_true, y_prob, bill_amt1, lgd=0.80, clamp_min=0.0)
    # Clamped EAD: [0, 10000, 20000, 0] -> sum = 30000
    # Pred EL = 0.80 * (0.5*10000 + 0.8*20000) = 0.80 * 21000 = 16800
    # Realized Loss = 0.80 * (1*10000 + 1*20000) = 24000
    assert np.isclose(el["total_ead"], 30000.0)
    assert np.isclose(el["pred_el"], 16800.0)
    assert np.isclose(el["realized_loss"], 24000.0)
    assert np.isclose(el["el_abs_error"], -7200.0)
    assert np.isclose(el["el_pct_error"], -30.0)

    df = pd.DataFrame({
        "PAY_0": [0, 1, 2, -1],
        "PAY_2": [0, 1, 0, 2],
        "PAY_3": [0, 0, 0, 0],
        "PAY_4": [0, 0, 0, 0],
        "PAY_5": [0, 0, 0, 0],
        "PAY_6": [0, 0, 0, 0],
        "BILL_AMT1": bill_amt1,
        "LIMIT_BAL": [50000.0, 50000.0, 50000.0, 50000.0],
    })
    cfg = {
        "preprocessing": {"pay_cols": ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]},
        "evaluation": {
            "n_bins": 10,
            "expected_loss": {
                "lgd_illustrative": 0.80,
                "primary_ead_col": "BILL_AMT1",
                "secondary_ead_col": "LIMIT_BAL",
                "clamp_ead_min": 0.0,
            },
        },
    }
    sub_df = evaluate_subgroups(df, y_true, y_prob, "three_tier", cfg)
    assert set(sub_df["subgroup"]) == {
        "never_delinquent",
        "past_only_delinquent",
        "currently_delinquent",
    }
    assert sub_df["n"].sum() == 4


def test_end_to_end_eval_and_plots_with_missing_tabpfn(tmp_path):
    rng = np.random.default_rng(99)
    n_total = 300
    val_idx = list(range(0, 60))
    test_idx = list(range(60, 180))
    pool_idx = list(range(180, 300))

    pay0 = rng.choice([-1, 0, 1, 2], size=n_total, p=[0.2, 0.5, 0.2, 0.1])
    pay2 = rng.choice([-1, 0, 1, 2], size=n_total, p=[0.2, 0.5, 0.2, 0.1])
    logits = -1.3 + 1.1 * (pay0 >= 1) + 0.5 * (pay2 >= 1)
    y = rng.binomial(1, expit(logits))

    cleaned = pd.DataFrame({
        "row_id": np.arange(n_total, dtype="int64"),
        "LIMIT_BAL": rng.integers(20000, 200000, size=n_total, dtype="int64"),
        "SEX": rng.integers(1, 3, size=n_total, dtype="int64"),
        "EDUCATION": rng.integers(1, 5, size=n_total, dtype="int64"),
        "MARRIAGE": rng.integers(1, 4, size=n_total, dtype="int64"),
        "AGE": rng.integers(22, 65, size=n_total, dtype="int64"),
        "PAY_0": pay0.astype("int64"),
        "PAY_2": pay2.astype("int64"),
        "PAY_3": np.zeros(n_total, dtype="int64"),
        "PAY_4": np.zeros(n_total, dtype="int64"),
        "PAY_5": np.zeros(n_total, dtype="int64"),
        "PAY_6": np.zeros(n_total, dtype="int64"),
        "BILL_AMT1": rng.integers(-2000, 80000, size=n_total, dtype="int64"),
        "default_payment_next_month": y.astype("int64"),
    })
    splits = {
        "val_idx": val_idx,
        "test_idx": test_idx,
        "pool_idx": pool_idx,
        "primary_train_idx": pool_idx[:40],
        "nested_train_idx": {"40": pool_idx[:40], "80": pool_idx[:80]},
        "robustness_train_idx": {"42": pool_idx[:40], "101": pool_idx[40:80]},
    }

    data_dir = tmp_path / "processed"
    data_dir.mkdir()
    cleaned.to_parquet(data_dir / "cleaned.parquet", index=False)
    (data_dir / "splits.json").write_text(json.dumps(splits))

    config_path = tmp_path / "experiments.yaml"
    config_path.write_text(
        """
dataset:
  target_col: default_payment_next_month
preprocessing:
  pay_cols: ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
splits:
  base_seed: 42
  primary_train_size: 40
  sensitivity_train_sizes: [40, 80]
  robustness_seeds: [42, 101]
models:
  logistic_regression:
    max_train_size: 80
  mlp:
    max_train_size: 80
  xgboost:
    max_train_size: 80
  tabpfn_v2:
    max_train_size: 40
evaluation:
  n_bins: 10
  expected_loss:
    lgd_illustrative: 0.80
    primary_ead_col: BILL_AMT1
    secondary_ead_col: LIMIT_BAL
    clamp_ead_min: 0.0
""".strip()
    )

    preds_dir = tmp_path / "predictions"
    exp_ids = [
        "exp1_primary_n40_s42",
        "exp2_size_n40_s42",
        "exp2_size_n80_s42",
        "exp3_robust_n40_s42",
        "exp3_robust_n40_s101",
    ]
    for exp_id in exp_ids:
        exp_dir = preds_dir / exp_id
        exp_dir.mkdir(parents=True)
        for model_name, noise_scale in (
            ("logistic_regression", 0.35),
            ("xgboost", 0.20),
        ):
            for split_name, idx in (("val", val_idx), ("test", test_idx)):
                base_p = expit(logits[idx] + rng.normal(0.0, noise_scale, size=len(idx)))
                frame = pd.DataFrame({
                    "row_id": np.asarray(idx, dtype="int64"),
                    "y_true": y[idx].astype("int64"),
                    "y_prob_raw": np.clip(base_p, 1e-4, 1 - 1e-4).astype("float64"),
                })
                frame.to_parquet(exp_dir / f"{model_name}_{split_name}.parquet", index=False)
            (exp_dir / f"{model_name}_metadata.json").write_text(
                json.dumps({"exp_id": exp_id, "model": model_name, "n_train": 40, "seed": 42})
            )

    metrics_dir = tmp_path / "metrics"
    figures_dir = tmp_path / "figures"
    manifest = run_evaluation(
        config_path=config_path,
        data_dir=data_dir,
        predictions_dir=preds_dir,
        metrics_dir=metrics_dir,
    )
    assert manifest["experiments"]["exp1_primary_n40_s42"]["present_models"] == [
        "logistic_regression",
        "xgboost",
    ]
    assert manifest["experiments"]["exp1_primary_n40_s42"]["missing_models"] == [
        "mlp",
        "tabpfn_v2",
    ]
    assert "subgroup_platt_params" in manifest["experiments"]["exp1_primary_n40_s42"]
    overall_df = pd.read_csv(metrics_dir / "exp1_overall_metrics.csv")
    subg_bin_df = pd.read_csv(metrics_dir / "exp1_subgroups_binary.csv")
    assert "subgroup_platt" in set(overall_df["variant"])
    assert "subgroup_platt" in set(subg_bin_df["variant"])
    for fname in (
        "exp1_overall_metrics.csv",
        "exp1_reliability_bins.csv",
        "exp1_subgroups_binary.csv",
        "exp1_subgroups_three_tier.csv",
        "exp1_portfolio_el.csv",
        "exp2_size_sensitivity.csv",
        "exp3_robustness_runs.csv",
        "exp3_robustness_summary.csv",
        "evaluation_manifest.json",
    ):
        assert (metrics_dir / fname).is_file()

    fig_paths = generate_all_figures(metrics_dir=metrics_dir, figures_dir=figures_dir)
    assert len(fig_paths) == 5
    for fig_path in fig_paths:
        assert Path(fig_path).is_file()
        assert Path(fig_path).stat().st_size > 1000
