"""Unified evaluation runner across Exp 1, Exp 2, and Exp 3 Contract 2 predictions."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.data.ingest import REPO_ROOT
from src.evaluation.calibration import (
    apply_subgroup_platt_scalers,
    fit_subgroup_platt_scalers,
    recalibrate_predictions,
)
from src.evaluation.metrics import (
    compute_calibration_curve_bins,
    compute_discrimination_and_calibration,
)
from src.evaluation.subgroups import (
    assign_binary_subgroups,
    evaluate_portfolio_el,
    evaluate_subgroups,
)


CANONICAL_MODELS = ("logistic_regression", "mlp", "xgboost", "tabpfn_v2")
EXPECTED_PREDICTION_COLUMNS = ["row_id", "y_true", "y_prob_raw"]
SUMMARY_METRICS = (
    "auroc",
    "pr_auc",
    "brier_score",
    "ece",
    "cal_slope",
    "cal_intercept",
    "eo_ratio",
)


def load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def load_processed_data(data_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    cleaned_path = data_dir / "cleaned.parquet"
    splits_path = data_dir / "splits.json"
    if not cleaned_path.is_file() or not splits_path.is_file():
        raise FileNotFoundError(
            f"Missing cleaned.parquet or splits.json in {data_dir}. Run data preparation first."
        )
    data = pd.read_parquet(cleaned_path).set_index("row_id", verify_integrity=True)
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    return data, splits


def _validate_prediction_frame(
    frame: pd.DataFrame,
    expected_row_ids: list[int],
    expected_y_true: np.ndarray,
    label: str,
) -> pd.DataFrame:
    if frame.columns.tolist() != EXPECTED_PREDICTION_COLUMNS:
        raise ValueError(
            f"{label}: expected columns {EXPECTED_PREDICTION_COLUMNS}, got {frame.columns.tolist()}"
        )
    if frame["row_id"].tolist() != expected_row_ids:
        raise ValueError(f"{label}: row_id sequence does not match splits.json.")
    if not np.array_equal(frame["y_true"].to_numpy(dtype=np.int64), expected_y_true):
        raise ValueError(f"{label}: y_true values do not match cleaned.parquet.")
    probs = frame["y_prob_raw"].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(probs)) or np.any((probs < 0.0) | (probs > 1.0)):
        raise ValueError(f"{label}: y_prob_raw must be finite and within [0.0, 1.0].")
    return frame


def load_model_predictions(
    exp_dir: Path,
    model_name: str,
    val_ids: list[int],
    test_ids: list[int],
    val_y: np.ndarray,
    test_y: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]] | None:
    """Load and validate Contract 2 val/test parquets and metadata for one model if present."""
    val_path = exp_dir / f"{model_name}_val.parquet"
    test_path = exp_dir / f"{model_name}_test.parquet"
    meta_path = exp_dir / f"{model_name}_metadata.json"
    if not (val_path.is_file() and test_path.is_file()):
        return None

    val_df = _validate_prediction_frame(
        pd.read_parquet(val_path),
        val_ids,
        val_y,
        f"{exp_dir.name}/{val_path.name}",
    )
    test_df = _validate_prediction_frame(
        pd.read_parquet(test_path),
        test_ids,
        test_y,
        f"{exp_dir.name}/{test_path.name}",
    )
    metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    return val_df, test_df, metadata


def _evaluate_single_run(
    exp_id: str,
    model_name: str,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    n_bins: int,
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]], dict[str, Any]]:
    y_val = val_df["y_true"].to_numpy(dtype=np.int64)
    p_val = val_df["y_prob_raw"].to_numpy(dtype=np.float64)
    y_test = test_df["y_true"].to_numpy(dtype=np.int64)
    p_test = test_df["y_prob_raw"].to_numpy(dtype=np.float64)

    variants, cal_meta = recalibrate_predictions(y_val, p_val, p_test)
    overall_rows: list[dict[str, Any]] = []
    for variant_name, probs in variants.items():
        metrics = compute_discrimination_and_calibration(y_test, probs, n_bins=n_bins)
        overall_rows.append({
            "exp_id": exp_id,
            "model": model_name,
            "variant": variant_name,
            **metrics,
        })
    return variants, overall_rows, cal_meta


def run_evaluation(
    config_path: Path = REPO_ROOT / "configs/experiments.yaml",
    data_dir: Path = REPO_ROOT / "data/processed",
    predictions_dir: Path = REPO_ROOT / "results/predictions",
    metrics_dir: Path = REPO_ROOT / "results/metrics",
) -> dict[str, Any]:
    """Run all Exp 1, Exp 2, and Exp 3 evaluations and write CSV/JSON outputs."""
    config = load_config(config_path)
    data, splits = load_processed_data(data_dir)
    target_col = config["dataset"]["target_col"]
    n_bins = int(config["evaluation"]["n_bins"])
    base_seed = int(config["splits"]["base_seed"])
    primary_n = int(config["splits"]["primary_train_size"])

    val_ids = [int(x) for x in splits["val_idx"]]
    test_ids = [int(x) for x in splits["test_idx"]]
    val_df_features = data.loc[val_ids]
    val_y = val_df_features[target_col].to_numpy(dtype=np.int64)
    test_df_features = data.loc[test_ids]
    test_y = test_df_features[target_col].to_numpy(dtype=np.int64)
    val_binary_subgroups = assign_binary_subgroups(val_df_features).to_numpy()
    test_binary_subgroups = assign_binary_subgroups(test_df_features).to_numpy()

    metrics_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "primary_exp_id": f"exp1_primary_n{primary_n}_s{base_seed}",
        "experiments": {},
    }

    # --- Exp 1: Primary Benchmark ---
    exp1_id = manifest["primary_exp_id"]
    exp1_dir = predictions_dir / exp1_id
    exp1_overall: list[dict[str, Any]] = []
    exp1_bins: list[pd.DataFrame] = []
    exp1_subgroups_bin: list[pd.DataFrame] = []
    exp1_subgroups_3t: list[pd.DataFrame] = []
    exp1_portfolio_el: list[dict[str, Any]] = []
    exp1_present: list[str] = []
    exp1_missing: list[str] = []
    exp1_platt: dict[str, Any] = {}
    exp1_subgroup_platt: dict[str, Any] = {}

    for model_name in CANONICAL_MODELS:
        loaded = load_model_predictions(
            exp1_dir, model_name, val_ids, test_ids, val_y, test_y
        )
        if loaded is None:
            exp1_missing.append(model_name)
            continue
        exp1_present.append(model_name)
        val_pred, test_pred, meta = loaded
        variants, overall_rows, cal_meta = _evaluate_single_run(
            exp1_id, model_name, val_pred, test_pred, n_bins=n_bins
        )
        subg_params = fit_subgroup_platt_scalers(
            val_y,
            val_pred["y_prob_raw"].to_numpy(dtype=np.float64),
            val_binary_subgroups,
        )
        subg_probs = apply_subgroup_platt_scalers(
            test_pred["y_prob_raw"].to_numpy(dtype=np.float64),
            test_binary_subgroups,
            subg_params,
        )
        variants["subgroup_platt"] = subg_probs
        overall_rows.append({
            "exp_id": exp1_id,
            "model": model_name,
            "variant": "subgroup_platt",
            **compute_discrimination_and_calibration(test_y, subg_probs, n_bins=n_bins),
        })
        exp1_platt[model_name] = cal_meta["platt"]
        exp1_subgroup_platt[model_name] = subg_params
        for row in overall_rows:
            row["n_train"] = meta.get("n_train", primary_n)
            row["seed"] = meta.get("seed", base_seed)
            row["train_time_sec"] = meta.get("train_time_sec")
            row["predict_time_sec"] = meta.get("predict_time_sec")
        exp1_overall.extend(overall_rows)

        for variant_name, probs in variants.items():
            bins_df = compute_calibration_curve_bins(test_y, probs, n_bins=n_bins)
            bins_df.insert(0, "variant", variant_name)
            bins_df.insert(0, "model", model_name)
            bins_df.insert(0, "exp_id", exp1_id)
            exp1_bins.append(bins_df)

            bin_sub = evaluate_subgroups(
                test_df_features, test_y, probs, "binary", config
            )
            bin_sub.insert(0, "variant", variant_name)
            bin_sub.insert(0, "model", model_name)
            bin_sub.insert(0, "exp_id", exp1_id)
            exp1_subgroups_bin.append(bin_sub)

            tier_sub = evaluate_subgroups(
                test_df_features, test_y, probs, "three_tier", config
            )
            tier_sub.insert(0, "variant", variant_name)
            tier_sub.insert(0, "model", model_name)
            tier_sub.insert(0, "exp_id", exp1_id)
            exp1_subgroups_3t.append(tier_sub)

            for el_row in evaluate_portfolio_el(test_df_features, test_y, probs, config):
                exp1_portfolio_el.append({
                    "exp_id": exp1_id,
                    "model": model_name,
                    "variant": variant_name,
                    **el_row,
                })

    if not exp1_present:
        raise FileNotFoundError(
            f"No prediction files found for primary experiment '{exp1_id}' in {exp1_dir}."
        )

    pd.DataFrame(exp1_overall).to_csv(metrics_dir / "exp1_overall_metrics.csv", index=False)
    pd.concat(exp1_bins, ignore_index=True).to_csv(
        metrics_dir / "exp1_reliability_bins.csv", index=False
    )
    pd.concat(exp1_subgroups_bin, ignore_index=True).to_csv(
        metrics_dir / "exp1_subgroups_binary.csv", index=False
    )
    pd.concat(exp1_subgroups_3t, ignore_index=True).to_csv(
        metrics_dir / "exp1_subgroups_three_tier.csv", index=False
    )
    pd.DataFrame(exp1_portfolio_el).to_csv(metrics_dir / "exp1_portfolio_el.csv", index=False)
    manifest["experiments"][exp1_id] = {
        "present_models": exp1_present,
        "missing_models": exp1_missing,
        "platt_params": exp1_platt,
        "subgroup_platt_params": exp1_subgroup_platt,
    }

    # --- Exp 2: Training-Size Sensitivity ---
    exp2_rows: list[dict[str, Any]] = []
    for n_train in config["splits"]["sensitivity_train_sizes"]:
        exp_id = f"exp2_size_n{int(n_train)}_s{base_seed}"
        exp_dir = predictions_dir / exp_id
        present: list[str] = []
        missing: list[str] = []
        for model_name in CANONICAL_MODELS:
            max_n = int(config["models"][model_name]["max_train_size"])
            if int(n_train) > max_n:
                continue
            loaded = load_model_predictions(
                exp_dir, model_name, val_ids, test_ids, val_y, test_y
            )
            if loaded is None:
                missing.append(model_name)
                continue
            present.append(model_name)
            val_pred, test_pred, meta = loaded
            _, overall_rows, _ = _evaluate_single_run(
                exp_id, model_name, val_pred, test_pred, n_bins=n_bins
            )
            for row in overall_rows:
                row["n_train"] = int(n_train)
                row["seed"] = meta.get("seed", base_seed)
                row["train_time_sec"] = meta.get("train_time_sec")
                row["predict_time_sec"] = meta.get("predict_time_sec")
            exp2_rows.extend(overall_rows)
        manifest["experiments"][exp_id] = {
            "present_models": present,
            "missing_models": missing,
        }

    pd.DataFrame(exp2_rows).to_csv(metrics_dir / "exp2_size_sensitivity.csv", index=False)

    # --- Exp 3: Multi-Seed Robustness ---
    exp3_rows: list[dict[str, Any]] = []
    for seed in config["splits"]["robustness_seeds"]:
        exp_id = f"exp3_robust_n{primary_n}_s{int(seed)}"
        exp_dir = predictions_dir / exp_id
        present = []
        missing = []
        for model_name in CANONICAL_MODELS:
            loaded = load_model_predictions(
                exp_dir, model_name, val_ids, test_ids, val_y, test_y
            )
            if loaded is None:
                missing.append(model_name)
                continue
            present.append(model_name)
            val_pred, test_pred, meta = loaded
            _, overall_rows, _ = _evaluate_single_run(
                exp_id, model_name, val_pred, test_pred, n_bins=n_bins
            )
            for row in overall_rows:
                row["n_train"] = meta.get("n_train", primary_n)
                row["seed"] = int(seed)
                row["train_time_sec"] = meta.get("train_time_sec")
                row["predict_time_sec"] = meta.get("predict_time_sec")
            exp3_rows.extend(overall_rows)
        manifest["experiments"][exp_id] = {
            "present_models": present,
            "missing_models": missing,
        }

    exp3_runs_df = pd.DataFrame(exp3_rows)
    exp3_runs_df.to_csv(metrics_dir / "exp3_robustness_runs.csv", index=False)

    summary_rows: list[dict[str, Any]] = []
    if not exp3_runs_df.empty:
        model_order = [m for m in CANONICAL_MODELS if m in set(exp3_runs_df["model"])]
        variant_order = ["raw", "platt", "isotonic"]
        for model_name in model_order:
            for variant_name in variant_order:
                sub = exp3_runs_df[
                    (exp3_runs_df["model"] == model_name)
                    & (exp3_runs_df["variant"] == variant_name)
                ]
                if sub.empty:
                    continue
                row_summary: dict[str, Any] = {
                    "model": model_name,
                    "variant": variant_name,
                    "n_seeds": int(len(sub)),
                }
                for metric_name in SUMMARY_METRICS:
                    vals = sub[metric_name].to_numpy(dtype=np.float64)
                    row_summary[f"{metric_name}_mean"] = float(np.mean(vals))
                    row_summary[f"{metric_name}_std"] = float(
                        np.std(vals, ddof=1) if len(vals) > 1 else 0.0
                    )
                summary_rows.append(row_summary)

    pd.DataFrame(summary_rows).to_csv(
        metrics_dir / "exp3_robustness_summary.csv", index=False
    )
    (metrics_dir / "evaluation_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs/experiments.yaml",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data/processed",
    )
    parser.add_argument(
        "--predictions-dir",
        type=Path,
        default=REPO_ROOT / "results/predictions",
    )
    parser.add_argument(
        "--metrics-dir",
        type=Path,
        default=REPO_ROOT / "results/metrics",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = run_evaluation(
        config_path=args.config,
        data_dir=args.data_dir,
        predictions_dir=args.predictions_dir,
        metrics_dir=args.metrics_dir,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
