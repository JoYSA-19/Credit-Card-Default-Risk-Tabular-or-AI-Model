"""Unified model training runner for the credit-default benchmark."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.ingest import REPO_ROOT


TARGET = "default_payment_next_month"
CATEGORICAL_COLUMNS = ["SEX", "EDUCATION", "MARRIAGE"]
SUPPORTED_MODELS = (
    "logistic_regression",
    "mlp",
    "xgboost",
    "tabpfn_v2",
)
TUNING_GRIDS = {
    "mlp": [
        {"hidden_layer_sizes": [64], "alpha": 0.0001},
        {"hidden_layer_sizes": [100, 50], "alpha": 0.0001},
        {"hidden_layer_sizes": [128, 64], "alpha": 0.001},
        {"hidden_layer_sizes": [100, 50], "alpha": 0.001},
    ],
    "xgboost": [
        {"n_estimators": estimators, "max_depth": depth, "learning_rate": rate}
        for estimators in (300, 500)
        for depth in (3, 4)
        for rate in (0.03, 0.05)
    ],
}
PRIMARY_EXP_ID = "exp1_primary_n2000_s42"


def _require_package(name: str) -> None:
    if importlib.util.find_spec(name) is None:
        raise ImportError(
            f"Missing optional dependency '{name}'. Install requirements.txt "
            "before running this model."
        )


def load_inputs(
    data_dir: Path,
    exp_id: str,
) -> tuple[pd.DataFrame, dict[str, Any], str, int, int]:
    cleaned_path = data_dir / "cleaned.parquet"
    splits_path = data_dir / "splits.json"
    if not cleaned_path.is_file():
        raise FileNotFoundError(
            f"Missing {cleaned_path}. Generate it with the data preparation scripts."
        )
    if not splits_path.is_file():
        raise FileNotFoundError(
            f"Missing {splits_path}. Generate it with the data preparation scripts."
        )

    data = pd.read_parquet(cleaned_path).set_index("row_id", verify_integrity=True)
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    if "nested_train_idx" not in splits:
        raise ValueError("splits.json is missing nested_train_idx.")

    if exp_id.startswith("exp1_primary_n"):
        suffix = exp_id.removeprefix("exp1_primary_n")
        n_train = int(suffix.split("_s")[0])
        seed = int(suffix.rsplit("_s", 1)[1])
        train_idx = splits["nested_train_idx"][str(n_train)]
    elif exp_id.startswith("exp2_size_n"):
        suffix = exp_id.removeprefix("exp2_size_n")
        n_train = int(suffix.split("_s")[0])
        seed = int(suffix.rsplit("_s", 1)[1])
        train_idx = splits["nested_train_idx"][str(n_train)]
    elif exp_id.startswith("exp3_robust_n"):
        suffix = exp_id.removeprefix("exp3_robust_n")
        n_train = int(suffix.split("_s")[0])
        seed = int(suffix.rsplit("_s", 1)[1])
        train_idx = splits["robustness_train_idx"][str(seed)]
    else:
        raise ValueError(f"Unsupported experiment ID: {exp_id}")

    if n_train <= 0:
        raise ValueError("Training size must be positive.")
    return data, splits, exp_id, n_train, seed


def resolve_device(requested: str) -> str:
    if requested.lower() != "auto":
        return requested
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def build_model(
    model_name: str,
    seed: int,
    device: str,
    hyperparam_overrides: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    _require_package("sklearn")
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.neural_network import MLPClassifier

    if model_name == "logistic_regression":
        numeric = [column for column in _feature_columns() if column not in CATEGORICAL_COLUMNS]
        preprocessing = ColumnTransformer(
            [
                ("numeric", StandardScaler(), numeric),
                ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLUMNS),
            ],
            remainder="drop",
        )
        hyperparams = {
            "solver": "lbfgs",
            "max_iter": 1000,
            "random_state": seed,
        }
        hyperparams.update(hyperparam_overrides or {})
        model = Pipeline([
            ("preprocessing", preprocessing),
            ("classifier", LogisticRegression(**hyperparams)),
        ])
        return model, hyperparams

    if model_name == "mlp":
        numeric = [column for column in _feature_columns() if column not in CATEGORICAL_COLUMNS]
        preprocessing = ColumnTransformer(
            [
                ("numeric", StandardScaler(), numeric),
                ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLUMNS),
            ],
            remainder="drop",
        )
        hyperparams = {
            "hidden_layer_sizes": [100, 50],
            "activation": "relu",
            "solver": "adam",
            "alpha": 0.0001,
            "batch_size": 64,
            "learning_rate_init": 0.001,
            "max_iter": 300,
            "early_stopping": True,
            "validation_fraction": 0.1,
            "random_state": seed,
        }
        hyperparams.update(hyperparam_overrides or {})
        model = Pipeline([
            ("preprocessing", preprocessing),
            ("classifier", MLPClassifier(**hyperparams)),
        ])
        return model, hyperparams

    if model_name == "xgboost":
        _require_package("xgboost")
        from xgboost import XGBClassifier

        hyperparams = {
            "n_estimators": 500,
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "random_state": seed,
            "n_jobs": -1,
        }
        hyperparams.update(hyperparam_overrides or {})
        if device == "cuda":
            hyperparams["device"] = "cuda"
        return XGBClassifier(**hyperparams), hyperparams

    if model_name == "tabpfn_v2":
        _require_package("tabpfn")
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion

        hyperparams = {
            "ignore_pretraining_limits": False,
            "random_state": seed,
            "memory_saving_mode": True,
        }
        hyperparams.update(hyperparam_overrides or {})
        model = TabPFNClassifier.create_default_for_version(
            ModelVersion.V2, device=device, **hyperparams
        )
        return model, {**hyperparams, "model_version": "v2"}

    raise ValueError(f"Unknown model: {model_name}")


def _feature_columns() -> list[str]:
    return [
        "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
        "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
        "BILL_AMT1", "BILL_AMT2", "BILL_AMT3",
        "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
        "PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
        "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
    ]


def save_model_artifact(model: Any, model_name: str, models_dir: Path, exp_id: str) -> tuple[Path, str]:
    model_dir = models_dir / exp_id
    model_dir.mkdir(parents=True, exist_ok=True)
    if model_name == "xgboost":
        artifact_path = model_dir / f"{model_name}_model.ubj"
        model.save_model(artifact_path)
        return artifact_path, "xgboost_ubj"

    _require_package("joblib")
    import joblib

    artifact_path = model_dir / f"{model_name}_model.joblib"
    joblib.dump(model, artifact_path)
    return artifact_path, "joblib"


def load_model_artifact(model_name: str, artifact_path: Path) -> Any:
    if model_name == "xgboost":
        _require_package("xgboost")
        from xgboost import XGBClassifier

        model = XGBClassifier()
        model.load_model(artifact_path)
        return model

    _require_package("joblib")
    import joblib

    return joblib.load(artifact_path)


def predict_class_one(model: Any, model_name: str, features: pd.DataFrame) -> Any:
    if model_name != "tabpfn_v2":
        return model.predict_proba(features)[:, 1]

    import numpy as np

    # Bound inference memory while retaining the full fitted training context.
    batch_size = 1024
    if features.empty:
        return np.empty(0, dtype=float)
    return np.concatenate([
        model.predict_proba(features.iloc[start : start + batch_size])[:, 1]
        for start in range(0, len(features), batch_size)
    ])


def _artifact_reference(artifact_path: Path) -> str:
    try:
        return artifact_path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(artifact_path.resolve())


def tune_on_validation(
    model_name: str,
    seed: int,
    device: str,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_val: pd.DataFrame,
    y_val: pd.Series,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Choose supervised model hyperparameters by validation AUROC only."""
    from sklearn.metrics import roc_auc_score

    candidates = TUNING_GRIDS[model_name]
    trials = []
    best_score = float("-inf")
    best_params: dict[str, Any] = {}
    for candidate in candidates:
        model, _ = build_model(model_name, seed, device, candidate)
        model.fit(x_train, y_train)
        score = float(roc_auc_score(y_val, model.predict_proba(x_val)[:, 1]))
        trials.append({"hyperparams": candidate, "validation_auroc": score})
        if score > best_score:
            best_score = score
            best_params = candidate
    return best_params, {
        "selection_metric": "validation_auroc",
        "best_validation_auroc": best_score,
        "trials": trials,
    }


def _primary_tuned_params(predictions_dir: Path, model_name: str) -> dict[str, Any]:
    metadata_path = predictions_dir / PRIMARY_EXP_ID / f"{model_name}_metadata.json"
    if not metadata_path.is_file():
        return {}
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    tuning = metadata.get("tuning")
    if not tuning:
        return {}
    base_params = metadata["hyperparams"]
    selected = tuning["selected_overrides"]
    return {key: base_params[key] for key in selected}


def run_one(
    exp_id: str,
    model_name: str,
    data_dir: Path,
    predictions_dir: Path,
    device: str = "auto",
    models_dir: Path | None = None,
) -> dict[str, Any]:
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model '{model_name}'.")
    if model_name == "tabpfn_v2":
        _require_package("tabpfn")

    data, splits, exp_id, n_train, seed = load_inputs(data_dir, exp_id)
    if model_name == "tabpfn_v2" and n_train > 10000:
        raise ValueError("TabPFN v2 supports at most 10,000 in-context training rows.")

    if exp_id.startswith("exp1_primary_n") or exp_id.startswith("exp2_size_n"):
        train_idx = splits["nested_train_idx"][str(n_train)]
    elif exp_id.startswith("exp3_robust_n"):
        train_idx = splits["robustness_train_idx"][str(seed)]
    else:
        raise AssertionError("Experiment parsing should have rejected this ID.")

    train = data.loc[train_idx]
    val = data.loc[splits["val_idx"]]
    test = data.loc[splits["test_idx"]]
    x_train = train.drop(columns=TARGET)
    y_train = train[TARGET].astype("int64")
    x_val = val.drop(columns=TARGET)
    y_val = val[TARGET].astype("int64")
    x_test = test.drop(columns=TARGET)
    y_test = test[TARGET].astype("int64")

    resolved_device = resolve_device(device)
    tuning = None
    overrides: dict[str, Any] = {}
    if exp_id == PRIMARY_EXP_ID and model_name in TUNING_GRIDS:
        overrides, tuning = tune_on_validation(
            model_name, seed, resolved_device, x_train, y_train, x_val, y_val
        )
        tuning["selected_overrides"] = overrides
    elif model_name in TUNING_GRIDS:
        overrides = _primary_tuned_params(predictions_dir, model_name)
    model, hyperparams = build_model(model_name, seed, resolved_device, overrides)

    start = time.perf_counter()
    model.fit(x_train, y_train)
    train_time = time.perf_counter() - start

    start = time.perf_counter()
    val_prob = predict_class_one(model, model_name, x_val)
    test_prob = predict_class_one(model, model_name, x_test)
    predict_time = time.perf_counter() - start

    if (
        len(val_prob) != len(val)
        or len(test_prob) != len(test)
        or not pd.Series(val_prob).notna().all()
        or not pd.Series(test_prob).notna().all()
        or not ((0.0 <= val_prob) & (val_prob <= 1.0)).all()
        or not ((0.0 <= test_prob) & (test_prob <= 1.0)).all()
    ):
        raise ValueError("Model produced invalid probability predictions.")

    model_artifacts_dir = models_dir or predictions_dir.parent / "models"
    model_artifact_path, model_format = save_model_artifact(
        model, model_name, model_artifacts_dir, exp_id
    )

    val_output = pd.DataFrame({
        "row_id": val.index.to_numpy(dtype="int64"),
        "y_true": y_val.to_numpy(dtype="int64"),
        "y_prob_raw": val_prob.astype("float64"),
    })
    test_output = pd.DataFrame({
        "row_id": test.index.to_numpy(dtype="int64"),
        "y_true": y_test.to_numpy(dtype="int64"),
        "y_prob_raw": test_prob.astype("float64"),
    })

    output_dir = predictions_dir / exp_id
    output_dir.mkdir(parents=True, exist_ok=True)
    val_output.to_parquet(output_dir / f"{model_name}_val.parquet", index=False)
    test_output.to_parquet(output_dir / f"{model_name}_test.parquet", index=False)

    metadata = {
        "exp_id": exp_id,
        "model": model_name,
        "n_train": len(train_idx),
        "seed": seed,
        "device": resolved_device,
        "train_time_sec": round(train_time, 6),
        "predict_time_sec": round(predict_time, 6),
        "hyperparams": hyperparams,
        "model_artifact": _artifact_reference(model_artifact_path),
        "model_format": model_format,
    }
    if tuning is not None:
        metadata["tuning"] = tuning
    (output_dir / f"{model_name}_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp-id", required=True)
    parser.add_argument(
        "--model",
        action="append",
        choices=list(SUPPORTED_MODELS),
        help="Model to run. Repeat to run multiple models.",
    )
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data/processed")
    parser.add_argument(
        "--predictions-dir",
        type=Path,
        default=REPO_ROOT / "results/predictions",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=REPO_ROOT / "results/models",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument(
        "--skip-tabpfn",
        action="store_true",
        help="Skip TabPFN in this run (for example, when checkpoint access is unavailable).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_names = args.model or list(SUPPORTED_MODELS)
    summary = []
    for model_name in model_names:
        if args.skip_tabpfn and model_name == "tabpfn_v2":
            summary.append({
                "exp_id": args.exp_id,
                "model": model_name,
                "status": "skipped",
                "reason": "Skipped by --skip-tabpfn.",
            })
            continue
        try:
            metadata = run_one(
                exp_id=args.exp_id,
                model_name=model_name,
                data_dir=args.data_dir,
                predictions_dir=args.predictions_dir,
                device=args.device,
                models_dir=args.models_dir,
            )
        except (FileNotFoundError, ImportError, ValueError) as exc:
            raise SystemExit(f"Error: {exc}")
        summary.append(metadata)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
