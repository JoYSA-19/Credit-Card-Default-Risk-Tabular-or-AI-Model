"""Predict default probabilities from UCI-format feature rows."""

from pathlib import Path

import pandas as pd
import yaml

from src.data.ingest import FEATURE_COLUMNS, REPO_ROOT
from src.models.train import PRIMARY_EXP_ID, load_model_artifact, predict_class_one


MODEL_ARTIFACTS = {
    "logistic_regression": "logistic_regression_model.joblib",
    "mlp": "mlp_model.joblib",
    "xgboost": "xgboost_model.ubj",
    "tabpfn_v2": "tabpfn_v2_model.joblib",
}


def predict_default_probability(
    rows: pd.DataFrame,
    model_name: str,
    model_dir: Path = REPO_ROOT / "results/models" / PRIMARY_EXP_ID,
) -> pd.Series:
    """Apply benchmark preprocessing and return class-1 probabilities."""
    with (REPO_ROOT / "configs/experiments.yaml").open(encoding="utf-8") as stream:
        rules = yaml.safe_load(stream)["preprocessing"]
    features = rows.loc[:, list(FEATURE_COLUMNS)].apply(pd.to_numeric, errors="raise")
    if features.isna().any().any() or not (features % 1 == 0).all().all():
        raise ValueError("All 23 features must contain finite integers.")
    features = features.astype("int64")
    features["EDUCATION"] = features["EDUCATION"].replace(rules["education_collapse"])
    features["MARRIAGE"] = features["MARRIAGE"].replace(rules["marriage_collapse"])
    model = load_model_artifact(model_name, model_dir / MODEL_ARTIFACTS[model_name])
    probabilities = predict_class_one(model, model_name, features)
    return pd.Series(probabilities, index=rows.index, name="y_prob_raw")
