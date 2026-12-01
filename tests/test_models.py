"""Tests for the Max/model integration prediction contract."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models import train


@pytest.fixture
def synthetic_inputs(tmp_path):
    data_dir = tmp_path / "processed"
    data_dir.mkdir()
    n_rows = 300
    rng = np.random.default_rng(42)
    frame = pd.DataFrame({
        "row_id": np.arange(n_rows, dtype="int64"),
        "LIMIT_BAL": rng.integers(20000, 400000, n_rows),
        "SEX": rng.integers(1, 3, n_rows),
        "EDUCATION": rng.integers(1, 5, n_rows),
        "MARRIAGE": rng.integers(1, 4, n_rows),
        "AGE": rng.integers(21, 75, n_rows),
        **{
            f"PAY_{month}": rng.integers(-2, 3, n_rows)
            for month in [0, 2, 3, 4, 5, 6]
        },
    })
    bill_columns = {
        f"BILL_AMT{month}": rng.integers(-1000, 100000, n_rows)
        for month in range(1, 7)
    }
    pay_columns = {
        f"PAY_AMT{month}": rng.integers(0, 10000, n_rows)
        for month in range(1, 7)
    }
    frame = pd.concat([frame, pd.DataFrame(bill_columns), pd.DataFrame(pay_columns)], axis=1)
    frame["default_payment_next_month"] = (
        frame["LIMIT_BAL"].to_numpy() < 100000
    ).astype("int64")

    splits = {
        "val_idx": list(range(0, 50)),
        "test_idx": list(range(50, 150)),
        "pool_idx": list(range(150, 300)),
        "primary_train_idx": list(range(150, 200)),
        "nested_train_idx": {"50": list(range(150, 200))},
        "robustness_train_idx": {"42": list(range(150, 200))},
    }
    frame.to_parquet(data_dir / "cleaned.parquet", index=False)
    (data_dir / "splits.json").write_text(json.dumps(splits))
    return data_dir


def test_missing_processed_data_has_actionable_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Generate it"):
        train.load_inputs(tmp_path, "exp1_primary_n2000_s42")


def test_experiment_contract_uses_row_ids_and_raw_probabilities(tmp_path, synthetic_inputs, monkeypatch):
    class DummyModel:
        def fit(self, x_train, y_train):
            return self

        def predict_proba(self, x):
            probabilities = np.linspace(0.05, 0.95, len(x))
            return np.column_stack([1 - probabilities, probabilities])

    monkeypatch.setattr(
        train,
        "build_model",
        lambda model_name, seed, device, hyperparam_overrides=None: (
            DummyModel(),
            {"random_state": seed, **(hyperparam_overrides or {})},
        ),
    )
    def fake_save_model(model, model_name, models_dir, exp_id):
        model_dir = models_dir / exp_id
        model_dir.mkdir(parents=True, exist_ok=True)
        artifact = model_dir / f"{model_name}_model.test"
        artifact.write_bytes(b"synthetic model")
        return artifact, "test"

    monkeypatch.setattr(train, "save_model_artifact", fake_save_model)

    predictions_dir = tmp_path / "predictions"
    metadata = train.run_one(
        exp_id="exp1_primary_n50_s42",
        model_name="logistic_regression",
        data_dir=synthetic_inputs,
        predictions_dir=predictions_dir,
        device="cpu",
    )

    exp_dir = predictions_dir / "exp1_primary_n50_s42"
    val = pd.read_parquet(exp_dir / "logistic_regression_val.parquet")
    test = pd.read_parquet(exp_dir / "logistic_regression_test.parquet")

    assert val.columns.tolist() == ["row_id", "y_true", "y_prob_raw"]
    assert test.columns.tolist() == ["row_id", "y_true", "y_prob_raw"]
    assert val["row_id"].tolist() == list(range(0, 50))
    assert test["row_id"].tolist() == list(range(50, 150))
    assert val["y_prob_raw"].between(0.0, 1.0).all()
    assert test["y_prob_raw"].between(0.0, 1.0).all()
    assert metadata["n_train"] == 50
    assert metadata["seed"] == 42
    assert json.loads(
        (exp_dir / "logistic_regression_metadata.json").read_text()
    )["model"] == "logistic_regression"


@pytest.mark.parametrize("model_name", ["logistic_regression", "mlp", "xgboost"])
def test_saved_model_reloads_with_identical_probabilities(
    tmp_path, synthetic_inputs, model_name
):
    predictions_dir = tmp_path / "predictions"
    metadata = train.run_one(
        exp_id="exp1_primary_n50_s42",
        model_name=model_name,
        data_dir=synthetic_inputs,
        predictions_dir=predictions_dir,
        device="cpu",
    )
    model_path = train.REPO_ROOT / Path(metadata["model_artifact"])
    restored = train.load_model_artifact(model_name, model_path)
    test_data = pd.read_parquet(synthetic_inputs / "cleaned.parquet").set_index("row_id")
    x_test = test_data.loc[range(50, 150)].drop(columns=train.TARGET)
    expected = pd.read_parquet(
        predictions_dir / "exp1_primary_n50_s42" / f"{model_name}_test.parquet"
    )["y_prob_raw"].to_numpy()
    actual = restored.predict_proba(x_test)[:, 1]

    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)
    assert model_path.is_file()
    assert metadata["model_format"] == (
        "xgboost_ubj" if model_name == "xgboost" else "joblib"
    )


def test_real_logistic_regression_runs_on_synthetic_contract(tmp_path, synthetic_inputs):
    metadata = train.run_one(
        exp_id="exp1_primary_n50_s42",
        model_name="logistic_regression",
        data_dir=synthetic_inputs,
        predictions_dir=tmp_path / "predictions",
        device="cpu",
    )
    assert metadata["n_train"] == 50


@pytest.mark.parametrize("model_name", ["mlp", "xgboost"])
def test_additional_local_models_run_on_synthetic_contract(tmp_path, synthetic_inputs, model_name):
    metadata = train.run_one(
        exp_id="exp1_primary_n50_s42",
        model_name=model_name,
        data_dir=synthetic_inputs,
        predictions_dir=tmp_path / "predictions",
        device="cpu",
    )
    assert metadata["n_train"] == 50


def test_tuning_selects_by_validation_auroc_and_reuses_primary_params(
    tmp_path, synthetic_inputs, monkeypatch
):
    data = pd.read_parquet(synthetic_inputs / "cleaned.parquet").set_index("row_id")
    x_train = data.loc[150:199].drop(columns=train.TARGET)
    y_train = data.loc[150:199, train.TARGET]
    x_val = data.loc[0:49].drop(columns=train.TARGET)
    y_val = data.loc[0:49, train.TARGET]
    monkeypatch.setitem(
        train.TUNING_GRIDS,
        "xgboost",
        [{"n_estimators": 3}, {"n_estimators": 5}],
    )
    selected, report = train.tune_on_validation(
        "xgboost", 42, "cpu", x_train, y_train, x_val, y_val
    )
    assert selected in train.TUNING_GRIDS["xgboost"]
    assert report["selection_metric"] == "validation_auroc"
    assert len(report["trials"]) == 2

    primary_dir = tmp_path / train.PRIMARY_EXP_ID
    primary_dir.mkdir()
    (primary_dir / "xgboost_metadata.json").write_text(json.dumps({
        "hyperparams": {"n_estimators": selected["n_estimators"], "random_state": 42},
        "tuning": {"selected_overrides": selected},
    }))
    assert train._primary_tuned_params(tmp_path, "xgboost") == selected


def test_skip_tabpfn_flag_avoids_checkpoint_access(monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--exp-id",
            "exp1_primary_n2000_s42",
            "--model",
            "tabpfn_v2",
            "--skip-tabpfn",
        ],
    )
    monkeypatch.setattr(
        train,
        "run_one",
        lambda **kwargs: pytest.fail("Skipped TabPFN must not initialize its checkpoint."),
    )
    train.main()
    assert '"status": "skipped"' in capsys.readouterr().out
