"""Cleaning, leakage, stratification, and frozen artifact contract tests."""

from copy import deepcopy
import json

import numpy as np
import pandas as pd
import pytest
import yaml

from src.data.clean import clean_data, validate_cleaned
from src.data.ingest import FEATURE_COLUMNS, REPO_ROOT
from src.data import prepare as pipeline
from src.data.split import generate_splits, validate_splits


@pytest.fixture
def config():
    result = yaml.safe_load((REPO_ROOT / "configs/experiments.yaml").read_text())
    result["dataset"]["n_total"] = 1000
    result["splits"].update({
        "val_size": 100, "test_size": 200, "pool_size": 700,
        "primary_train_size": 100, "sensitivity_train_sizes": [50, 100, 300, 700],
    })
    return result


@pytest.fixture
def raw(config):
    n = config["dataset"]["n_total"]
    frame = pd.DataFrame({column: np.zeros(n, dtype="int64") for column in FEATURE_COLUMNS})
    frame.insert(0, "ID", np.arange(10001, 10001 + n))
    frame["LIMIT_BAL"] = 20000
    frame["SEX"] = 2
    frame["AGE"] = 25
    frame["EDUCATION"] = np.resize([0, 1, 2, 3, 4, 5, 6], n)
    frame["MARRIAGE"] = np.resize([0, 1, 2, 3], n)
    for column in config["preprocessing"]["pay_cols"]:
        frame[column] = np.resize([-2, -1, 0, 1, 2, 9], n)
    frame["BILL_AMT1"] = -100
    frame["PAY_AMT1"] = 5000
    frame[config["dataset"]["raw_target_col"]] = (np.arange(n) < 221).astype("int64")
    return frame


@pytest.fixture
def cleaned(raw, config):
    return clean_data(raw, config)


def test_cleaning_preserves_rows_labels_and_source_order(raw, config):
    before = raw.copy(deep=True)
    raw.index = np.arange(len(raw))[::-1]
    result = clean_data(raw, config)
    assert result.columns.tolist() == ["row_id", *FEATURE_COLUMNS, config["dataset"]["target_col"]]
    assert result["row_id"].tolist() == list(range(len(raw)))
    assert all(dtype == np.dtype("int64") for dtype in result.dtypes)
    assert not result.isna().any().any()
    assert result[config["dataset"]["target_col"]].tolist() == before[config["dataset"]["raw_target_col"]].tolist()
    assert result["EDUCATION"].tolist() == [4 if x in {0, 5, 6} else x for x in before["EDUCATION"]]
    assert result["MARRIAGE"].tolist() == [3 if x == 0 else x for x in before["MARRIAGE"]]
    unchanged = [column for column in FEATURE_COLUMNS if column not in {"EDUCATION", "MARRIAGE"}]
    pd.testing.assert_frame_equal(result[unchanged], before[unchanged])
    pd.testing.assert_frame_equal(raw.reset_index(drop=True), before)


def test_cleaning_retains_duplicate_borrower_attributes(raw, config):
    raw.iloc[1, 1:] = raw.iloc[0, 1:]
    result = clean_data(raw, config)
    assert len(result) == len(raw)
    assert result["row_id"].is_unique
    assert result.loc[0, FEATURE_COLUMNS].equals(result.loc[1, FEATURE_COLUMNS])


def test_stratification_and_no_holdout_leakage(cleaned, config):
    splits = generate_splits(cleaned, config)
    report = validate_splits(cleaned, splits, config)
    val, test, pool = [set(splits[key]) for key in ("val_idx", "test_idx", "pool_idx")]
    assert not val & test and not val & pool and not test & pool
    assert val | test | pool == set(range(len(cleaned)))
    all_training = [splits["primary_train_idx"], *splits["nested_train_idx"].values(),
                    *splits["robustness_train_idx"].values()]
    assert all(set(values) <= pool and not set(values) & (val | test) for values in all_training)
    for values in all_training:
        rate = cleaned.loc[values, config["dataset"]["target_col"]].mean()
        parent_rate = cleaned.loc[sorted(pool), config["dataset"]["target_col"]].mean()
        assert abs(rate - parent_rate) <= 1 / len(values)
    assert report["overlap_counts"] == {"val_test": 0, "val_pool": 0, "test_pool": 0}


def test_nested_membership_and_shared_primary_sample(cleaned, config):
    splits = generate_splits(cleaned, config)
    subsets = list(splits["nested_train_idx"].values())
    assert all(set(smaller) < set(larger) for smaller, larger in zip(subsets, subsets[1:]))
    assert splits["nested_train_idx"]["100"] == splits["primary_train_idx"]
    assert splits["robustness_train_idx"]["42"] == splits["primary_train_idx"]
    assert splits["nested_train_idx"]["700"] == splits["pool_idx"]
    assert len({tuple(values) for values in splits["robustness_train_idx"].values()}) == 5


def test_splits_reproduce_and_training_seeds_never_change_holdouts(cleaned, config):
    first = generate_splits(cleaned, config)
    assert first == generate_splits(cleaned, config)
    changed = deepcopy(config)
    changed["splits"]["robustness_seeds"] = [42, 999]
    second = generate_splits(cleaned, changed)
    for key in ("val_idx", "test_idx", "pool_idx", "primary_train_idx"):
        assert first[key] == second[key]
    assert first["robustness_train_idx"]["42"] != second["robustness_train_idx"]["999"]


def test_overlap_is_rejected(cleaned, config):
    splits = generate_splits(cleaned, config)
    labels = cleaned[config["dataset"]["target_col"]]
    val_id = splits["val_idx"][0]
    position = next(i for i, row_id in enumerate(splits["test_idx"]) if labels[row_id] == labels[val_id])
    splits["test_idx"][position] = val_id
    with pytest.raises(ValueError, match="disjoint"):
        validate_splits(cleaned, splits, config)


def test_training_holdout_leakage_is_rejected(cleaned, config):
    splits = generate_splits(cleaned, config)
    splits["primary_train_idx"][0] = splits["val_idx"][0]
    with pytest.raises(ValueError, match="outside the allowed partition"):
        validate_splits(cleaned, splits, config)


def test_duplicate_indices_are_rejected(cleaned, config):
    splits = generate_splits(cleaned, config)
    splits["val_idx"][0] = splits["val_idx"][1]
    with pytest.raises(ValueError, match="duplicate row IDs"):
        validate_splits(cleaned, splits, config)


def test_class_ratio_drift_is_rejected(cleaned, config):
    splits = generate_splits(cleaned, config)
    target = config["dataset"]["target_col"]
    negatives = cleaned.loc[cleaned[target] == 0, "row_id"].tolist()
    splits["val_idx"] = negatives[:config["splits"]["val_size"]]
    with pytest.raises(ValueError, match="rounding tolerance"):
        validate_splits(cleaned, splits, config)


def test_broken_nesting_is_rejected(cleaned, config):
    splits = generate_splits(cleaned, config)
    small = splits["nested_train_idx"]["50"]
    target = config["dataset"]["target_col"]
    larger = set(splits["nested_train_idx"]["100"])
    replacement = next(row for row in splits["pool_idx"]
                       if row not in larger and cleaned.loc[row, target] == cleaned.loc[small[0], target])
    small[0] = replacement
    with pytest.raises(ValueError, match="must be nested"):
        validate_splits(cleaned, splits, config)


@pytest.mark.parametrize("change", [
    {"pool_size": 699}, {"sensitivity_train_sizes": [100, 50, 700]},
    {"primary_train_size": 250}, {"robustness_seeds": [101, 202]},
    {"test_size": -1},
])
def test_invalid_split_configuration(cleaned, config, change):
    config["splits"].update(change)
    with pytest.raises(ValueError):
        generate_splits(cleaned, config)


def test_corrupted_cleaned_row_ids_are_rejected(cleaned, config):
    cleaned.loc[0, "row_id"] = 99
    with pytest.raises(ValueError, match="source order"):
        validate_cleaned(cleaned, config)


def test_prepare_parquet_roundtrip_frozen_rerun_and_tamper_detection(tmp_path, monkeypatch, raw, config):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(pipeline, "verified_source", lambda *args: b"verified original")
    monkeypatch.setattr(pipeline, "read_workbook", lambda data: raw.copy())
    output = tmp_path / "processed"
    first = pipeline.prepare(tmp_path, output, config_path)
    assert first["status"] == "prepared"
    snapshots = {path.name: path.read_bytes() for path in output.iterdir()}
    restored = pd.read_parquet(output / "cleaned.parquet")
    pd.testing.assert_frame_equal(restored, clean_data(raw, config))
    splits = json.loads((output / "splits.json").read_text())
    assert splits["metadata"]["cleaned_parquet_sha256"] == pipeline.sha256(snapshots["cleaned.parquet"])
    validate_splits(restored, splits, config)
    assert pipeline.prepare(tmp_path, output, config_path)["status"] == "verified_cached"
    assert snapshots == {path.name: path.read_bytes() for path in output.iterdir()}
    (output / "splits.json").write_text("{}")
    with pytest.raises(ValueError, match="differ or are incomplete"):
        pipeline.prepare(tmp_path, output, config_path)
    assert (output / "cleaned.parquet").read_bytes() == snapshots["cleaned.parquet"]


def test_changed_source_archive_is_rejected(tmp_path, monkeypatch):
    contract = {"uci_id": 350}
    monkeypatch.setattr(pipeline, "load_contract", lambda path: contract)
    (tmp_path / pipeline.MANIFEST_NAME).write_text(json.dumps({
        "contract": contract, "files": {pipeline.ARCHIVE_NAME: {"sha256": "wrong"}},
    }))
    (tmp_path / pipeline.ARCHIVE_NAME).write_bytes(b"modified")
    with pytest.raises(ValueError, match="ZIP checksum changed"):
        pipeline.verified_source(tmp_path, tmp_path / "config.yaml")
