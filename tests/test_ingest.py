"""Small offline tests for raw ingestion failures and reproducibility."""

from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pytest

from src.data import ingest as module


@pytest.fixture
def contract():
    return {
        "uci_id": 350, "n_total": 4, "id_col": "ID",
        "raw_target_col": "default payment next month",
        "feature_columns": module.FEATURE_COLUMNS,
    }


@pytest.fixture
def frame(contract):
    data = pd.DataFrame({column: [0, 0, 0, 0] for column in module.FEATURE_COLUMNS})
    data.insert(0, "ID", [1, 2, 3, 4])
    data["LIMIT_BAL"] = 20000
    data["SEX"] = 1
    data["AGE"] = 25
    data["EDUCATION"] = [0, 5, 6, 4]
    data["MARRIAGE"] = [0, 1, 2, 3]
    data["PAY_0"] = [-2, -1, 0, 2]
    data["BILL_AMT1"] = [-100, 0, 100, 500]
    data["PAY_AMT1"] = 5000
    data[contract["raw_target_col"]] = [0, 1, 0, 1]
    return data


def archive_bytes(name=module.WORKBOOK_NAME, content=b"original workbook"):
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.writestr(name, content)
    return buffer.getvalue()


def test_valid_raw_preserves_legacy_codes_and_negative_balances(frame, contract):
    before = frame.copy(deep=True)
    module.validate_raw(frame, contract)
    pd.testing.assert_frame_equal(frame, before)


@pytest.mark.parametrize("change, message", [
    (lambda df: df.drop(columns="AGE"), "schema mismatch"),
    (lambda df: df.assign(unexpected=0), "schema mismatch"),
    (lambda df: df.iloc[:-1], "Expected 4 rows"),
    (lambda df: df.assign(ID=1), "IDs must be unique"),
    (lambda df: df.assign(AGE=float("nan")), "missing values"),
    (lambda df: df.assign(AGE="not numeric"), "numeric values"),
    (lambda df: df.assign(AGE=float("inf")), "nonfinite"),
    (lambda df: df.assign(AGE=25.5), "integer-valued"),
    (lambda df: df.assign(SEX=3), "Unexpected codes"),
    (lambda df: df.assign(PAY_0=10), "Unexpected codes"),
    (lambda df: df.assign(AGE=0), "must be positive"),
    (lambda df: df.assign(**{"default payment next month": 2}), "binary labels"),
    (lambda df: df.assign(**{"default payment next month": 0}), "binary labels"),
])
def test_invalid_raw_is_rejected(frame, contract, change, message):
    with pytest.raises(module.IngestionError, match=message):
        module.validate_raw(change(frame), contract)


def test_duplicate_columns_rejected(frame, contract):
    frame.columns = ["ID", "ID", *frame.columns[2:]]
    with pytest.raises(module.IngestionError, match="Duplicate column"):
        module.validate_raw(frame, contract)


def test_column_order_rejected(frame, contract):
    with pytest.raises(module.IngestionError, match="column order"):
        module.validate_raw(frame[frame.columns[::-1]], contract)


def test_profile_reports_duplicates_without_dropping_rows(frame, contract):
    frame.iloc[1, 1:] = frame.iloc[0, 1:]
    before = frame.copy(deep=True)
    profile = module.build_profile(frame, contract)
    assert profile["n_rows"] == 4
    assert profile["duplicate_predictor_rows"] == 1
    assert profile["duplicate_predictor_and_target_rows"] == 1
    assert profile["numeric_ranges"]["BILL_AMT1"]["min"] == -100
    assert sum(profile["target_counts"].values()) == 4
    pd.testing.assert_frame_equal(frame, before)


def test_original_archive_member_preserved():
    assert module.extract_workbook(archive_bytes()) == b"original workbook"


@pytest.mark.parametrize("payload", [b"not a zip", archive_bytes("wrong.xls")])
def test_bad_archives_rejected(payload):
    with pytest.raises(module.IngestionError):
        module.extract_workbook(payload)


def test_reader_uses_descriptive_header_and_preserves_row_order(monkeypatch, frame):
    sheet = pd.DataFrame([
        [None] * len(frame.columns), frame.columns.tolist(), *frame.values.tolist(),
    ])
    monkeypatch.setattr(module.pd, "read_excel", lambda *args, **kwargs: sheet)
    result = module.read_workbook(b"workbook")
    pd.testing.assert_frame_equal(result, frame, check_dtype=False)


def test_reader_detects_duplicate_header_before_pandas_can_rename_it(monkeypatch):
    sheet = pd.DataFrame([["X1", "X2"], ["ID", "ID"], [1, 2]])
    monkeypatch.setattr(module.pd, "read_excel", lambda *args, **kwargs: sheet)
    with pytest.raises(module.IngestionError, match="duplicate column"):
        module.read_workbook(b"workbook")


def test_unreadable_workbook_rejected():
    with pytest.raises(module.IngestionError, match="Cannot read"):
        module.read_workbook(b"not an Excel workbook")


@pytest.fixture
def offline_ingestion(monkeypatch, tmp_path, frame, contract):
    monkeypatch.setattr(module, "load_contract", lambda path: contract)
    monkeypatch.setattr(module, "read_workbook", lambda data: frame.copy())
    source = tmp_path / "source.zip"
    source.write_bytes(archive_bytes())
    return tmp_path / "raw", Path("unused.yaml"), source


def test_repeat_run_is_offline_and_byte_identical(offline_ingestion, monkeypatch):
    raw_dir, config, source = offline_ingestion
    first = module.ingest(raw_dir, config, source)
    snapshots = {path.name: path.read_bytes() for path in raw_dir.iterdir()}
    monkeypatch.setattr(module, "download_archive", lambda: pytest.fail("Cache attempted network access"))
    second = module.ingest(raw_dir, config)
    assert first["status"] == "ingested"
    assert second["status"] == "verified_cached"
    assert first["manifest"] == second["manifest"]
    assert snapshots == {path.name: path.read_bytes() for path in raw_dir.iterdir()}
    assert (raw_dir / module.WORKBOOK_NAME).read_bytes() == b"original workbook"


@pytest.mark.parametrize("name", [module.ARCHIVE_NAME, module.WORKBOOK_NAME, module.PROFILE_NAME])
def test_cached_file_tampering_rejected(offline_ingestion, name):
    raw_dir, config, source = offline_ingestion
    module.ingest(raw_dir, config, source)
    (raw_dir / name).write_bytes(b"changed")
    with pytest.raises(module.IngestionError, match="checksum changed"):
        module.ingest(raw_dir, config)


def test_invalid_input_publishes_no_artifacts(offline_ingestion, monkeypatch):
    raw_dir, config, source = offline_ingestion
    monkeypatch.setattr(module, "read_workbook", lambda data: pd.DataFrame())
    with pytest.raises(module.IngestionError):
        module.ingest(raw_dir, config, source)
    assert list(raw_dir.iterdir()) == []


def test_partial_run_is_not_silently_overwritten(offline_ingestion):
    raw_dir, config, source = offline_ingestion
    raw_dir.mkdir()
    original = raw_dir / module.WORKBOOK_NAME
    original.write_bytes(b"keep me")
    with pytest.raises(module.IngestionError, match="Partial ingestion"):
        module.ingest(raw_dir, config, source)
    assert original.read_bytes() == b"keep me"


def test_changed_contract_is_rejected(offline_ingestion):
    raw_dir, config, source = offline_ingestion
    module.ingest(raw_dir, config, source)
    path = raw_dir / module.MANIFEST_NAME
    manifest = json.loads(path.read_text())
    manifest["contract"]["n_total"] = 999
    path.write_text(json.dumps(manifest))
    with pytest.raises(module.IngestionError, match="contract differs"):
        module.ingest(raw_dir, config)


def test_wrong_dataset_configuration_rejected(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("dataset:\n  uci_id: 1\n  n_total: 30000\n")
    with pytest.raises(module.IngestionError, match="requires UCI dataset 350"):
        module.load_contract(path)
