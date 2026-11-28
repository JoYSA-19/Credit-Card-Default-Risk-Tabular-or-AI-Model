"""Preserve, validate, and profile the original UCI credit-default workbook.

Run from the repository root: python -m src.data.ingest
No cleaning, encoding, scaling, or splitting happens in this module.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd
import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_URL = (
    "https://archive.ics.uci.edu/static/public/350/"
    "default%2Bof%2Bcredit%2Bcard%2Bclients.zip"
)
DATASET_URL = "https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients"
WORKBOOK_NAME = "default of credit card clients.xls"
ARCHIVE_NAME = "uci_350_original.zip"
FEATURE_COLUMNS = (
    ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"]
    + ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    + [f"BILL_AMT{i}" for i in range(1, 7)]
    + [f"PAY_AMT{i}" for i in range(1, 7)]
)
MANIFEST_NAME = "ingestion_manifest.json"
PROFILE_NAME = "raw_profile.json"


class IngestionError(ValueError):
    """The input does not satisfy the project's raw-data contract."""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_contract(config_path: Path) -> dict:
    with config_path.open(encoding="utf-8") as stream:
        dataset = yaml.safe_load(stream)["dataset"]
    if dataset["uci_id"] != 350 or dataset["n_total"] != 30000:
        raise IngestionError("This ingester requires UCI dataset 350 with 30,000 rows.")
    return {
        "uci_id": dataset["uci_id"],
        "n_total": dataset["n_total"],
        "id_col": dataset["id_col"],
        "raw_target_col": dataset["raw_target_col"],
        "feature_columns": FEATURE_COLUMNS,
    }


def download_archive() -> bytes:
    with urlopen(SOURCE_URL, timeout=60) as response:
        return response.read()


def extract_workbook(archive_bytes: bytes) -> bytes:
    """Read exactly the expected member; never extract arbitrary archive paths."""
    try:
        with ZipFile(BytesIO(archive_bytes)) as archive:
            members = [
                name for name in archive.namelist()
                if Path(name).name == WORKBOOK_NAME
            ]
            if len(members) != 1:
                raise IngestionError("Archive must contain exactly one expected UCI workbook.")
            return archive.read(members[0])
    except BadZipFile as exc:
        raise IngestionError("Source is not a readable ZIP archive.") from exc


def read_workbook(workbook_bytes: bytes) -> pd.DataFrame:
    try:
        # Row 0 contains X1..X23/Y; row 1 contains the descriptive names.
        # Read the header as data first so pandas cannot hide duplicate names.
        sheet = pd.read_excel(BytesIO(workbook_bytes), header=None, engine="xlrd")
    except ImportError as exc:
        raise IngestionError("Reading the original .xls requires xlrd>=2.0.") from exc
    except Exception as exc:
        raise IngestionError(f"Cannot read UCI workbook: {exc}") from exc
    if len(sheet) < 3:
        raise IngestionError("Workbook is empty or missing its two header rows.")
    header = sheet.iloc[1].tolist()
    if len(set(header)) != len(header):
        raise IngestionError("Workbook contains duplicate column names.")
    frame = sheet.iloc[2:].copy().reset_index(drop=True)
    frame.columns = header
    return frame


def validate_raw(frame: pd.DataFrame, contract: dict) -> None:
    expected = [contract["id_col"], *FEATURE_COLUMNS, contract["raw_target_col"]]
    if frame.columns.has_duplicates:
        raise IngestionError("Duplicate column names in raw data.")
    missing = sorted(set(expected) - set(frame.columns), key=str)
    extra = sorted(set(frame.columns) - set(expected), key=str)
    if missing or extra:
        raise IngestionError(f"Raw schema mismatch: missing={missing}, unexpected={extra}.")
    if frame.columns.tolist() != expected:
        raise IngestionError("Raw column order differs from the expected UCI workbook.")
    if len(frame) != contract["n_total"]:
        raise IngestionError(f"Expected {contract['n_total']} rows, got {len(frame)}.")
    if frame.isna().any().any():
        raise IngestionError("Raw data contains missing values.")
    try:
        numeric = frame.apply(pd.to_numeric, errors="raise")
    except (ValueError, TypeError) as exc:
        raise IngestionError("All raw columns must contain numeric values.") from exc
    values = numeric.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise IngestionError("Raw data contains nonfinite values.")
    if not (values == np.floor(values)).all():
        raise IngestionError("Expected integer-valued UCI observations.")
    if not numeric[contract["id_col"]].is_unique:
        raise IngestionError("Raw IDs must be unique.")
    if set(numeric[contract["raw_target_col"]].unique()) != {0, 1}:
        raise IngestionError("Target must contain both binary labels 0 and 1 only.")
    domains = {"SEX": {1, 2}, "EDUCATION": set(range(7)), "MARRIAGE": set(range(4))}
    domains.update({column: set(range(-2, 10)) for column in FEATURE_COLUMNS[5:11]})
    for column, allowed in domains.items():
        unexpected = set(numeric[column].unique()) - allowed
        if unexpected:
            raise IngestionError(f"Unexpected codes in {column}: {sorted(unexpected)}.")
    if (numeric["AGE"] <= 0).any() or (numeric["LIMIT_BAL"] <= 0).any():
        raise IngestionError("AGE and LIMIT_BAL must be positive.")
    # Negative bill balances are legitimate; preserve them unchanged.


def build_profile(frame: pd.DataFrame, contract: dict) -> dict:
    numeric = frame.apply(pd.to_numeric, errors="raise")
    category_columns = ["SEX", "EDUCATION", "MARRIAGE"] + FEATURE_COLUMNS[5:11]
    counts = lambda column: {
        str(int(key)): int(value)
        for key, value in numeric[column].value_counts().sort_index().items()
    }
    return {
        "n_rows": len(frame),
        "n_columns": len(frame.columns),
        "columns": frame.columns.tolist(),
        "dtypes": {column: str(dtype) for column, dtype in numeric.dtypes.items()},
        "missing_counts": {column: int(count) for column, count in frame.isna().sum().items()},
        "target_counts": counts(contract["raw_target_col"]),
        "default_rate": float(numeric[contract["raw_target_col"]].mean()),
        "categorical_counts": {column: counts(column) for column in category_columns},
        "numeric_ranges": {
            column: {"min": int(numeric[column].min()), "max": int(numeric[column].max())}
            for column in numeric.columns
        },
        "duplicate_full_rows": int(frame.duplicated().sum()),
        "duplicate_predictor_rows": int(frame.duplicated(subset=FEATURE_COLUMNS).sum()),
        "duplicate_predictor_and_target_rows": int(
            frame.duplicated(subset=FEATURE_COLUMNS + [contract["raw_target_col"]]).sum()
        ),
        "notes": [
            "Dtypes describe numeric interpretation; the saved workbook is unchanged.",
            "Duplicate counts count occurrences after the first; no rows were removed.",
            "EDUCATION, MARRIAGE, and repayment codes are preserved without recoding.",
        ],
    }


def json_bytes(value: dict) -> bytes:
    return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8")


def ingest(raw_dir: Path, config_path: Path, source: Path | None = None) -> dict:
    contract = load_contract(config_path)
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths = {name: raw_dir / name for name in [ARCHIVE_NAME, WORKBOOK_NAME, PROFILE_NAME, MANIFEST_NAME]}
    if paths[MANIFEST_NAME].exists():
        manifest = json.loads(paths[MANIFEST_NAME].read_text(encoding="utf-8"))
        if manifest["contract"] != contract:
            raise IngestionError("Cached ingestion contract differs from current configuration.")
        for name in [ARCHIVE_NAME, WORKBOOK_NAME, PROFILE_NAME]:
            if not paths[name].is_file() or sha256(paths[name].read_bytes()) != manifest["files"][name]["sha256"]:
                raise IngestionError(f"Cached file is missing or checksum changed: {name}.")
        if source is not None and sha256(source.read_bytes()) != manifest["files"][ARCHIVE_NAME]["sha256"]:
            raise IngestionError("Local source differs from the cached archive. Use a new --raw-dir.")
        validate_raw(read_workbook(paths[WORKBOOK_NAME].read_bytes()), contract)
        return {"status": "verified_cached", "raw_dir": str(raw_dir), "manifest": manifest}
    if any(path.exists() for path in paths.values()):
        raise IngestionError("Partial ingestion outputs found. Inspect them or use a new --raw-dir.")

    archive_bytes = source.read_bytes() if source is not None else download_archive()
    workbook_bytes = extract_workbook(archive_bytes)
    frame = read_workbook(workbook_bytes)
    validate_raw(frame, contract)
    profile_bytes = json_bytes(build_profile(frame, contract))
    contents = {ARCHIVE_NAME: archive_bytes, WORKBOOK_NAME: workbook_bytes, PROFILE_NAME: profile_bytes}
    manifest = {
        "schema_version": 1,
        "dataset_name": "UCI Default of Credit Card Clients",
        "dataset_url": DATASET_URL,
        "dataset_doi": "10.24432/C55S3H",
        "license": "CC BY 4.0",
        "acquisition_method": "local_archive" if source is not None else "https_download",
        "acquisition_source": str(source.resolve()) if source is not None else SOURCE_URL,
        "acquired_at_utc": datetime.now(timezone.utc).isoformat(),
        "contract": contract,
        "files": {name: {"sha256": sha256(data), "size_bytes": len(data)} for name, data in contents.items()},
        "parser": {"engine": "xlrd", "header_row_zero_based": 1, "pandas_version": pd.__version__},
    }
    # Validate everything before publishing. The manifest is the completion marker
    # and is written last, so interrupted runs cannot be mistaken for complete ones.
    for name, data in {**contents, MANIFEST_NAME: json_bytes(manifest)}.items():
        temp = paths[name].with_name(name + ".tmp")
        temp.write_bytes(data)
        temp.replace(paths[name])
    return {"status": "ingested", "raw_dir": str(raw_dir), "manifest": manifest}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/experiments.yaml")
    parser.add_argument("--raw-dir", type=Path, default=REPO_ROOT / "data/raw")
    parser.add_argument("--source", type=Path, help="Optional previously downloaded original UCI ZIP (offline).")
    args = parser.parse_args()
    try:
        result = ingest(args.raw_dir, args.config, args.source)
    except (IngestionError, OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"Ingestion failed: {exc}\n")
    print(json.dumps({key: value for key, value in result.items() if key != "manifest"}, indent=2))


if __name__ == "__main__":
    main()
