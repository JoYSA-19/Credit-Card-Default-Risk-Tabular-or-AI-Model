"""Build cleaned.parquet, splits.json, and split_report.json from verified raw data."""

import argparse
from io import BytesIO
import json
from pathlib import Path

import pandas as pd
import yaml

from src.data.clean import clean_data, validate_cleaned
from src.data.ingest import (
    ARCHIVE_NAME, MANIFEST_NAME, REPO_ROOT, WORKBOOK_NAME,
    extract_workbook, json_bytes, load_contract, read_workbook, sha256,
)
from src.data.split import generate_splits, validate_splits


def verified_source(raw_dir: Path, config_path: Path) -> bytes:
    """Use the preserved original ZIP, independently of copies opened in Excel."""
    manifest = json.loads((raw_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    if manifest["contract"] != load_contract(config_path):
        raise ValueError("Raw ingestion contract differs from the current configuration.")
    archive_bytes = (raw_dir / ARCHIVE_NAME).read_bytes()
    if sha256(archive_bytes) != manifest["files"][ARCHIVE_NAME]["sha256"]:
        raise ValueError("Original raw ZIP checksum changed.")
    workbook_bytes = extract_workbook(archive_bytes)
    if sha256(workbook_bytes) != manifest["files"][WORKBOOK_NAME]["sha256"]:
        raise ValueError("Archived workbook checksum differs from the ingestion manifest.")
    return workbook_bytes


def prepare(raw_dir: Path, output_dir: Path, config_path: Path) -> dict:
    config_bytes = config_path.read_bytes()
    config = yaml.safe_load(config_bytes)
    raw_bytes = verified_source(raw_dir, config_path)
    cleaned = clean_data(read_workbook(raw_bytes), config)
    splits = generate_splits(cleaned, config)
    report = validate_splits(cleaned, splits, config)
    buffer = BytesIO()
    cleaned.to_parquet(buffer, engine="pyarrow", index=False)
    parquet_bytes = buffer.getvalue()
    restored = pd.read_parquet(BytesIO(parquet_bytes), engine="pyarrow")
    validate_cleaned(restored, config)
    pd.testing.assert_frame_equal(cleaned, restored)
    splits["metadata"] = {
        "schema_version": 1,
        "algorithm": "numpy_default_rng_per_class_v1_nearest_integer_half_up",
        "index_semantics": "row_id (zero-based source order), not Excel ID",
        "source_workbook_sha256": sha256(raw_bytes),
        "source": f"{ARCHIVE_NAME}/{WORKBOOK_NAME}",
        "cleaned_parquet_sha256": sha256(parquet_bytes),
        "config": {key: config[key] for key in ("dataset", "preprocessing", "splits")},
    }
    contents = {
        "cleaned.parquet": parquet_bytes,
        "split_report.json": json_bytes(report),
        "splits.json": json_bytes(splits),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    if any((output_dir / name).exists() for name in contents):
        # Frozen artifacts must never be silently replaced with another split.
        if not all((output_dir / name).is_file() and (output_dir / name).read_bytes() == data
                   for name, data in contents.items()):
            raise ValueError("Existing processed artifacts differ or are incomplete. Use a new --output-dir.")
        status = "verified_cached"
    else:
        # splits.json is published last and binds the workbook and parquet hashes.
        for name, data in contents.items():
            temp = output_dir / (name + ".tmp")
            temp.write_bytes(data)
            temp.replace(output_dir / name)
        status = "prepared"
    return {"status": status, "output_dir": str(output_dir), **report}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/experiments.yaml")
    parser.add_argument("--raw-dir", type=Path, default=REPO_ROOT / "data/raw")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "data/processed")
    args = parser.parse_args()
    try:
        result = prepare(args.raw_dir, args.output_dir, args.config)
    except (OSError, ValueError, KeyError, ImportError) as exc:
        parser.exit(1, f"Data preparation failed: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
