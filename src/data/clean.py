"""Deterministic, row-preserving cleaning; learned transforms belong to model runs."""

import numpy as np
import pandas as pd

from src.data.ingest import FEATURE_COLUMNS, validate_raw


def validate_cleaned(frame: pd.DataFrame, config: dict) -> None:
    target = config["dataset"]["target_col"]
    expected = ["row_id", *FEATURE_COLUMNS, target]
    if frame.columns.tolist() != expected:
        raise ValueError("Cleaned schema must be row_id, 23 features, and the target.")
    if len(frame) != config["dataset"]["n_total"]:
        raise ValueError("Cleaning must preserve every source row.")
    if frame.isna().any().any() or not all(dtype == np.dtype("int64") for dtype in frame.dtypes):
        raise ValueError("All cleaned columns must be nonmissing int64 values.")
    if not np.array_equal(frame["row_id"].to_numpy(), np.arange(len(frame))):
        raise ValueError("row_id must preserve source order as 0..n_total-1.")
    if set(frame[target].unique()) != {0, 1}:
        raise ValueError("Cleaned labels must contain both binary classes.")
    if not set(frame["EDUCATION"].unique()) <= {1, 2, 3, 4}:
        raise ValueError("Unexpected cleaned EDUCATION codes.")
    if not set(frame["MARRIAGE"].unique()) <= {1, 2, 3}:
        raise ValueError("Unexpected cleaned MARRIAGE codes.")


def clean_data(raw: pd.DataFrame, config: dict) -> pd.DataFrame:
    dataset = config["dataset"]
    rules = config["preprocessing"]
    validate_raw(raw, dataset)
    if rules["drop_cols"] != [dataset["id_col"]]:
        raise ValueError("The cleaning contract drops only the source ID.")
    if rules["resampling"] != "none" or rules["keep_pay_codes_intact"] is not True:
        raise ValueError("The benchmark requires natural class ratios and unchanged PAY codes.")
    result = raw.drop(columns=rules["drop_cols"]).rename(
        columns={dataset["raw_target_col"]: dataset["target_col"]}
    ).copy()
    # No sorting or index-based joins: IDs refer to the preserved source positions.
    result.insert(0, "row_id", np.arange(len(result), dtype=np.int64))
    education_keys = [int(key) for key in rules["education_collapse"]]
    education_values = set(rules["education_collapse"].values())
    if len(education_values) != 1:
        raise ValueError("Education collapse rules must produce one target code.")
    result["EDUCATION"] = np.where(
        result["EDUCATION"].isin(education_keys),
        next(iter(education_values)),
        result["EDUCATION"],
    ).astype("int64")
    marriage_keys = [int(key) for key in rules["marriage_collapse"]]
    marriage_values = set(rules["marriage_collapse"].values())
    if len(marriage_values) != 1:
        raise ValueError("Marriage collapse rules must produce one target code.")
    result["MARRIAGE"] = np.where(
        result["MARRIAGE"].isin(marriage_keys),
        next(iter(marriage_values)),
        result["MARRIAGE"],
    ).astype("int64")
    result = result.astype("int64").reset_index(drop=True)
    validate_cleaned(result, config)
    return result
