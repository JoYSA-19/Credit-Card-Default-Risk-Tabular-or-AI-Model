"""Frozen binary-stratified partitions and nested training subsets.

Class counts use nearest-integer allocation (half rounded up). A per-class
permutation lets training sizes share prefixes, guaranteeing nested membership.
All serialized indices are row_id values, never the source Excel IDs.
"""

import numpy as np
import pandas as pd


def _positive_count(size: int, positive_rate: float) -> int:
    return int(np.floor(size * positive_rate + 0.5))


def _class_order(ids: np.ndarray, labels: np.ndarray, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    return {label: rng.permutation(ids[labels[ids] == label]) for label in (0, 1)}


def _take(order: dict, size: int) -> list[int]:
    total = sum(len(values) for values in order.values())
    positive = _positive_count(size, len(order[1]) / total)
    counts = {0: size - positive, 1: positive}
    if size <= 0 or size > total or any(counts[label] > len(order[label]) for label in (0, 1)):
        raise ValueError(f"Cannot draw stratified subset of size {size}.")
    return sorted(np.concatenate([order[label][:counts[label]] for label in (0, 1)]).tolist())


def _validate_settings(settings: dict, n_rows: int) -> None:
    sizes = [settings[key] for key in ("val_size", "test_size", "pool_size", "primary_train_size")]
    sensitivity = settings["sensitivity_train_sizes"]
    if not sensitivity:
        raise ValueError("Sensitivity sizes must not be empty.")
    if any(type(size) is not int or size <= 0 for size in sizes + sensitivity):
        raise ValueError("Split sizes must be positive integers.")
    if sum(sizes[:3]) != n_rows:
        raise ValueError("Validation, test, and pool sizes must sum to n_total.")
    if sensitivity != sorted(set(sensitivity)) or sensitivity[-1] != settings["pool_size"]:
        raise ValueError("Sensitivity sizes must be increasing, unique, and end at pool_size.")
    if settings["primary_train_size"] not in sensitivity:
        raise ValueError("Sensitivity sizes must include primary_train_size.")
    seeds = settings["robustness_seeds"]
    if not seeds or len(set(seeds)) != len(seeds) or settings["base_seed"] not in seeds:
        raise ValueError("Robustness seeds must be unique and include base_seed.")
    if any(type(seed) is not int or seed < 0 for seed in [settings["base_seed"], *seeds]):
        raise ValueError("Seeds must be nonnegative integers.")


def generate_splits(frame: pd.DataFrame, config: dict) -> dict:
    settings = config["splits"]
    _validate_settings(settings, len(frame))
    ids = frame["row_id"].to_numpy()
    labels = frame[config["dataset"]["target_col"]].to_numpy()
    if not np.array_equal(ids, np.arange(len(frame))) or set(labels) != {0, 1}:
        raise ValueError("Splitting requires ordered row IDs and binary labels.")
    order = _class_order(ids, labels, settings["base_seed"])
    rate = float(labels.mean())
    partitions = {"val_idx": [], "test_idx": [], "pool_idx": []}
    for label in (0, 1):
        n_val_positive = _positive_count(settings["val_size"], rate)
        n_test_positive = _positive_count(settings["test_size"], rate)
        n_val = n_val_positive if label == 1 else settings["val_size"] - n_val_positive
        n_test = n_test_positive if label == 1 else settings["test_size"] - n_test_positive
        partitions["val_idx"].extend(order[label][:n_val].tolist())
        partitions["test_idx"].extend(order[label][n_val:n_val + n_test].tolist())
        partitions["pool_idx"].extend(order[label][n_val + n_test:].tolist())
    partitions = {key: sorted(values) for key, values in partitions.items()}
    pool = np.array(partitions["pool_idx"], dtype=np.int64)
    training_order = _class_order(pool, labels, settings["base_seed"])
    nested = {str(size): _take(training_order, size) for size in settings["sensitivity_train_sizes"]}
    result = {
        **partitions,
        "primary_train_idx": nested[str(settings["primary_train_size"])],
        "nested_train_idx": nested,
        "robustness_train_idx": {
            str(seed): _take(_class_order(pool, labels, seed), settings["primary_train_size"])
            for seed in settings["robustness_seeds"]
        },
    }
    validate_splits(frame, result, config)
    return result


def validate_splits(frame: pd.DataFrame, splits: dict, config: dict) -> dict:
    """Reject overlap, invalid membership, broken nesting, and class-ratio drift."""
    settings = config["splits"]
    _validate_settings(settings, len(frame))
    labels = frame[config["dataset"]["target_col"]].to_numpy()
    if not np.array_equal(frame["row_id"].to_numpy(), np.arange(len(frame))) or set(labels) != {0, 1}:
        raise ValueError("Validation requires ordered row IDs and binary labels.")
    universe = set(frame["row_id"].tolist())
    global_rate = float(labels.mean())
    summary = {}

    def check(name: str, indices: list, size: int, parent: set, reference_rate: float) -> set:
        if any(type(value) is not int for value in indices):
            raise ValueError(f"{name}: indices must be integer row IDs.")
        members = set(indices)
        if len(indices) != size or len(members) != size:
            raise ValueError(f"{name}: wrong size or duplicate row IDs.")
        if not members <= parent:
            raise ValueError(f"{name}: row IDs outside the allowed partition.")
        positive = int(labels[indices].sum())
        # Counts are integral: at most one borrower from the exact ideal count.
        if abs(positive - size * reference_rate) > 1 + 1e-9:
            raise ValueError(f"{name}: class ratio exceeds one-row rounding tolerance.")
        summary[name] = {
            "n_rows": size, "n_default": positive, "n_nondefault": size - positive,
            "default_rate": positive / size,
            "absolute_rate_difference_from_full_data": abs(positive / size - global_rate),
        }
        return members

    val = check("val", splits["val_idx"], settings["val_size"], universe, global_rate)
    test = check("test", splits["test_idx"], settings["test_size"], universe, global_rate)
    pool = check("pool", splits["pool_idx"], settings["pool_size"], universe, global_rate)
    overlaps = {"val_test": len(val & test), "val_pool": len(val & pool), "test_pool": len(test & pool)}
    if any(overlaps.values()) or val | test | pool != universe:
        raise ValueError("Validation, test, and pool must be disjoint and cover all rows.")
    pool_rate = float(labels[splits["pool_idx"]].mean())
    check("primary_train", splits["primary_train_idx"], settings["primary_train_size"], pool, pool_rate)
    nested = splits["nested_train_idx"]
    if set(nested) != {str(size) for size in settings["sensitivity_train_sizes"]}:
        raise ValueError("Nested training sizes do not match configuration.")
    previous = set()
    for size in settings["sensitivity_train_sizes"]:
        members = check(f"nested_{size}", nested[str(size)], size, pool, pool_rate)
        if not previous <= members:
            raise ValueError("Training subsets must be nested.")
        previous = members
    if nested[str(settings["primary_train_size"])] != splits["primary_train_idx"]:
        raise ValueError("Primary training rows must equal the matching nested subset.")
    robustness = splits["robustness_train_idx"]
    if set(robustness) != {str(seed) for seed in settings["robustness_seeds"]}:
        raise ValueError("Robustness seeds do not match configuration.")
    for seed in settings["robustness_seeds"]:
        check(f"robustness_{seed}", robustness[str(seed)], settings["primary_train_size"], pool, pool_rate)
    if robustness[str(settings["base_seed"])] != splits["primary_train_idx"]:
        raise ValueError("Base-seed robustness rows must equal primary training rows.")
    return {
        "full_data_default_rate": global_rate,
        "overlap_counts": overlaps,
        "all_training_subsets_exclude_val_and_test": True,
        "nested_subsets_verified": True,
        "ratio_tolerance": "At most one borrower from each parent partition's ideal class count.",
        "partitions": summary,
    }
