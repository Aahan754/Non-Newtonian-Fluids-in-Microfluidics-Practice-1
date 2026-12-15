"""Leakage-aware preparation of grouped scientific datasets for model training."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence
import json
import numpy as np


@dataclass
class TrainingBundle:
    x_train: np.ndarray
    y_train: np.ndarray
    x_validation: np.ndarray
    y_validation: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    manifest: dict[str, Any]


def grouped_split(records: list[dict[str, Any]], group_column: str, *,
                  seed: int = 17, train_fraction: float = 0.70,
                  validation_fraction: float = 0.15) -> dict[str, list[int]]:
    """Split by whole groups so related rows never cross train/validation/test.

    The remaining fraction is assigned to test. Groups are shuffled
    deterministically; at least one group is required in each partition.
    """
    if not records:
        raise ValueError("No records supplied")
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("Split fractions must be between 0 and 1")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("Train + validation fractions must be less than 1")
    groups = sorted({str(row[group_column]) for row in records
                     if row.get(group_column) is not None})
    if len(groups) < 3:
        raise ValueError("At least three distinct groups are required for grouped splitting")
    rng = np.random.default_rng(seed)
    shuffled = list(np.asarray(groups, dtype=object)[rng.permutation(len(groups))])
    n_train = max(1, int(round(len(groups) * train_fraction)))
    n_validation = max(1, int(round(len(groups) * validation_fraction)))
    if n_train + n_validation >= len(groups):
        n_train = len(groups) - 2
        n_validation = 1
    train_groups = set(shuffled[:n_train])
    validation_groups = set(shuffled[n_train:n_train + n_validation])
    test_groups = set(shuffled[n_train + n_validation:])
    result = {"train": [], "validation": [], "test": []}
    for i, row in enumerate(records):
        group = str(row[group_column])
        if group in train_groups:
            result["train"].append(i)
        elif group in validation_groups:
            result["validation"].append(i)
        elif group in test_groups:
            result["test"].append(i)
    if any(not result[k] for k in result):
        raise ValueError("A grouped split produced an empty partition")
    return result


def _fit_standardizer(values: np.ndarray) -> dict[str, list[float]]:
    mean = values.mean(axis=0)
    scale = values.std(axis=0)
    scale[scale == 0] = 1.0
    return {"mean": mean.tolist(), "scale": scale.tolist()}


def _apply_standardizer(values: np.ndarray, params: dict[str, list[float]]) -> np.ndarray:
    return (values - np.asarray(params["mean"])) / np.asarray(params["scale"])


def prepare_training_bundle(records: list[dict[str, Any]], *,
                            input_columns: Sequence[str],
                            target_columns: Sequence[str],
                            group_column: str,
                            seed: int = 17,
                            transform_log10: Sequence[str] = ()) -> TrainingBundle:
    """Build normalized arrays; fit all transforms on training groups only."""
    required = list(input_columns) + list(target_columns) + [group_column]
    clean: list[dict[str, Any]] = []
    for index, row in enumerate(records):
        if any(row.get(k) is None for k in required):
            continue
        copied = dict(row)
        try:
            for key in list(input_columns) + list(target_columns):
                copied[key] = float(copied[key])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Non-numeric training value in row {index}: {exc}") from exc
        for key in transform_log10:
            if copied[key] <= 0:
                raise ValueError(f"log10 transform requires positive values; {key} at row {index}")
            copied[f"log10_{key}"] = float(np.log10(copied[key]))
        clean.append(copied)
    if len(clean) < 3:
        raise ValueError("Fewer than three complete records remain")
    transformed_inputs = [f"log10_{c}" if c in transform_log10 else c
                          for c in input_columns]
    split = grouped_split(clean, group_column, seed=seed)
    x = np.asarray([[r[c] for c in transformed_inputs] for r in clean], dtype=np.float64)
    y = np.asarray([[r[c] for c in target_columns] for r in clean], dtype=np.float64)
    train_idx = np.asarray(split["train"], dtype=int)
    val_idx = np.asarray(split["validation"], dtype=int)
    test_idx = np.asarray(split["test"], dtype=int)
    x_scaler = _fit_standardizer(x[train_idx])
    y_scaler = _fit_standardizer(y[train_idx])
    x_scaled = _apply_standardizer(x, x_scaler)
    y_scaled = _apply_standardizer(y, y_scaler)
    groups_by_partition = {
        part: sorted({str(clean[i][group_column]) for i in indices})
        for part, indices in split.items()
    }
    manifest = {
        "rows_total": len(clean),
        "rows_by_partition": {k: len(v) for k, v in split.items()},
        "group_column": group_column,
        "groups_by_partition": groups_by_partition,
        "input_columns": transformed_inputs,
        "target_columns": list(target_columns),
        "log10_transforms": list(transform_log10),
        "normalization": {"method": "zscore", "fit_on": "train_only",
                          "inputs": x_scaler, "targets": y_scaler},
        "seed": seed,
        "split_method": "grouped; complete groups held out",
    }
    return TrainingBundle(
        x_scaled[train_idx].astype(np.float32), y_scaled[train_idx].astype(np.float32),
        x_scaled[val_idx].astype(np.float32), y_scaled[val_idx].astype(np.float32),
        x_scaled[test_idx].astype(np.float32), y_scaled[test_idx].astype(np.float32),
        manifest,
    )


def save_training_bundle(bundle: TrainingBundle, npz_path: str, manifest_path: str) -> None:
    """Save arrays and a JSON manifest without discarding split/provenance data."""
    np.savez_compressed(
        npz_path,
        x_train=bundle.x_train, y_train=bundle.y_train,
        x_validation=bundle.x_validation, y_validation=bundle.y_validation,
        x_test=bundle.x_test, y_test=bundle.y_test,
    )
    with open(manifest_path, "w", encoding="utf-8") as stream:
        json.dump(bundle.manifest, stream, indent=2)
        stream.write("\n")
