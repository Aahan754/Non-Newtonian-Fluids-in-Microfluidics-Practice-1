"""Configurable scientific input schemas and missing-input-safe preprocessing.

The selected feature list defines a model's input contract. Optional values may be
omitted at inference; they are imputed using training-only statistics and paired
with explicit availability flags. No physical defaults are invented.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Mapping, Sequence
import numpy as np

from .training import grouped_split


@dataclass(frozen=True)
class InputField:
    name: str
    unit: str | None = None
    required: bool = False
    transform: str = "identity"  # identity | log10
    include_missing_flag: bool = True
    description: str = ""

    def __post_init__(self):
        if not self.name:
            raise ValueError("Input field name cannot be empty")
        if self.transform not in {"identity", "log10"}:
            raise ValueError("transform must be 'identity' or 'log10'")


@dataclass(frozen=True)
class InputProfile:
    name: str
    fields: tuple[InputField, ...]
    target_columns: tuple[str, ...]
    group_column: str
    allow_partial_inputs: bool = True

    def __post_init__(self):
        names = [f.name for f in self.fields]
        if len(names) != len(set(names)):
            raise ValueError("Input field names must be unique")
        if not self.target_columns:
            raise ValueError("At least one target column is required")
        if self.group_column in names or self.group_column in self.target_columns:
            raise ValueError("Group column cannot also be an input or target")


@dataclass
class ConfigurableBundle:
    x_train: np.ndarray
    y_train: np.ndarray
    x_validation: np.ndarray
    y_validation: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    manifest: dict[str, Any]


def inspect_records(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize columns, observed coverage, and numeric suitability."""
    if not records:
        raise ValueError("No records supplied")
    keys = sorted(set().union(*(r.keys() for r in records)))
    columns = {}
    for key in keys:
        vals = [r.get(key) for r in records]
        observed = [v for v in vals if v is not None]
        numeric = True
        for value in observed:
            try:
                number = float(value)
                if not np.isfinite(number):
                    numeric = False
                    break
            except (TypeError, ValueError):
                numeric = False
                break
        columns[key] = {
            "observed": len(observed),
            "missing": len(vals) - len(observed),
            "coverage": len(observed) / len(vals),
            "numeric": numeric and bool(observed),
            "examples": observed[:3],
        }
    return {"rows": len(records), "columns": columns}


def _numeric(value: Any, field: InputField, row_index: int) -> float | None:
    if value is None:
        return None
    try:
        x = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Input {field.name!r} is non-numeric at row {row_index}") from exc
    if not np.isfinite(x):
        return None
    if field.transform == "log10":
        if x <= 0:
            raise ValueError(f"log10 input {field.name!r} must be positive at row {row_index}")
        return float(np.log10(x))
    return x


def prepare_configurable_bundle(
    records: list[dict[str, Any]], profile: InputProfile, *, seed: int = 17,
    train_fraction: float = 0.70, validation_fraction: float = 0.15,
) -> ConfigurableBundle:
    """Build a leakage-safe bundle for a user-selected subset of inputs.

    Missing optional values are median-imputed from training rows and accompanied
    by an availability flag. A field missing in every row is omitted. Targets and
    grouping labels are never imputed. Features are split by whole groups first.
    """
    if not records:
        raise ValueError("No records supplied")
    for target in profile.target_columns:
        if not any(r.get(target) is not None for r in records):
            raise ValueError(f"Target {target!r} is absent from all records")
    if not any(r.get(profile.group_column) is not None for r in records):
        raise ValueError(f"Group column {profile.group_column!r} is absent")

    split = grouped_split(
        records, profile.group_column, seed=seed,
        train_fraction=train_fraction, validation_fraction=validation_fraction,
    )
    train_idx = np.asarray(split["train"], dtype=int)
    val_idx = np.asarray(split["validation"], dtype=int)
    test_idx = np.asarray(split["test"], dtype=int)

    retained: list[InputField] = []
    dropped: dict[str, str] = {}
    raw_by_field: dict[str, list[float | None]] = {}
    for field in profile.fields:
        values = []
        for i, row in enumerate(records):
            raw = row.get(field.name)
            if raw is None and field.required:
                raise ValueError(f"Required input {field.name!r} is missing at row {i}")
            values.append(_numeric(raw, field, i))
        if not any(v is not None for v in values):
            if field.required:
                raise ValueError(f"Required input {field.name!r} is absent from all rows")
            dropped[field.name] = "not present in any record"
            continue
        if not any(v is not None for v in (values[i] for i in train_idx)):
            dropped[field.name] = "no observed values in training partition; excluded to avoid leakage"
            continue
        retained.append(field)
        raw_by_field[field.name] = values

    if not retained:
        raise ValueError("No usable input fields remain after checking data coverage")

    # Targets must be complete; silently imputing target labels would fabricate supervision.
    target_rows, kept_indices = [], []
    for i, row in enumerate(records):
        try:
            target = [float(row[c]) for c in profile.target_columns]
            if not np.all(np.isfinite(target)):
                continue
        except (KeyError, TypeError, ValueError):
            continue
        target_rows.append(target)
        kept_indices.append(i)
    kept = set(kept_indices)
    train_idx = np.asarray([i for i in train_idx if i in kept], dtype=int)
    val_idx = np.asarray([i for i in val_idx if i in kept], dtype=int)
    test_idx = np.asarray([i for i in test_idx if i in kept], dtype=int)
    if min(len(train_idx), len(val_idx), len(test_idx)) == 0:
        raise ValueError("Complete targets leave an empty split; review grouping/target coverage")
    target_map = {i: target_rows[j] for j, i in enumerate(kept_indices)}

    feature_names, feature_meta = [], {}
    raw_matrix = []
    for field in retained:
        vals = raw_by_field[field.name]
        observed_train = [vals[i] for i in train_idx if vals[i] is not None]
        median = float(np.median(observed_train))
        imputed = np.asarray([median if v is None else v for v in vals], dtype=np.float64)
        mean = float(imputed[train_idx].mean())
        scale = float(imputed[train_idx].std()) or 1.0
        raw_matrix.append((imputed - mean) / scale)
        feature_names.append(field.name)
        feature_meta[field.name] = {
            "unit": field.unit, "transform": field.transform,
            "median_imputation_value_transformed": median,
            "mean_train": mean, "scale_train": scale,
            "required": field.required,
        }
        if field.include_missing_flag:
            raw_matrix.append(np.asarray([1.0 if vals[i] is not None else 0.0 for i in range(len(records))]))
            feature_names.append(f"{field.name}__provided")
    x = np.column_stack(raw_matrix).astype(np.float32)
    y_all = np.asarray([target_map.get(i, [np.nan] * len(profile.target_columns))
                        for i in range(len(records))], dtype=np.float64)
    y_train_raw = y_all[train_idx]
    y_mean = y_train_raw.mean(axis=0)
    y_scale = y_train_raw.std(axis=0)
    y_scale[y_scale == 0] = 1.0
    y_scaled = ((y_all - y_mean) / y_scale).astype(np.float32)
    manifest = {
        "profile_name": profile.name,
        "selected_inputs": [asdict(f) for f in retained],
        "dropped_inputs": dropped,
        "feature_names": feature_names,
        "target_columns": list(profile.target_columns),
        "group_column": profile.group_column,
        "rows_by_partition": {"train": len(train_idx), "validation": len(val_idx), "test": len(test_idx)},
        "groups_by_partition": {
            part: sorted({str(records[i][profile.group_column]) for i in idx})
            for part, idx in (("train", train_idx), ("validation", val_idx), ("test", test_idx))
        },
        "input_preprocessing": feature_meta,
        "target_preprocessing": {"mean_train": y_mean.tolist(), "scale_train": y_scale.tolist()},
        "missing_input_policy": "training-median imputation plus explicit provided/missing indicator",
        "target_policy": "rows with missing/non-finite targets are excluded; targets are never imputed",
        "split_method": "grouped; split before fitting imputers and scalers",
        "seed": seed,
    }
    return ConfigurableBundle(
        x[train_idx], y_scaled[train_idx], x[val_idx], y_scaled[val_idx],
        x[test_idx], y_scaled[test_idx], manifest,
    )


def encode_partial_inputs(values: Mapping[str, Any], manifest: Mapping[str, Any]) -> np.ndarray:
    """Encode a prediction request with any subset of the trained input schema."""
    columns = []
    for field in manifest["selected_inputs"]:
        name = field["name"]
        raw = values.get(name)
        if raw is None and field.get("required", False):
            raise ValueError(f"Required prediction input {name!r} was not supplied")
        if raw is None:
            transformed = None
        else:
            transformed = float(raw)
            if not np.isfinite(transformed):
                transformed = None
            elif field.get("transform") == "log10":
                if transformed <= 0:
                    raise ValueError(f"Input {name!r} must be positive for log10 transform")
                transformed = float(np.log10(transformed))
        params = manifest["input_preprocessing"][name]
        missing = transformed is None
        x = params["median_imputation_value_transformed"] if missing else transformed
        columns.append((x - params["mean_train"]) / params["scale_train"])
        if field.get("include_missing_flag", True):
            columns.append(0.0 if missing else 1.0)
    return np.asarray(columns, dtype=np.float32).reshape(1, -1)


def profile_from_dataset(dataset, *, target_columns: Sequence[str], group_column: str,
                         selected_input_columns: Sequence[str] | None = None,
                         required_inputs: Sequence[str] = (),
                         log10_inputs: Sequence[str] = (),
                         name: str | None = None) -> InputProfile:
    """Create a user-editable profile from Dataset variable roles and units.

    If selected_input_columns is omitted, numeric input/condition variables are
    offered as candidates; metadata and targets are never auto-selected.
    """
    from .dataset import Dataset
    if not isinstance(dataset, Dataset):
        raise TypeError("dataset must be a data_tools.dataset.Dataset")
    if selected_input_columns is None:
        selected = [key for key, variable in dataset.variables.items()
                    if variable.role in {"input", "condition", "coordinate"}
                    and key not in target_columns and key != group_column]
    else:
        selected = list(selected_input_columns)
    unknown = set(selected) - set(dataset.variables)
    if unknown:
        raise KeyError(f"Unknown selected inputs: {sorted(unknown)}")
    fields = []
    for key in selected:
        variable = dataset.variables[key]
        fields.append(InputField(
            name=key, unit=variable.unit, required=key in required_inputs,
            transform="log10" if key in log10_inputs else "identity",
            description=variable.description or "",
        ))
    return InputProfile(
        name=name or dataset.name, fields=tuple(fields),
        target_columns=tuple(target_columns), group_column=group_column,
    )
