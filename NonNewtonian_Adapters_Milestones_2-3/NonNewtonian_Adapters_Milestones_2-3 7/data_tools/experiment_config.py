"""Phase 1: reusable, validated experiment and variable configuration.

This module describes *what a researcher intends to use*. It deliberately does
not build or train a neural network; model construction belongs to Phase 2.
Unknown variables can be registered with explicit metadata, but registration
never implies that a physics model understands their meaning.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Mapping, Sequence

from .dataset import Dataset

VALID_ROLES = {"input", "condition", "coordinate", "target", "group", "metadata"}
VALID_MISSING_POLICIES = {"error", "training_median", "drop_rows"}


@dataclass(frozen=True)
class VariableSpec:
    name: str
    unit: str | None = None
    role: str = "input"
    description: str = ""
    physical_quantity: str | None = None
    numeric: bool = True
    nullable: bool = True
    source: str = "user"

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("Variable name cannot be empty")
        if self.role not in VALID_ROLES:
            raise ValueError(f"Unsupported variable role {self.role!r}")


class VariableRegistry:
    """Expandable variable catalogue; names are unique and definitions explicit."""
    def __init__(self, variables: Sequence[VariableSpec] = ()) -> None:
        self._variables: dict[str, VariableSpec] = {}
        for variable in variables:
            self.register(variable)

    def register(self, variable: VariableSpec, *, replace: bool = False) -> None:
        if variable.name in self._variables and not replace:
            raise ValueError(f"Variable {variable.name!r} is already registered")
        self._variables[variable.name] = variable

    def get(self, name: str) -> VariableSpec:
        try:
            return self._variables[name]
        except KeyError as exc:
            raise KeyError(f"Variable {name!r} is not registered") from exc

    def list(self, *, role: str | None = None) -> list[VariableSpec]:
        if role is not None and role not in VALID_ROLES:
            raise ValueError(f"Unsupported role {role!r}")
        return [v for v in self._variables.values() if role is None or v.role == role]

    def to_dict(self) -> dict[str, dict[str, Any]]:
        return {name: asdict(spec) for name, spec in self._variables.items()}


@dataclass(frozen=True)
class InputSelection:
    name: str
    enabled: bool = True
    required: bool = False
    missing_policy: str = "training_median"
    transform: str = "identity"
    include_missing_flag: bool = True

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Input selection name cannot be empty")
        if self.missing_policy not in VALID_MISSING_POLICIES:
            raise ValueError(f"missing_policy must be one of {sorted(VALID_MISSING_POLICIES)}")
        if self.transform not in {"identity", "log10"}:
            raise ValueError("transform must be 'identity' or 'log10'")
        if self.required and self.missing_policy != "error":
            object.__setattr__(self, "missing_policy", "error")


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    inputs: tuple[InputSelection, ...]
    targets: tuple[str, ...]
    group_column: str
    description: str = ""
    metadata_columns: tuple[str, ...] = ()
    version: int = 1

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Experiment name cannot be empty")
        active = [f.name for f in self.inputs if f.enabled]
        if len(active) != len(set(active)):
            raise ValueError("Enabled input names must be unique")
        if not active:
            raise ValueError("At least one input must be enabled")
        if not self.targets or len(set(self.targets)) != len(self.targets):
            raise ValueError("At least one unique target is required")
        if self.group_column in active or self.group_column in self.targets:
            raise ValueError("Group column cannot also be an input or target")
        if set(active) & set(self.targets):
            raise ValueError("A variable cannot be both an input and a target")

    @property
    def enabled_inputs(self) -> tuple[InputSelection, ...]:
        return tuple(f for f in self.inputs if f.enabled)

    def to_input_profile(self):
        """Bridge this Phase 1 contract into the existing training-preparation API."""
        from .configurable_inputs import InputField, InputProfile
        return InputProfile(
            name=self.name,
            fields=tuple(InputField(
                name=item.name, unit=None, required=item.required,
                transform=item.transform,
                include_missing_flag=item.include_missing_flag,
            ) for item in self.enabled_inputs),
            target_columns=self.targets,
            group_column=self.group_column,
            allow_partial_inputs=True,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "microfluidics.experiment.v1", "version": self.version,
            "name": self.name, "description": self.description,
            "inputs": [asdict(x) for x in self.inputs],
            "targets": list(self.targets), "group_column": self.group_column,
            "metadata_columns": list(self.metadata_columns),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ExperimentConfig":
        schema = payload.get("schema")
        if schema not in (None, "microfluidics.experiment.v1"):
            raise ValueError(f"Unsupported experiment schema {schema!r}")
        return cls(
            name=str(payload["name"]),
            inputs=tuple(InputSelection(**x) for x in payload["inputs"]),
            targets=tuple(payload["targets"]), group_column=str(payload["group_column"]),
            description=str(payload.get("description", "")),
            metadata_columns=tuple(payload.get("metadata_columns", ())),
            version=int(payload.get("version", 1)),
        )


def registry_from_dataset(dataset: Dataset) -> VariableRegistry:
    """Build candidate registry entries from dataset declarations and observed values."""
    specs = []
    for name, variable in dataset.variables.items():
        values = [row.get(name) for row in dataset.records if row.get(name) is not None]
        numeric = bool(values)
        if numeric:
            for value in values:
                try:
                    float(value)
                except (TypeError, ValueError):
                    numeric = False
                    break
        role = variable.role if variable.role in VALID_ROLES else "metadata"
        specs.append(VariableSpec(
            name=name, unit=variable.unit, role=role,
            description=variable.description or "", numeric=numeric,
            nullable=any(row.get(name) is None for row in dataset.records),
            source="dataset",
        ))
    return VariableRegistry(specs)


def inspect_experiment(dataset: Dataset, config: ExperimentConfig) -> dict[str, Any]:
    """Validate a configuration against a dataset and report coverage before training."""
    registry = registry_from_dataset(dataset)
    errors: list[str] = []
    warnings: list[str] = []
    columns = set(dataset.variables)
    active = config.enabled_inputs

    for item in active:
        if item.name not in columns:
            errors.append(f"Input {item.name!r} is not present in the dataset")
            continue
        spec = registry.get(item.name)
        if not spec.numeric:
            errors.append(f"Input {item.name!r} is not numeric")
        observed = [row.get(item.name) for row in dataset.records]
        coverage = sum(v is not None for v in observed) / len(observed)
        if coverage == 0:
            errors.append(f"Input {item.name!r} has no observed values")
        elif coverage < 1:
            message = f"Input {item.name!r} has {coverage:.1%} coverage"
            if item.missing_policy == "error":
                errors.append(message + " but its missing policy is 'error'")
            else:
                warnings.append(message)
        if item.transform == "log10":
            for row_index, value in enumerate(observed):
                if value is not None:
                    try:
                        if float(value) <= 0:
                            errors.append(f"Input {item.name!r} has a non-positive value at row {row_index}; log10 is invalid")
                            break
                    except (TypeError, ValueError):
                        errors.append(f"Input {item.name!r} is non-numeric at row {row_index}")
                        break

    for target in config.targets:
        if target not in columns:
            errors.append(f"Target {target!r} is not present in the dataset")
            continue
        spec = registry.get(target)
        if not spec.numeric:
            errors.append(f"Target {target!r} is not numeric")
        missing_count = sum(row.get(target) is None for row in dataset.records)
        if missing_count:
            warnings.append(f"Target {target!r} has {missing_count} missing rows; those rows cannot provide supervised labels")

    if config.group_column not in columns:
        errors.append(f"Group column {config.group_column!r} is not present in the dataset")
    else:
        missing_groups = sum(row.get(config.group_column) is None for row in dataset.records)
        if missing_groups:
            errors.append(f"Group column {config.group_column!r} has {missing_groups} missing values")

    for name in config.metadata_columns:
        if name not in columns:
            warnings.append(f"Metadata column {name!r} is not present and will be ignored")
        elif name in {x.name for x in active} or name in config.targets:
            errors.append(f"Metadata column {name!r} is also selected as an input or target")

    return {
        "valid": not errors, "errors": errors, "warnings": warnings,
        "dataset": dataset.name, "rows": len(dataset.records),
        "enabled_inputs": [x.name for x in active],
        "disabled_inputs": [x.name for x in config.inputs if not x.enabled],
        "targets": list(config.targets), "group_column": config.group_column,
        "input_coverage": {
            x.name: sum(row.get(x.name) is not None for row in dataset.records) / len(dataset.records)
            if x.name in columns else 0.0 for x in active
        },
        "registry": registry.to_dict(),
    }
