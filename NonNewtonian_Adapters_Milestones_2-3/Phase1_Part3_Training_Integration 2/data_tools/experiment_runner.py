"""Bridge validated Phase 1 experiment configurations into training bundles.

This module deliberately does not construct a neural network. It validates the
user's experiment contract, preserves dataset units in the input profile, and
hands records to the leakage-safe configurable preprocessing pipeline.
"""
from __future__ import annotations

from typing import Any

from .configurable_inputs import InputField, InputProfile, prepare_configurable_bundle
from .dataset import Dataset
from .experiment_config import ExperimentConfig, inspect_experiment


def prepare_experiment_bundle(
    dataset: Dataset,
    config: ExperimentConfig,
    *,
    seed: int = 17,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
):
    """Validate and prepare train/validation/test arrays from an experiment.

    The dataset is not modified. Input medians/scalers are fitted only after
    group splitting, by ``prepare_configurable_bundle``. Units and variable
    descriptions are copied from the dataset's variable declarations.
    """
    report = inspect_experiment(dataset, config)
    if not report["valid"]:
        details = "; ".join(report["errors"])
        raise ValueError(f"Experiment configuration is invalid: {details}")

    fields = []
    for selection in config.enabled_inputs:
        variable = dataset.variables[selection.name]
        fields.append(InputField(
            name=selection.name,
            unit=variable.unit,
            required=selection.required,
            transform=selection.transform,
            include_missing_flag=selection.include_missing_flag,
            description=variable.description or "",
        ))

    profile = InputProfile(
        name=config.name,
        fields=tuple(fields),
        target_columns=config.targets,
        group_column=config.group_column,
        allow_partial_inputs=True,
    )
    bundle = prepare_configurable_bundle(
        dataset.records,
        profile,
        seed=seed,
        train_fraction=train_fraction,
        validation_fraction=validation_fraction,
    )
    bundle.manifest.update({
        "experiment_schema": "microfluidics.experiment.v1",
        "experiment_config": config.to_dict(),
        "dataset_name": dataset.name,
        "dataset_metadata": dataset.metadata,
        "dataset_history": dataset.history,
        "preflight_report": report,
        "input_units": {field.name: field.unit for field in fields},
        "input_descriptions": {field.name: field.description for field in fields},
    })
    return bundle


def summarize_experiment(dataset: Dataset, config: ExperimentConfig) -> dict[str, Any]:
    """Return a concise pre-training report without preparing arrays."""
    report = inspect_experiment(dataset, config)
    return {
        "valid": report["valid"],
        "errors": report["errors"],
        "warnings": report["warnings"],
        "dataset": report["dataset"],
        "rows": report["rows"],
        "enabled_inputs": report["enabled_inputs"],
        "disabled_inputs": report["disabled_inputs"],
        "targets": report["targets"],
        "input_coverage": report["input_coverage"],
    }
