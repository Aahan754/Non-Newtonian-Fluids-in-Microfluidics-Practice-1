# Configurable scientific inputs

The input profile defines the feature contract for one experiment. It can select
a subset of numeric inputs, retain units and descriptions, and prepare data with
grouped train/validation/test splits.

## Missing inputs

Optional missing values are imputed using medians fitted on training rows only
and receive an explicit availability flag. Required fields fail when missing.
Targets are never imputed; rows without complete finite target values are
excluded from supervised training.

A trained model has a fixed input width and feature order. Changing the selected
inputs requires a matching model configuration and retraining unless a future
variable-set architecture is explicitly implemented.

## Usage

```python
from data_tools.configurable_inputs import (
    profile_from_dataset, prepare_configurable_bundle, encode_partial_inputs
)

profile = profile_from_dataset(
    dataset,
    target_columns=["velocity"],
    group_column="case_id",
    selected_input_columns=["channel_height", "pressure_gradient"],
    required_inputs=["channel_height"],
)
bundle = prepare_configurable_bundle(dataset.records, profile)
encoded = encode_partial_inputs(
    {"channel_height": 1.0}, bundle.manifest
)
```

The generic preprocessor does not infer missing physical values or validate
whether a selected input is sufficient for a particular governing equation.
That belongs to the physics compatibility layer in a later phase.
