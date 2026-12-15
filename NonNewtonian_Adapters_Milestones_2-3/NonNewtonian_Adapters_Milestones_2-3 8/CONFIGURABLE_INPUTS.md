# Configurable inputs milestone

## Design goal

A user should be able to select a useful subset of the physical inputs available
for a dataset, rather than being forced to supply every possible parameter.
The input contract is explicit, inspectable, unit-aware, and saved with the
trained model.

This milestone adds `data_tools/configurable_inputs.py`. It is a preprocessing
and model-input contract layer; it does not yet provide a graphical frontend or
make a trained model's neural-network layer dimensions change automatically.

## What users can customize

- Select any subset of numeric input, condition, or coordinate variables.
- Mark selected fields as required or optional at prediction time.
- Apply identity or `log10` transforms.
- Preserve units and variable descriptions in the profile.
- Inspect column coverage before training.
- Use incomplete rows for optional inputs without pretending that missing data
  are measured zeroes.

`profile_from_dataset(...)` can build a starter profile from the variable roles
and units already defined by a `Dataset`. Pass `selected_input_columns` to
choose only the fields needed for a particular experiment. Metadata fields are
not automatically treated as physical inputs.

## Missing-input behavior

For an optional field selected in a profile:

1. If a row contains a valid value, use it.
2. If a row omits it, impute the median computed from the training partition only.
3. Add a `<field>__provided` feature: `1` means supplied, `0` means imputed.
4. Save the imputation and scaling values in the bundle manifest.

If a selected field is absent from every row, it is dropped and recorded in
`manifest["dropped_inputs"]`. A field with no observed training values is also
dropped to avoid fitting preprocessing from validation/test information.

Targets are different: missing target values are never imputed. Rows without
complete finite target values are excluded from supervised training.

A required field must be supplied when encoding a prediction request. Optional
fields may be omitted. No physical value (such as density, viscosity, or a
boundary condition) is silently replaced by a guessed default.

## Example

```python
from data_tools.haase_adapters import load_haase_tube_dataset
from data_tools.configurable_inputs import (
    profile_from_dataset, prepare_configurable_bundle, encode_partial_inputs
)

dataset = load_haase_tube_dataset("data/external/haase_2017/MaximumSlipTubeFlow/"
                                  "b_L001to1000_e050_nn100.csv")

# Select only the inputs needed for this experiment.
profile = profile_from_dataset(
    dataset,
    target_columns=["slip_length_over_radius"],
    group_column="power_law_index_n",
    selected_input_columns=["length_over_radius", "power_law_index_n"],
    log10_inputs=["length_over_radius"],
)

bundle = prepare_configurable_bundle(dataset.records, profile)
# Save bundle.manifest beside the model checkpoint.

# Later, an optional field may be omitted from a prediction request.
x_one_case = encode_partial_inputs(
    {"length_over_radius": 12.0, "power_law_index_n": 0.8},
    bundle.manifest,
)
```

## Important model lifecycle rule

A trained model has a fixed input width. Changing the selected input set changes
the feature schema and therefore requires a new model instance and retraining
(or a specifically designed variable-set architecture in a later milestone).
For the current MLP/PINN, the manifest is the source of truth for feature order.
Never pass a differently ordered feature vector into existing weights.

The missingness flags let a model learn whether a value was unavailable. They do
not guarantee accurate predictions when important physics inputs are absent.
Prediction confidence and out-of-distribution checks are future requirements.

## Current boundaries

- Numeric inputs only in this milestone.
- Unit conversion must be performed explicitly before profile preparation.
- Categorical geometry labels need a controlled encoding strategy in a later
  milestone; they must not be converted to arbitrary integer magnitudes.
- Different physical problem families (for example, power-law tube slip and
  Carreau bubble-mattress flow) remain separate datasets and separate target
  definitions.
- PINN boundary conditions and constitutive parameters must be physically
  specified. Missing PDE parameters cannot safely be inferred by the generic
  tabular imputer.
