# Phase 1 — Universal configurable experiment system

## Purpose

Phase 1 defines a reusable experiment contract before model construction. A
researcher can inspect a dataset, register additional variable definitions,
choose a valid subset of inputs, mark inputs required or optional, choose
targets, and save/reload the configuration. Model construction belongs to
Phase 2.

## New module

`data_tools/experiment_config.py`

- `VariableSpec`: name, unit, role, description, physical quantity, numeric and
  nullability flags, and source.
- `VariableRegistry`: expandable catalogue with duplicate protection.
- `InputSelection`: enabled/disabled state, required status, missing policy,
  transform, and missingness-indicator preference.
- `ExperimentConfig`: inputs, targets, group column, metadata columns, version.
- `registry_from_dataset(dataset)`: creates candidate definitions.
- `inspect_experiment(dataset, config)`: checks columns, numeric suitability,
  coverage, requiredness, log-transform validity, targets, groups, and metadata.

## Missing-input semantics

- **Not supplied:** a row has no value; the selected missing policy applies.
- **Not selected:** the variable is disabled and excluded from the feature contract.
- **Not applicable:** do not select it for that experiment; do not impute it.
- Required inputs force the `error` policy.
- Optional inputs may use training-only median imputation or row dropping.
- Targets are separate from inputs and are never imputed.

## Scope and limitations

The registry records a user's definition of a new variable; it does not
automatically teach a model its physical meaning. Phase 2 uses the validated
schema to construct model inputs. Physics compatibility is handled separately.

## Tests

Run from the package directory:

```bash
python -m pytest tests/test_experiment_config.py tests/test_configurable_inputs.py tests/test_experiment_runner.py
```

The tests include synthetic fixtures. They do not establish model accuracy on
unseen geometries or physical validity on every source dataset.

## Next phase

Phase 2: construct models from enabled input and target schemas, with stable
feature ordering and checkpoint metadata. Existing baselines remain unchanged.
