# Phase 1 — Universal configurable experiment system

## Purpose

Phase 1 defines a reusable experiment contract before model construction. A researcher can inspect a dataset, register additional variable definitions, choose any valid subset of inputs, mark inputs required or optional, choose targets, and save/reload the configuration. This phase does not yet create a neural-network architecture; that is Phase 2.

## New module

`data_tools/experiment_config.py`

- `VariableSpec`: name, unit, role, description, physical quantity, numeric/nullability flags and source.
- `VariableRegistry`: expandable catalogue with duplicate protection and explicit replacement.
- `InputSelection`: enabled/disabled state, required status, missing-value policy, transform and missingness indicator preference.
- `ExperimentConfig`: input selections, target columns, group column, metadata columns and schema version.
- `registry_from_dataset(dataset)`: creates candidate variable definitions from declared dataset variables and observed values.
- `inspect_experiment(dataset, config)`: checks columns, numeric suitability, coverage, requiredness, log-transform validity, targets, grouping and metadata conflicts before training.

## Missing-input semantics

- **Not supplied / null:** the row has no value. The selected field's missing policy governs what happens.
- **Not selected:** the variable is disabled and excluded from the experiment's input contract.
- **Not applicable:** represented by not selecting the variable for that experiment; it is not imputed as if it were an observed physical value.
- Required inputs force the `error` policy.
- Optional inputs may use training-only median imputation or row dropping in the downstream preparation pipeline. No physical defaults are invented.
- Targets are separate from inputs. Missing target labels cannot be imputed as ground truth.

## Scope and limitations

The registry records a user's definition of a new variable; it does not automatically teach a model its physical meaning. Phase 2 will use the validated input schema to size and construct model inputs. Phase 4 will determine whether a variable is compatible with a selected constitutive model and governing equations.

## Acceptance tests

The Phase 1 tests cover dataset discovery, custom variable registration, configuration round trips, partial optional coverage, required-field errors, unknown columns, log-domain validation and duplicate/empty configurations.

Run from the package directory:

```bash
python -m pytest tests/test_experiment_config.py tests/test_configurable_inputs.py
```

## Next phase

Phase 2: build a model factory from the enabled input and target schema, with deterministic feature ordering and checkpoint metadata. Existing baseline scripts remain unchanged.
