# Phase 1 — Training integration

This connects `ExperimentConfig` to the configurable preprocessing pipeline.

## Files

- `data_tools/experiment_runner.py`: preflight validation, construction of a
  unit-aware input profile, and creation of grouped train/validation/test arrays.
- `tests/test_experiment_runner.py`: integration tests using a small synthetic
  dataset. These tests do not claim validation on Haase or COMSOL data.

## Usage

```python
from data_tools.experiment_config import ExperimentConfig, InputSelection
from data_tools.experiment_runner import prepare_experiment_bundle

config = ExperimentConfig(
    name="channel experiment",
    inputs=(
        InputSelection("height", required=True),
        InputSelection("temperature", required=False),
    ),
    targets=("velocity",),
    group_column="case_id",
)
bundle = prepare_experiment_bundle(dataset, config, seed=17)
print(bundle.x_train.shape, bundle.y_train.shape)
print(bundle.manifest["feature_names"])
```

The runner validates the experiment before preprocessing and preserves units,
variable descriptions, dataset metadata/history, and the serialized experiment
configuration in the manifest. Group splitting happens before preprocessing
statistics are fitted.

This is a data-to-training-array bridge. It does not build a neural network;
that belongs to Phase 2.
