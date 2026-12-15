# Phase 1 — Part 3: Training integration

This part connects the Phase 1 `ExperimentConfig` contract to the existing
configurable preprocessing pipeline.

## Files

- `data_tools/experiment_runner.py`: preflight validation, construction of a
  unit-aware input profile, and creation of grouped train/validation/test arrays.
- `tests/test_experiment_runner.py`: integration tests using a small synthetic
  dataset. These tests do not claim validation on the Haase or COMSOL datasets.

## Usage

```python
from data_tools.dataset import Dataset, Variable
from data_tools.experiment_config import ExperimentConfig, InputSelection
from data_tools.experiment_runner import prepare_experiment_bundle

# Build/load a Dataset with declared Variable metadata first.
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

Run tests from the package directory:

```bash
python -m pytest tests/test_experiment_runner.py
```

The runner validates the configuration before preprocessing. It preserves units,
variable descriptions, dataset metadata/history, and the serialized experiment
configuration in the manifest. The existing preprocessing function performs
group splitting before fitting imputation and scaling statistics.

This is a data-to-training-array bridge. It does not build a neural network;
that belongs to Phase 2. The included tests use synthetic data only.
