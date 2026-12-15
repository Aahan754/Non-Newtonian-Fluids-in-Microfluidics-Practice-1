import pytest

from data_tools.dataset import Dataset, Variable
from data_tools.experiment_config import ExperimentConfig, InputSelection
from data_tools.experiment_runner import prepare_experiment_bundle, summarize_experiment


def make_dataset():
    records = []
    for i in range(20):
        records.append({
            "height": float(i + 1),
            "gradient": float(2 * (i + 1)),
            "temperature": None if i % 4 == 0 else 290.0 + i,
            "velocity": float(3 * (i + 1)),
            "case": f"case-{i}",
        })
    variables = {
        "height": Variable("height", "m", "input", "Channel height"),
        "gradient": Variable("gradient", "Pa/m", "condition", "Pressure gradient"),
        "temperature": Variable("temperature", "K", "condition", "Temperature"),
        "velocity": Variable("velocity", "m/s", "target", "Axial velocity"),
        "case": Variable("case", None, "metadata", "Independent case ID"),
    }
    return Dataset("synthetic-channel-check", records, variables, {"source": "unit test"})


def test_experiment_runner_builds_bundle_and_preserves_schema_metadata():
    dataset = make_dataset()
    config = ExperimentConfig(
        "partial channel inputs",
        (InputSelection("height", required=True),
         InputSelection("gradient"),
         InputSelection("temperature", missing_policy="training_median"),
         InputSelection("case", enabled=False)),
        ("velocity",), "case",
    )
    bundle = prepare_experiment_bundle(dataset, config, seed=3)
    assert bundle.x_train.shape[1] == 6  # 3 values + 3 availability flags
    assert bundle.y_train.shape[1] == 1
    assert bundle.manifest["input_units"] == {
        "height": "m", "gradient": "Pa/m", "temperature": "K"
    }
    assert bundle.manifest["experiment_config"] == config.to_dict()
    assert bundle.manifest["dataset_metadata"]["source"] == "unit test"
    assert bundle.manifest["preflight_report"]["valid"] is True
    assert dataset.records[0]["temperature"] is None  # source remains unchanged


def test_invalid_experiment_fails_before_preprocessing():
    dataset = make_dataset()
    config = ExperimentConfig(
        "bad config", (InputSelection("unknown"),), ("velocity",), "case"
    )
    with pytest.raises(ValueError, match="configuration is invalid"):
        prepare_experiment_bundle(dataset, config)


def test_summary_reports_optional_coverage_without_training():
    dataset = make_dataset()
    config = ExperimentConfig(
        "summary", (InputSelection("height"), InputSelection("temperature")),
        ("velocity",), "case"
    )
    report = summarize_experiment(dataset, config)
    assert report["valid"] is True
    assert report["input_coverage"]["temperature"] == pytest.approx(0.75)
