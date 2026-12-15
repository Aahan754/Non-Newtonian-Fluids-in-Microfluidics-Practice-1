import numpy as np
import pytest

from data_tools.configurable_inputs import (
    InputField, InputProfile, prepare_configurable_bundle,
    encode_partial_inputs, inspect_records,
)


def sample_records():
    rows = []
    for group, n in enumerate([0.5, 0.7, 0.9, 1.1, 1.3, 1.5]):
        for j in range(8):
            rows.append({
                "n": n,
                "length": 10.0 + j,
                "optional_porosity": None if j % 3 == 0 else 0.5 + group * 0.01,
                "target": n * 0.2 + j * 0.01,
                "group": str(group),
            })
    return rows


def test_partial_optional_inputs_are_imputed_and_flagged():
    profile = InputProfile(
        "partial", (
            InputField("n", required=True),
            InputField("length", transform="log10"),
            InputField("optional_porosity", include_missing_flag=True),
            InputField("not_in_data", include_missing_flag=True),
        ), ("target",), "group"
    )
    bundle = prepare_configurable_bundle(sample_records(), profile)
    assert "not_in_data" in bundle.manifest["dropped_inputs"]
    assert "optional_porosity__provided" in bundle.manifest["feature_names"]
    assert bundle.x_train.shape[1] == len(bundle.manifest["feature_names"])
    assert np.isfinite(bundle.x_train).all()
    encoded = encode_partial_inputs({"n": 0.8, "length": 20.0}, bundle.manifest)
    assert encoded.shape == (1, bundle.x_train.shape[1])
    assert np.isfinite(encoded).all()


def test_missing_required_prediction_input_fails():
    profile = InputProfile(
        "required", (InputField("n", required=True), InputField("length")),
        ("target",), "group"
    )
    bundle = prepare_configurable_bundle(sample_records(), profile)
    with pytest.raises(ValueError, match="Required prediction input"):
        encode_partial_inputs({"length": 10}, bundle.manifest)


def test_log10_rejects_nonpositive_values():
    records = sample_records()
    records[0]["length"] = 0
    profile = InputProfile("bad", (InputField("length", transform="log10"),),
                           ("target",), "group")
    with pytest.raises(ValueError, match="must be positive"):
        prepare_configurable_bundle(records, profile)


def test_inspection_reports_missingness_and_numeric_type():
    result = inspect_records([{"a": 1, "b": None}, {"a": 2, "b": 3}])
    assert result["columns"]["b"]["missing"] == 1
    assert result["columns"]["a"]["numeric"] is True


def test_targets_are_not_imputed():
    records = sample_records()
    records = [dict(r, target=None) if r["group"] == "0" else r for r in records]
    profile = InputProfile("target", (InputField("n"),), ("target",), "group")
    bundle = prepare_configurable_bundle(records, profile)
    assert bundle.manifest["rows_by_partition"]["train"] > 0
    assert np.isfinite(bundle.y_train).all()
