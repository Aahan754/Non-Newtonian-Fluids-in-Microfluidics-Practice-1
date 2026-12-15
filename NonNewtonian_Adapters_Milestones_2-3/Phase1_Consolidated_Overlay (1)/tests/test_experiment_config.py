import pytest
from data_tools.dataset import Dataset, Variable
from data_tools.experiment_config import (
    ExperimentConfig, InputSelection, VariableSpec, VariableRegistry,
    registry_from_dataset, inspect_experiment,
)


def make_dataset():
    return Dataset(
        name='channel',
        records=[
            {'height': 1.0, 'gradient': 2.0, 'velocity': 3.0, 'case': 'a', 'temperature': None},
            {'height': 2.0, 'gradient': 4.0, 'velocity': 5.0, 'case': 'b', 'temperature': 300.0},
            {'height': 3.0, 'gradient': 6.0, 'velocity': 7.0, 'case': 'c', 'temperature': 310.0},
        ],
        variables={
            'height': Variable('height', 'm', 'input'),
            'gradient': Variable('gradient', 'Pa/m', 'condition'),
            'velocity': Variable('velocity', 'm/s', 'target'),
            'case': Variable('case', None, 'metadata'),
            'temperature': Variable('temperature', 'K', 'condition'),
        },
    )


def test_registry_discovers_dataset_variables_and_coverage():
    registry = registry_from_dataset(make_dataset())
    assert registry.get('height').unit == 'm'
    assert registry.get('case').numeric is False
    assert registry.get('temperature').nullable is True


def test_custom_variable_can_be_registered():
    registry = VariableRegistry([VariableSpec('height', 'm', 'input')])
    registry.register(VariableSpec('carreau_lambda', 's', 'condition', physical_quantity='time_constant'))
    assert registry.get('carreau_lambda').physical_quantity == 'time_constant'
    with pytest.raises(ValueError, match='already registered'):
        registry.register(VariableSpec('height', 'cm', 'input'))


def test_experiment_config_round_trip():
    config = ExperimentConfig(
        'custom channel',
        (InputSelection('height', required=True), InputSelection('gradient'),
         InputSelection('temperature', enabled=False)),
        ('velocity',), 'case',
    )
    restored = ExperimentConfig.from_dict(config.to_dict())
    assert restored == config
    assert [x.name for x in restored.enabled_inputs] == ['height', 'gradient']


def test_inspection_accepts_valid_optional_missing_input():
    config = ExperimentConfig(
        'partial inputs',
        (InputSelection('height', required=True), InputSelection('temperature', missing_policy='training_median')),
        ('velocity',), 'case',
    )
    report = inspect_experiment(make_dataset(), config)
    assert report['valid'] is True
    assert report['input_coverage']['temperature'] == pytest.approx(2 / 3)
    assert any('coverage' in warning for warning in report['warnings'])


def test_inspection_rejects_missing_required_input():
    config = ExperimentConfig(
        'bad required', (InputSelection('temperature', required=True),),
        ('velocity',), 'case',
    )
    report = inspect_experiment(make_dataset(), config)
    assert report['valid'] is False
    assert any("policy is 'error'" in error for error in report['errors'])


def test_inspection_rejects_unknown_inputs_and_targets():
    config = ExperimentConfig('unknown', (InputSelection('pressure'),), ('stress',), 'case')
    report = inspect_experiment(make_dataset(), config)
    assert not report['valid']
    assert any('pressure' in error for error in report['errors'])
    assert any('stress' in error for error in report['errors'])


def test_log_transform_checks_positive_values():
    config = ExperimentConfig('log', (InputSelection('height', transform='log10'),), ('velocity',), 'case')
    assert inspect_experiment(make_dataset(), config)['valid']
    bad = make_dataset()
    bad.records[0]['height'] = 0
    assert not inspect_experiment(bad, config)['valid']


def test_required_selection_forces_error_missing_policy():
    field = InputSelection('height', required=True, missing_policy='training_median')
    assert field.missing_policy == 'error'


def test_duplicate_or_empty_inputs_rejected():
    with pytest.raises(ValueError, match='unique'):
        ExperimentConfig('duplicate', (InputSelection('height'), InputSelection('height')), ('velocity',), 'case')
    with pytest.raises(ValueError, match='At least one input'):
        ExperimentConfig('empty', (InputSelection('height', enabled=False),), ('velocity',), 'case')


def test_config_converts_to_existing_training_profile():
    config = ExperimentConfig(
        'bridge', (InputSelection('height', required=True), InputSelection('temperature', enabled=False)),
        ('velocity',), 'case',
    )
    profile = config.to_input_profile()
    assert profile.name == 'bridge'
    assert [field.name for field in profile.fields] == ['height']
    assert profile.fields[0].required is True


def test_required_training_input_is_never_silently_imputed():
    from data_tools.configurable_inputs import prepare_configurable_bundle
    records = [
        {'height': 1.0, 'velocity': 2.0, 'case': 'a'},
        {'height': None, 'velocity': 3.0, 'case': 'b'},
        {'height': 3.0, 'velocity': 4.0, 'case': 'c'},
        {'height': 4.0, 'velocity': 5.0, 'case': 'd'},
        {'height': 5.0, 'velocity': 6.0, 'case': 'e'},
        {'height': 6.0, 'velocity': 7.0, 'case': 'f'},
    ]
    profile = ExperimentConfig('required', (InputSelection('height', required=True),), ('velocity',), 'case').to_input_profile()
    with pytest.raises(ValueError, match='Required input'):
        prepare_configurable_bundle(records, profile)
