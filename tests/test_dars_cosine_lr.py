import pytest

from experiment import list_assignments
from src.dars.configuration import resolve_experiment


def test_constant_learning_rate_is_the_default_and_flag_accepts_boolean_override():
    assert resolve_experiment({})['runs'][0]['parameters']['DARS_COSINE_LR'] is False
    overrides = list_assignments(['DARS_COSINE_LR=false'])
    plan = resolve_experiment({'training': overrides})
    assert plan['runs'][0]['parameters']['DARS_COSINE_LR'] is False
    enabled = resolve_experiment({'training': list_assignments(['DARS_COSINE_LR=true'])})
    assert enabled['runs'][0]['parameters']['DARS_COSINE_LR'] is True
    for value in ['0', '"false"']:
        invalid = list_assignments([f'DARS_COSINE_LR={value}'])
        with pytest.raises(ValueError, match='DARS_COSINE_LR: expected true or false'):
            resolve_experiment({'training': invalid})
