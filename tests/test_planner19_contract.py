"""Contract checks only. No product evaluation or model invocation."""
import pytest
from claimlayer.v4.contracts import ContractError
from claimlayer.v4.obligations import normalize_gap, review_findings, check_condition
from claimlayer.v4.plan_synthesis import build_derivation_plan_schema


@pytest.mark.parametrize('item', ['age', {'predicate':'age'}, {'field':'age'}, {'description':' age '}])
def test_gap(item):
    assert normalize_gap(item, 'missing')['description']=='age'


@pytest.mark.parametrize('item', [{}, ' ', {'role':'formal_obligation','description':'internal'}])
def test_bad_gap(item):
    with pytest.raises(ContractError):
        normalize_gap(item, 'missing')


@pytest.mark.parametrize('item', [None, {}, {'issues':[{'field':'x'}]}])
def test_bad_review(item):
    with pytest.raises(ValueError):
        review_findings(item)


def test_review_and_guard_schema():
    assert review_findings({'issues':[]})==[]
    schema=build_derivation_plan_schema(document_ids=[], units=[])
    step=schema['properties']['plans']['items']['properties']['steps']['items']
    assert 'applicability' in step['required']


def test_guard_types():
    records={'x':dict(kind='literal',polarity=1,scope={},conditions=[],revision_mode='source',
                      unit='m',value=5,grade='A')}
    condition=dict(fact_id='x',operator='gt',value=5,unit='m')
    assert not check_condition(condition,records)['passed']
    assert check_condition(dict(condition,operator='ge'),records)['passed']
    for changes in (dict(value=True),dict(unit='s'),dict(fact_id='y')):
        with pytest.raises(ValueError):
            check_condition(dict(condition,**changes),records)
