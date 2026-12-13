"""Wire metadata and syntax only. No product evaluation or proof execution."""
from copy import deepcopy
import pytest
from claimlayer.semantic.models import digest
from claimlayer.v4.contracts import ContractError
from claimlayer.v4.structural import normalize_named


def normalized(data,base=None):
    before=deepcopy(data)
    audit={}
    result=normalize_named(data,base=base,audit=audit)
    assert data==before and audit['before']==digest(data) and audit['after']==digest(result)
    second={}
    assert normalize_named(result,base=base,audit=second)==result
    assert not second['changes']
    return result


@pytest.mark.parametrize('names',[None,[]])
def test_full_submission_has_no_implicit_reuse(names):
    raw=dict(patch=True,reuse_facts=names,facts=[],goals=[{}])
    assert normalized(raw)==dict(facts=[],goals=[{}])


@pytest.mark.parametrize('bad',[dict(patch=True),dict(patch='true'),dict(patch=True,goals=[{}]),
    dict(reuse_facts=['x']),dict(patch=True,reuse_facts=['unknown']),
    dict(patch=True,reuse_facts=['x'],facts=[dict(name='x',value=2)]),
    dict(facts=[dict(name='a',value=True),dict(name='a',value=1)]),
    dict(facts=[dict(name='f',quote='a',verbatim_quote='b')]),
    dict(goals=[dict(subject='x',entity='y')]),dict(facts=[dict(value='unnamed')])])
def test_conflicts_and_missing_keys_fail_closed(bad):
    with pytest.raises(ContractError):
        normalize_named(bad,base=dict(facts=[dict(name='x',value=1)]),audit={})


def test_reuse_is_checked_and_duplicates_are_exact():
    item=dict(name='x',quote='literal')
    base=dict(facts=[item])
    patch=dict(patch=True,reuse_facts=['x','x'],facts=[item,item])
    assert normalized(patch,base)==dict(patch=True,reuse_facts=['x'],facts=[])
    with pytest.raises(ContractError):
        normalize_named(patch,audit={})


def test_aliases_do_not_generate_references():
    row=normalized(dict(facts=[dict(predicate='length',verbatim_quote='original')]))
    assert row['facts']==[dict(name='length',predicate='length',quote='original')]
    assert normalized(dict(facts=[dict(name='x')]))['facts']==[dict(name='x')]


def test_presence_and_unit_roles():
    a,b,c=normalized(dict(goals=[dict(predicate='present:width',concept='present:width',
        requested_unit='m',missing='source missing'),dict(predicate='width',unit='m',requested_unit='m'),
        dict(predicate='width',unit='m',requested_unit='cm')]))['goals']
    assert a['concept']=='width' and a['requested_unit']=='m' and a['missing']==['source missing']
    assert 'requested_unit' not in b and c['requested_unit']=='cm'


def test_argument_syntax_preserves_catalog_order():
    raw=dict(goals=[dict(steps=[dict(name='a',formula='p/q',args=['q','p','q']),
                                 dict(name='b',operation='sub',args=['q','p','q'])])])
    a,b=normalized(raw)['goals'][0]['steps']
    assert a['args']==['p','q'] and b['args']==['q','p','q']


def test_conversion_contract():
    step=dict(operation='unit_conversion',name='converted',args='x',target_unit='m')
    row=normalized(dict(goals=[dict(steps=[step])]))['goals'][0]['steps'][0]
    assert row['args']==['x'] and row['parameters']=={'target_unit':'m'}
    with pytest.raises(ContractError):
        normalize_named(dict(goals=[dict(steps=[dict(step,unit='cm')])]),audit={})


def test_explicit_concept_must_be_unique_and_referenced():
    row=dict(facts=[dict(concept='span')],goals=[dict(witness='span')])
    assert normalized(row)['facts'][0]['name']=='span'
    with pytest.raises(ContractError):
        normalized(dict(row,goals=[]))
    with pytest.raises(ContractError):
        normalized(dict(row,facts=[dict(concept='span'),dict(name='other',concept='span')]))


def test_asserted_day_binding():
    from claimlayer.v4.task_interpretation import validate_asserted_value
    state=dict(response_kind='answer',objective=dict(value_type='date'))
    quote='Filed on 2030-01-05.'
    validate_asserted_value(dict(value='2030-01-05',original_quote=quote),quote,state)
    with pytest.raises(ContractError):
        validate_asserted_value(dict(value='2030-01-06',original_quote=quote),quote,state)


@pytest.mark.parametrize('kind,value',[('date','2030-06-07'),('number',8),('number','9')])
def test_abstention_does_not_assert_an_answer(kind,value):
    from claimlayer.v4.task_interpretation import validate_asserted_value
    state=dict(response_kind='abstention',objective=dict(value_type=kind))
    for allowed in (None,False):
        validate_asserted_value(dict(value=allowed),'',state)
    with pytest.raises(ContractError):
        validate_asserted_value(dict(value=value),'',state)
