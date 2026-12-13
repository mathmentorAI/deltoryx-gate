"""Repair metadata and merge contracts only. No proof execution or model calls."""
from copy import deepcopy
import pytest
from claimlayer.v4.contracts import ContractError
from claimlayer.v4.repair import validation_state, restore_validated
from claimlayer.v4.intermediate import merge_named


@pytest.mark.parametrize('code', ['INVALID_GOAL','INVALID_INTERMEDIATE_PROOF','TASK_CHANGED_IN_REPAIR'])
def test_unchecked_fields_cannot_supply_defaults(code):
    state = validation_state(dict(raw_proposal={'kind':'bogus'}, issues=[dict(code=code)]))
    assert state['validated'] is None and state['rejected']==[code]


@pytest.mark.parametrize('status', ['flagged', 'failed'])
def test_semantic_veto(status):
    state = validation_state(dict(raw_proposal={},artifacts={'task':{}},
                                  verification={'payload':{'semantic_review':status}}))
    assert state['validated'] is None


def metadata():
    record = dict(claim_id='p1',kind='literal',unit_provenance='explicit',value_fixed_by_source=True)
    return dict(raw_proposal=dict(facts=[dict(name='x',value=3,unit='m',line_start=2,line_end=2)],
                                  goals=[dict(missing=['pending'],kind='untrusted')]),
                compilation=dict(facts={'x':'p1'},goals={'g1':{'steps':{}}}),
                verification=dict(payload=dict(goals=[],evidence_checks=[record])),
                artifacts=dict(task=dict(payload=dict(goals=[dict(goal_id='g1',kind='fact')])),
                               premises=dict(payload=dict(admitted=[deepcopy(record)]))))


def test_source_and_task_projection():
    event = metadata()
    base = validation_state(event)['validated']
    assert base['goals'] == [{'kind':'fact'}]
    raw = dict(facts=[dict(name='x',value=3)],goals=[dict(missing=['renamed'])])
    result = restore_validated(base,raw,{})
    assert result['facts'][0]['unit']=='m' and result['facts'][0]['line_start']==2
    assert result['goals'][0]==dict(kind='fact',missing=['renamed'])
    raw['facts'][0]['value']=4
    assert 'unit' not in restore_validated(base,raw,{})['facts'][0]
    assert 'unit' not in raw['facts'][0]


@pytest.mark.parametrize('change',[{'unit_provenance':'inferred'}, {'value_fixed_by_source':False},
                                   {'kind':'interpreted'}])
def test_nonliteral_not_promoted(change):
    event = metadata()
    for rec in (event['artifacts']['premises']['payload']['admitted'][0],
                event['verification']['payload']['evidence_checks'][0]):
        rec.update(change)
    assert validation_state(event)['validated']['facts']==[]


def test_binding_needs_two_matching_checks():
    event = metadata()
    event['verification']['payload']['evidence_checks'].clear()
    assert validation_state(event)['validated']['facts']==[]


@pytest.mark.parametrize('names',[[],['unknown'],['x','x']])
def test_patch_refuses_unavailable_or_ambiguous_names(names):
    with pytest.raises(ContractError):
        merge_named(validation_state(metadata())['validated'],dict(patch=True,reuse_facts=names))


def test_patch_does_not_transfer_computations():
    base = validation_state(metadata())['validated']
    assert merge_named(base,dict(patch=True,reuse_facts=['x'],goals=[]))==dict(facts=base['facts'],goals=[])
    with pytest.raises(ContractError):
        restore_validated(dict(base,required={'g1':[['rule_sources','q']]}),
                          dict(facts=[],goals=[{}]),{})
