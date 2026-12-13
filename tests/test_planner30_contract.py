"""Registry and reminder metadata contracts only."""
import pytest
from claimlayer.v4.reasoning_state import (extend_registry, public_registry, resolve_handles,
    unmet_inputs, repair_requirements, reviewed_registry)
from claimlayer.v4.semantic_identity import property_identity

ITEM = dict(entity='carton',event='packing',concept='width',predicate='width_cm')
ENTRY = dict(ITEM,**property_identity(ITEM),value=35,unit='cm')
REGISTRY = extend_registry([], [ENTRY])


def test_registry_append_only_without_readings():
    other = dict(ITEM,event='shipping')
    rows = extend_registry(REGISTRY,[dict(ENTRY,predicate='span'),dict(other,**property_identity(other))])
    assert len(REGISTRY)==1 and REGISTRY[0]['labels']==['width_cm']
    assert [r['ref'] for r in rows]==['@c1','@c2']
    assert rows[0]['labels']==['width_cm','span']
    assert not {'unit','semantic_id','value','evidence'} & public_registry(rows)[0].keys()


@pytest.mark.parametrize('registry',[REGISTRY,public_registry(REGISTRY)])
def test_handle_resolves_only_concept(registry):
    mention = dict(ITEM,concept='@c1',predicate='w',unit='m')
    resolved = resolve_handles(dict(facts=[mention]),registry)
    assert resolved['facts']==[dict(mention,concept='width')]
    assert mention['concept']=='@c1'


@pytest.mark.parametrize('change',[dict(entity='pallet'),dict(event='unpacking'),dict(scope={'s':1}),
    dict(concept='@c7'),dict(conditions=['closed']),dict(revision_mode='base')])
def test_reject_unknown_or_wrong_context(change):
    with pytest.raises(ValueError):
        resolve_handles(dict(facts=[dict(dict(ITEM,concept='@c1'),**change)]),REGISTRY)


@pytest.mark.parametrize('review',['failed','flagged',None])
def test_no_unreviewed_promotion(review):
    assert reviewed_registry(dict(concept_registry=REGISTRY),dict(semantic_review=review))==REGISTRY


def test_repair_union_survives_invalid_attempt():
    a = dict(required={'g1':[['rule_sources','rule']]})
    b = dict(required={'g1':[['applicability','guard']]})
    state = repair_requirements({},a)
    state = repair_requirements(state,None)
    assert repair_requirements(state,b)=={'g1':[['rule_sources','rule'],['applicability','guard']]}
    assert len(a['required']['g1'])==1


@pytest.mark.parametrize('change',[dict(quote='unknown'),dict(document_id='other'),dict(concept='@c1'),
                                   dict(entity=''),dict(description=''),dict(value=3)])
def test_requirement_provenance(change):
    row = dict(entity='box',concept='width',event='',description='width required',quote='width',document_id='d')
    docs = [dict(document=dict(document_id='d',text='length times width'))]
    assert unmet_inputs([row],docs)[0]['semantic_id']==property_identity(row)['semantic_id']
    with pytest.raises(ValueError):
        unmet_inputs([dict(row,**change)],docs)


def test_promote_only_current_meaning_without_reassigning_a_ref():
    other = dict(ITEM,event='shipping')
    entries = extend_registry(REGISTRY,[dict(other,**property_identity(other))])
    state = reviewed_registry({},dict(semantic_review='no_objection', derivation_status='valid',
        goals=[],evidence_checks=[dict(other,**property_identity(other))]),entries)
    assert [r['ref'] for r in state]==['@c2']
    assert extend_registry(state,[ENTRY])[-1]['ref']=='@c3'
