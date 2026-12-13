"""Contract checks for property metadata, identifiers and repair. No proof execution."""
import pytest
from claimlayer.v4.semantic_identity import property_identity, same_field, same_role, check_observation
from claimlayer.v4.repair import restore_validated, same_frozen_goals
from claimlayer.v4.plan_synthesis import build_named_schema
from claimlayer.v4.vocabulary import PHYSICAL_UNITS

FIELD = dict(entity='box', concept='width', event='packing')


def test_property_independent_of_representation():
    a = property_identity(dict(FIELD, name='a', unit='cm', value=10, predicate='span', quote='10 cm'))
    b = property_identity(dict(FIELD, name='b', unit='m', value=0.1, predicate='width', quote='0.1 m'))
    assert a == b == property_identity(dict(subject='box',concept='width',event='packing'), goal=True)
    assert a == property_identity(dict(FIELD, value=20))  # Identity never certifies equality.


@pytest.mark.parametrize('change', [dict(entity='crate'),dict(event='unpacking'),dict(scope={'s':1}),
    dict(conditions=['covered']),dict(revision_mode='base'),dict(concept='length'),
    dict(direction='before'),dict(anchor_reference='other')])
def test_property_boundaries(change):
    original = property_identity(FIELD)
    other = property_identity(dict(FIELD, **change))
    assert not same_field(original,other)
    with pytest.raises(ValueError):
        check_observation(original,other)


@pytest.mark.parametrize('bad',[dict(semantic_id='supplied'),dict(concept=' '),dict(concept='present:x'),
                                dict(entity=None),dict(event=1),dict(concept=4)])
def test_bad_keys(bad):
    with pytest.raises(ValueError):
        property_identity(dict(FIELD, **bad))


def test_aliases_do_not_change_role_or_value():
    a = dict(property_identity(FIELD),predicate='width',value=1,unit='m')
    b = dict(a,predicate='span')
    assert same_frozen_goals([a],[b],PHYSICAL_UNITS)
    assert not same_frozen_goals([a],[dict(b,value=2)],PHYSICAL_UNITS)
    assert not same_frozen_goals([a],[dict(b,predicate='present:span')],PHYSICAL_UNITS)
    assert not same_role(a,dict(b,predicate='present:span'))
    assert not same_field(a,dict(predicate='width'))


def test_unique_anchor_only():
    old = dict(FIELD,name='x',kind='literal',document_id='d',unit='m',value=5,quote='5 m')
    new = dict(old,name='y',predicate='span')
    del new['quote']
    def bind(items,**change):
        return restore_validated(dict(facts=items,goals=[]),dict(facts=[dict(new,**change)],goals=[]),{})['facts'][0]
    assert bind([old])['quote']=='5 m'
    assert 'quote' not in bind([old,dict(old,name='z')])
    for change in (dict(value=7),dict(unit='mm'),dict(entity='new'),dict(document_id='other'),dict(event='later')):
        assert 'quote' not in bind([old],**change)


def test_wire_schema():
    fields = build_named_schema(['doc'],['m'])['properties']
    assert {'concept','event','witness'} <= fields['goals']['items']['properties'].keys()
    assert all('concept' in v['properties'] for v in fields['facts']['items']['anyOf'])
