"""Identity and receipt metadata contracts. No inference plans or model calls."""
import pytest
from claimlayer.v4.semantic_identity import (
    property_identity, same_field, same_property, same_value, value_key, obligation_key,
)
from claimlayer.v4.equivalence import guard_key
from claimlayer.v4.repair import same_frozen_goals
from claimlayer.v4.selector_alignment import selector_link
from claimlayer.v4.vocabulary import PHYSICAL_UNITS as units


@pytest.mark.parametrize('a,b,equal',[
    ('Active','active',True), ('EN  ruta','en ruta',True), ('lunes','Monday',True),
    ('a-b','ab',False), ('m²','m2',False), ('a','á',False), ('red','blue',False),
    ('2025-03-01T10:00:00.1Z','2025-03-01T10:00:00.2Z',False),
    (True,1,False), (3,3.0,True), (1,0.9999999999,False),
])
def test_one_key_across_receipt_boundaries(a,b,equal):
    def guard(x):
        return dict(fact='field',operator='eq',value=x,unit=None)
    assert (value_key(a)==value_key(b)) is equal
    assert same_value(dict(value=a),dict(value=b)) is equal
    assert (guard_key('f',guard(a))==guard_key('f',guard(b))) is equal
    assert (obligation_key('applicability',guard(a))==obligation_key('applicability',guard(b))) is equal


def test_dimensioned_guards_and_scoped_concepts():
    def key(v,u):
        return guard_key('field',dict(operator='ge',value=v,unit=u),units)
    assert key(1,'m')==key(100,'cm')!=key(100,'kg')
    assert key(1,'m')!=key(1,'cm')
    def prop(name,event='start'):
        return property_identity(dict(concept=name,entity='a',event=event))
    assert same_property(prop('Load_Class'),prop('load-class'))
    assert not same_property(prop('load_class'),prop('load_class','end'))
    assert not same_field({}, {})
    assert not same_property({}, {})


def test_quote_extension_cannot_change_value():
    old = dict(property_identity(dict(entity='a',concept='color')),predicate='color',
               value='red',original_quote='red')
    new = dict(old,original_quote='box is red')
    assert not same_frozen_goals([old],[new],units)
    assert same_frozen_goals([old],[new],units,allow_extension=True)
    assert not same_frozen_goals([old],[dict(new,value='blue')],units,allow_extension=True)


def test_selector_redirect_requires_the_literal_at_the_same_offset():
    ev = dict(start=0,end=4,quote='azul',revision=1,document_id='d')
    item = dict(kind='literal',polarity=1,value='azul',semantic_id='s',evidence=ev)
    pair = dict(obligation_id='o',current_id='used',anchor='azul',start=0)
    facts = dict(mention=item,used=dict(item,kind='interpreted',value='blue'))
    assert selector_link(pair,{'o':'mention'},facts)
    for change in (dict(semantic_id='other'),dict(polarity=-1),dict(value='red'),
                   dict(evidence=dict(ev,start=4,end=8))):
        assert not selector_link(pair,{'o':'mention'},dict(facts,mention=dict(item,**change)))
