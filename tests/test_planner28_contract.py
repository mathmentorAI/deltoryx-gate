"""Registry, arithmetic and schema contracts only. No planner or proof execution."""
import pytest
from claimlayer.v4.quantities import scale, equal_quantities, measurement_witness
from claimlayer.v4.vocabulary import PHYSICAL_UNITS as units, Unit, UnitRegistry
from claimlayer.v4.plan_synthesis import build_named_schema
from claimlayer.v4.conclusions import same_value
from claimlayer.v4.obligations import presence_signature


@pytest.mark.parametrize('a,ua,b,ub,ok', [
    (19,'mm Hg',19,'mmHg',True), (1,'ft',12,'in',True),
    (100,'cm',1,'m',True), (23,'g',23,'mg',False),
    (2,'weeks',14,'days',True), (5,'days',5,'business_days',False),
    (10,'mEq/L',10,'mmol/L',False), (3,'m',3,None,False),
    (0,'m',0,'kg',False), (1,'undefined',1,'undefined',False),
    (1,'m',100.000000001,'cm',False), (0,'g',0,'kg',True)])
def test_exact_units(a,ua,b,ub,ok):
    x,y = dict(value=a,unit=ua),dict(value=b,unit=ub)
    assert equal_quantities(x,y,units) is ok
    assert same_value(y,x,units) is ok


def test_domain_registry_controls_scale():
    custom = UnitRegistry([Unit('piece','count'),Unit('pack','count','6',('bundle',))])
    assert scale('bundle','piece',custom)==6
    with pytest.raises(ValueError):
        scale('bundle','piece',units)


def test_unit_witness_metadata():
    data = dict(claim_id='a',value=1,unit='m',unit_provenance='explicit')
    result = measurement_witness(data,'in',units)
    assert result['status']=='present_convertible' and result['exact_ratio']=='5000/127'
    assert measurement_witness(data,'meters',units)['status']=='present_equivalent'
    assert measurement_witness(data,None,units)['status']=='present'
    with pytest.raises(ValueError):
        measurement_witness(data,'s',units)
    with pytest.raises(ValueError):
        measurement_witness(dict(data,unit_provenance='inferred'),'m',units)


def test_presence_keeps_field_and_scope():
    item = dict(kind='literal',polarity=1,value_fixed_by_source=True,value=1,
                entity='parcel',predicate='width',revision_mode='source',conditions=[],scope={'event':'a'})
    sig = presence_signature(item)
    assert sig['predicate']=='present:width' and sig['scope']==item['scope']
    assert sig != presence_signature(dict(item,predicate='length'))
    with pytest.raises(ValueError):
        presence_signature(dict(item,kind='interpreted'))


def test_schema_has_separate_unit():
    schema=build_named_schema(['doc'],['m','kg'])['properties']['goals']['items']
    assert schema['properties']['requested_unit']==schema['properties']['unit']


def test_repair_alias_only():
    from claimlayer.v4.repair import same_frozen_goals
    before = [dict(value=1,unit='m')]
    assert same_frozen_goals(before,[dict(value=1,unit='metre')],units)
    assert not same_frozen_goals(before,[dict(value=1,unit='cm')],units)
    assert not same_frozen_goals(before,[dict(value=100,unit='cm')],units)
    assert not same_frozen_goals(before,[dict(value=1,unit=None)],units)
