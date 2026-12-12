"""Engineering checks only, without inference plans or model calls."""
import pytest
from claimlayer.v4.premise_builder import _shared_unit_reference
from claimlayer.v4.vocabulary import PHYSICAL_UNITS
from claimlayer.v4.reconstruction import validate_expression, ExpressionError
from claimlayer.v4.plan_synthesis import build_derivation_plan_schema, merge_repair

@pytest.mark.parametrize('group,quote,value,unit,expected', [
    ('27/32 kg','range 27/32 kg',27,'kg',True),
    ('27/32 kg','range 127/32 kg',27,'kg',False),
    ('27/32 kg','range 27/32 kg',27,'m',False),
    ('27/32 kg','range 27/32 kg',32,'kg',False),
    ('27 kg, 32 kg','27 kg, 32 kg',27,'kg',False),
    ('27/32 kg','27/32 kg or 27/32 kg',27,'kg',False),
])
def test_shared_reference(group,quote,value,unit,expected):
    assert _shared_unit_reference(group,quote,value,unit,PHYSICAL_UNITS) is expected

def test_constant_schema():
    assert validate_expression({'const':1,'unit':'kg'},[]) == 1
    for bad in (False, None, '7'):
        with pytest.raises(ExpressionError):
            validate_expression({'const':bad,'unit':'kg'},[])
    schema=build_derivation_plan_schema(document_ids=[],units=[],has_diff=True)
    for variant in schema['properties']['premises']['items']['anyOf']:
        assert 'shared_unit_span' in variant['required']

def test_repair_keeps_operation_signature_and_original():
    op=dict(name='custom',inputs=['x'],output_unit='m',output_type='number',expression={'input':'x'})
    base=dict(premises=[],plans=[],proposed_operations=[op])
    change={**op,'expression':{'const':1,'unit':'m'}}
    assert merge_repair(base,dict(proposed_operations=[change]))['proposed_operations']==[change]
    assert op['expression']=={'input':'x'}
    for key,val in [('inputs',[]),('name','other'),('output_unit',None),('expression',None)]:
        with pytest.raises(ValueError):
            merge_repair(base,dict(proposed_operations=[{**change,key:val}]))
