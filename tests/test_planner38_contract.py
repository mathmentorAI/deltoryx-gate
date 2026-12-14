"""Engineering only. Interval algebra and review metadata, without model or verifier calls."""
from fractions import Fraction
import pytest

from claimlayer.v4.branch_proof import implies, stable
from claimlayer.v4.precision import interval
from claimlayer.v4.selector_alignment import reviewed_readings


@pytest.mark.parametrize('op,x,expected',[
    ('ge',8,True), ('ge',10,False), ('gt',10,False), ('lt',11,True),
    ('le',9,False), ('lt',Fraction(21,2),True), ('gt',Fraction(19,2),False),
])
def test_whole_rounding_interval(op,x,expected):
    assert stable(interval(10,1,1),op,x) is expected


@pytest.mark.parametrize('op,x,target,y,expected',[
    ('ge',10,'gt',10,False),('gt',10,'ge',10,True),('ge',10,'ge',9,True),
    ('gt',10,'lt',12,False),('le',10,'lt',11,True),('lt',10,'le',10,True),
    ('le',10,'lt',10,False),('lt',11,'lt',10,False),('ne',10,'gt',11,False),
])
def test_threshold_implication(op,x,target,y,expected):
    assert implies(op,x,target,y) is expected


def test_reading_provenance():
    payload=dict(interpretation_ids=['a'],facts=[dict(claim_id='a',value='blue',
                 evidence=dict(document_id='d',quote='Tono azul'))])
    valid=dict(fact_id='a',quote='azul',reason='Spanish color adjective')
    assert reviewed_readings(payload,[valid])[0]['responsibility']=='model'
    for invalid in ([],[valid,valid],[dict(valid,quote='blue')],[dict(valid,fact_id='b')],
                    [dict(valid,reason='')]):
        with pytest.raises(ValueError):
            reviewed_readings(payload,invalid)
