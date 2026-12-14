"""Engineering only. Arithmetic, syntax and input contracts."""
from fractions import Fraction
import pytest
from claimlayer.v4.context import build_context
from claimlayer.v4.continuity import bind_objective
from claimlayer.v4.contracts import ContractError
from claimlayer.v4.intermediate import formula_tree
from claimlayer.v4.quantities import product_scale
from claimlayer.v4.task_interpretation import validate_asserted_value
from claimlayer.v4.vocabulary import PHYSICAL_UNITS as units


@pytest.mark.parametrize('text,a,b,target,factor',[
    ('a / b ** 2','kg','m','kg/m2',1),
    ('a / (b*b)','kg','cm','kg/m2',10000),
    ('a / b / b','g','cm','kg/m2',10),
    ('a / b','mg','L','mg/dL',Fraction(1,10)),
    ('a / b','g','dL','mg/L',10000),
    ('a / b * (a / a)','mg','L','mg/dL',Fraction(1,10)),
])
def test_product_scale(text,a,b,target,factor):
    expr,args=formula_tree(text)
    assert args==['a','b']
    assert product_scale(expr,dict(a=a,b=b),target,units)==factor


@pytest.mark.parametrize('text',['a/b','a/b**3','a*b**2','b/a**2'])
def test_dimensions_are_binding(text):
    with pytest.raises(ValueError):
        product_scale(formula_tree(text)[0],dict(a='kg',b='m'),'kg/m2',units)


@pytest.mark.parametrize('text',['x**0','x**9','x**-1','x**1.5','(x+x)**2','(x**2)**2'])
def test_bounded_power(text):
    with pytest.raises(ContractError):
        formula_tree(text)


def test_question_cannot_supply_an_assertion():
    ctx=build_context({'s':'source'},'question')
    obj=dict(question='question',value_type='number')
    state=bind_objective(ctx,obj,'question',None,'u').payload['continuity']
    validate_asserted_value({'value':None},'question',state)
    with pytest.raises(ContractError):
        validate_asserted_value({'value':123},'question',state)
    with pytest.raises(ValueError):
        bind_objective(ctx,dict(obj,question='different'),'question',None,'u')
