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


@pytest.mark.parametrize('text', ['x**0', 'x**9', 'x**-1', 'x**1.5', '(x+x)**2', '(x**2)**2'])
def test_general_power_compiles_to_pow_primitive(text):
    expr, args = formula_tree(text)
    assert args == ['x']
    assert expr['op'] == 'pow'


def test_question_cannot_supply_an_assertion():
    ctx=build_context({'s':'source'},'question')
    obj=dict(question='question',value_type='number')
    state=bind_objective(ctx,obj,'question',None,'u').payload['continuity']
    validate_asserted_value({'value':None},'question',state)
    with pytest.raises(ContractError):
        validate_asserted_value({'value':123},'question',state)
    with pytest.raises(ValueError):
        bind_objective(ctx,dict(obj,question='different'),'question',None,'u')


def test_turn_prompt_binding_is_exclusive():
    from claimlayer.v4.plan_synthesis import turn_instruction
    def instruction(kind):
        return turn_instruction(dict(continuity=dict(response_kind=kind)))
    assert 'value=null' in instruction('question')
    assert 'value=null' not in instruction('answer')
    assert 'asserted value' in instruction('answer')
    assert 'present:' in instruction('abstention')
    assert not turn_instruction({})


def test_selector_metadata_uses_only_executed_checks():
    from claimlayer.v4.obligations import checked_selectors
    keys = [dict(step_id='s',fact_id='x',passed=True),dict(step_id='s',fact_id='y',passed=False),
            dict(step_id='s',fact_id='z')]
    assert checked_selectors([dict(proof=dict(applicability_checks=keys)),{}])=={('s','x')}


@pytest.mark.parametrize('kind,refuted,categories,reason',[
    ('abstention', True, [None,'planner_defect'], 'absence_refuted'),
    ('abstention', True, [None,None], 'absence_refuted'),
    ('answer', False, [None,'planner_defect'], 'incomplete_planning'),
    ('question', False, ['planner_defect',None], None),
    ('answer', False, ['objective_unresolved',None], None),
    ('answer', False, [None,None], None),
    ('abstention', True, ['infrastructure_error',None], None),
    ('abstention', True, ['confidence_threshold',None], None),
    ('abstention', False, ['insufficient_evidence',None], None),
])
def test_search_budget(kind,refuted,categories,reason):
    from claimlayer.v4.conclusions import continuation_reason
    assert continuation_reason(kind,refuted,categories)==reason
