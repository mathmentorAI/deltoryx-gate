"""Syntax, schema and graph contracts only. No product evaluation."""
import json
import pytest
from claimlayer.v4.contracts import ContractError
from claimlayer.v4.intermediate import dependency_order, formula_tree, symbol
from claimlayer.v4.plan_synthesis import build_named_schema


def test_named_schema():
    schema = build_named_schema(['doc'], ['m'], True)
    assert {'facts','goals'} <= set(schema['required'])
    assert all(key not in json.dumps(schema) for key in ('goal_id','claim_id','step_id','conclusion_id','fact_id'))


def test_topology():
    assert dependency_order({'a':{'z'},'z':{'k'},'k':set()})==['k','z','a']


@pytest.mark.parametrize('bad',[{'a':{'a'}},{'a':{'b'}},{'a':set(),'b':set()},{}])
def test_bad_graph(bad):
    with pytest.raises(ContractError):
        dependency_order(bad)


def test_expression_syntax():
    expr, args = formula_tree("choose(x > 0, x * qty(2,'m'), y)")
    assert args == ['x','y']
    assert expr['op']=='if'
    assert expr['args'][1]['args'][1]=={'const':2,'unit':'m'}


@pytest.mark.parametrize('text',['x.y','x[0]','x ** y','f(x)','2 + 3','x + 1e500','x +','x()','(x for x in y)'])
def test_non_language(text):
    with pytest.raises(ContractError):
        formula_tree(text)


@pytest.mark.parametrize('text',['',None, 'a b', 'a.b','9bad'])
def test_bad_symbol(text):
    with pytest.raises(ContractError):
        symbol(text)
