"""Compiler and signature contracts. No product runs."""
import pytest
from claimlayer.v4.reconstruction import order_bindings, ExpressionError
from claimlayer.v4.obligations import presence_signature


def test_binding_order_is_independent_of_json_order():
    for names in [('a','z'),('z','a')]:
        bindings = {'a':{'input':'z'},'z':{'input':'x'}}
        node = {'let':{name:bindings[name] for name in names},'in':{'input':'a'}}
        assert list(order_bindings(node)['let']) == ['z','a']


def test_nested_scope_keeps_local_bindings_local():
    nested = {'let':{'b':{'input':'x'}},'in':{'input':'b'}}
    expr = {'let':{'b':{'input':'a'},'a':nested},'in':{'input':'b'}}
    assert list(order_bindings(expr)['let']) == ['a','b']


def test_cycle_rejected():
    with pytest.raises(ExpressionError,match='Cyclic'):
        order_bindings({'let':{'a':{'input':'b'},'b':{'input':'a'}},'in':{'input':'a'}})


def test_presence_is_a_positive_field_signature():
    record=dict(kind='literal',entity='e',predicate='x',value=0,polarity=1,
                value_fixed_by_source=True,conditions=[],scope={},revision_mode='source')
    assert presence_signature(record)==dict(subject='e',predicate='present:x',
                                            conditions=[],scope={},revision='source')
    for change in (dict(value=False),dict(polarity=-1),dict(kind='interpreted'),dict(value=None)):
        with pytest.raises(ValueError):
            presence_signature({**record,**change})
