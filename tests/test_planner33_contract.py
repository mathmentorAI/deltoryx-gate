"""Engineering only. Syntax, typed keys and exact scale arithmetic."""
from fractions import Fraction

import pytest

from claimlayer.v4.contracts import ContractError
from claimlayer.v4.equivalence import guard_key, normalize, constant, combine, variable
from claimlayer.v4.intermediate import formula_tree, substitute_quantities
from claimlayer.v4.quantities import additive_scales
from claimlayer.v4.vocabulary import PHYSICAL_UNITS as units


@pytest.mark.parametrize('a,b,factor', [('weeks','days',7),('cm','m',Fraction(1,100)),('kg','g',1000)])
def test_exact_mixed_scales(a,b,factor):
    target, factors = additive_scales([a,b],units,b)
    assert target == units.lookup(b).name and factors == [factor,1]
    assert additive_scales([a,b],units)[1] == [1,Fraction(1,factor)]


@pytest.mark.parametrize('a,b,target', [('weeks','months',None),('kg','g','m'),(None,'m',None),
                                         ('__compound__','kg',None),('days','business_days',None)])
def test_incompatible_scales(a,b,target):
    with pytest.raises(ValueError):
        additive_scales([a,b],units,target)


def test_literal_syntax_is_opt_in():
    with pytest.raises(ContractError):
        formula_tree("qty(2,'m')")
    for text in ['2','2+2',"qty(2,'m') * 3"]:
        with pytest.raises(ContractError):
            formula_tree(text,allow_quantity=True)


def test_constant_substitution_preserves_order_and_multiplicity():
    literal,_ = formula_tree("qty(2,'weeks')",allow_quantity=True)
    tree,_ = formula_tree('term - x + term')
    result = substitute_quantities(tree,{'term':literal})
    assert tree['args'][1]=={'input':'term'}
    value,u = normalize(result,{'x':(variable('x'),'calendar_days')},units,set(),'calendar_days')
    assert u=='calendar_days'
    assert value==combine(constant(28),{k:-v for k,v in variable('x').items()})


def test_guard_type_and_binding():
    def key(v,ident='a',op='eq'):
        return guard_key(ident,dict(value=v,operator=op,unit=None))
    assert len({key(True),key(1),key('1'),key(1,'b'),key(1,op='ne')})==5
