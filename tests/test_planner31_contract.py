"""Engineering only. Arithmetic identities, metadata and source tokenization."""
import json
import pytest
from claimlayer.semantic.models import digest
from claimlayer.v4.continuity import obligation_class, reminders
from claimlayer.v4.equivalence import variable, constant, times, inverse, combine, terms, equivalent, normalize
from claimlayer.v4.intermediate import formula_tree
from claimlayer.v4.plan_synthesis import build_named_schema
from claimlayer.v4.quantities import cited_ratio, scale
from claimlayer.v4.vocabulary import PHYSICAL_UNITS as units


def test_scalar_algebra():
    x,y = variable('x'),variable('y')
    assert times(combine(x,y),constant(3))==combine(times(x,constant(3)),times(y,constant(3)))
    assert combine(x,x)==times(x,constant(2))
    assert combine(x,y)!=times(x,constant(2))
    assert times(x,y)==times(y,x)


def test_division_keeps_domain():
    domain=set()
    x=variable('x')
    assert times(x,inverse(x,domain))==constant(1)
    assert domain=={'x'}
    with pytest.raises(ValueError):
        inverse(constant(0),domain)
    s=combine(x,variable('y'))
    inv_s=inverse(s,domain)
    assert times(s,inv_s)==constant(1)
    assert len(domain)==2


def test_round_trip_and_changed_domain():
    form=dict(terms=terms(variable('x')),nonzero=['y'])
    row=dict(form=form,fingerprint=digest(form))
    assert equivalent(row,json.loads(json.dumps(row)))
    assert not equivalent(row,dict(row,form=dict(form,nonzero=[])))
    assert not equivalent({}, {})
    assert not equivalent(row,dict(row,fingerprint='stale'))


def test_dimensional_normalization():
    expr,_=formula_tree("x / qty(100, 'cm') * qty(1, 'm')")
    value,unit=normalize(expr,{'x':(variable('x'),'cm')},units,set())
    assert unit=='m' and value==times(variable('x'),constant(scale('cm','m',units)))


@pytest.mark.parametrize('bad',['2 m / 3 kg','2 m = 3 kg + 4','1 m = 0 kg','1 m = 2 m',
                                '1 m = 3 kg = 4 g','2 m < 3 kg','2 m = 3 kg + 1 m'])
def test_non_ratio(bad):
    with pytest.raises(ValueError):
        cited_ratio(bad,units)


def test_ratio_tokenization():
    assert cited_ratio('1 m = 100 cm',units)==[(1,'m'),(100,'cm')]
    assert cited_ratio('Scale: 3 kg = 2 m',units)==[(3,'kg'),(2,'m')]


@pytest.mark.parametrize('kind,category',[('result','semantic'),('operation','operational'),('input','evidence'),
    ('scale','operational'),('witness','evidence'),('rule','evidence'),('requirement','evidence')])
def test_taxonomy(kind,category):
    assert obligation_class(kind)==category


def test_hidden_certificate():
    state=dict(objective={},response_kind='answer',prior=[dict(category='operational',certificate='secret')])
    assert 'secret' not in json.dumps(reminders(dict(continuity=state)))
    assert 'conversion_rule' in build_named_schema([],[])['properties']['goals']['items']['required']


def test_alpha_renaming_preserves_route():
    from claimlayer.v4.equivalence import route_expression
    left = route_expression(formula_tree("a/b")[0],dict(a='length',b='time'))
    right = route_expression(formula_tree("x/y")[0],dict(x='length',y='time'))
    assert left==right
    assert left!=route_expression(formula_tree("y/x")[0],dict(x='length',y='time'))


def test_reject_offset_prefix():
    with pytest.raises(ValueError):
        cited_ratio("2 + 3 kg = 4 m",units)


def test_guard_canonicalization():
    from claimlayer.v4.equivalence import guard_key
    def key(value,operator='ge',unit='m'):
        return guard_key('field',dict(operator=operator,value=value,unit=unit))
    assert key(3)==key(3.0)
    assert key(0.0)==key(-0.0)
    assert key('3')!=key(3) and key(True)!=key(1)
    assert key(3)!=key(3,'gt') and key(3)!=key(3,unit='cm')


@pytest.mark.parametrize('text',['For frozen items: 1 m = 100 cm','1 m = 100 cm only in table A'])
def test_qualified_citation_stays_evidence(text):
    with pytest.raises(ValueError):
        cited_ratio(text,units,standalone=True)


def test_isolated_ratio_marker():
    assert cited_ratio('- 1 in = 2.54 cm',units,standalone=True)[1][1]=='cm'
