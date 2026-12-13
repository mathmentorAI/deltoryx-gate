"""Field continuity contracts only. No planner, proof execution or evaluation."""
import pytest
from claimlayer.v4.contracts import ContractError
from claimlayer.v4.repair import fills_units, retain_fact, preserve


def test_literal_unit_completion():
    goal = dict(original_quote='Rate 9.5 km/h.', value=9.5, unit=None)
    assert fills_units([goal], [dict(goal, unit='km/h')])
    assert not fills_units([goal], [dict(goal, unit='km')])
    assert not fills_units([goal], [dict(goal, unit='km/h', value=10)])
    assert not fills_units([goal, goal], [dict(goal, unit='km/h')])


@pytest.mark.parametrize('quote', ['5 m or 5 m', '15 m', '5 mm', '5 m/s', '5 mm.'])
def test_ambiguous_or_partial_unit(quote):
    goal = dict(original_quote=quote, value=5, unit=None)
    assert not fills_units([goal], [dict(goal, unit='m')])


def test_reference_identity():
    old = dict(name='x', document_id='d', value=2, unit='ft', line_start=4, line_end=6)
    new = dict(name='x', value=2)
    retain_fact(old, new, [])
    assert new == old
    for changes in (dict(value=3), dict(document_id='other'), dict(event='later'), dict(scope={'t':2})):
        new = dict(name='x', value=2, unit='ft') | changes
        retain_fact(old, new, [])
        assert 'line_start' not in new
    new = dict(name='x', value=2, quote='other')
    retain_fact(old, new, [])
    assert 'line_start' not in new


@pytest.mark.parametrize('key', ['rule_sources','assumptions','applicability'])
def test_obligation_metadata(key):
    def fields(step):
        return dict(facts=[], goals=[dict(steps=[dict(name='a', **step)])])
    base = fields({key:['required']})
    raw = fields({})
    assert preserve(base, raw, {}) == base
    assert raw == fields({})
    with pytest.raises(ContractError):
        preserve(base, fields({key:[]}), {})


def test_gap_cannot_silently_disappear():
    old = dict(facts=[],goals=[dict(missing=['time'],unit='h')])
    assert preserve(old,dict(facts=[],goals=[{}]),{}) == old
    with pytest.raises(ContractError):
        preserve(old,dict(facts=[],goals=[dict(missing=[])]),{})
