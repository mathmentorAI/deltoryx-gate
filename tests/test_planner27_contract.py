"""Publication equality and projection contracts. No product evaluation."""
import pytest
from claimlayer.v4.conclusions import same_proposition, same_value
from claimlayer.v4.continuity import reminders


@pytest.mark.parametrize('a,b,ok', [
    (1, '1.00', True), (1, True, False), (1, 1.00000000001, False),
    ('2025-01-02', '2025-01-03', False), ('2025-02-01', '2025-02-01', True),
    (None, None, False), ('red', 'blue', False),
    (dict(x=1), dict(x=1), True)])
def test_exact_publication_values(a, b, ok):
    assert same_value(dict(value=a), dict(value=b)) is ok


def test_numeric_identity():
    assert not same_value(dict(value=2,unit='m'),dict(value=2,unit='ft'))
    assert not same_value(dict(value=0.1,exact_ratio='1/10'),dict(value=0.1,exact_ratio='10000000000000001/100000000000000000'))
    assert not same_value(dict(value=0.1,exact_ratio='1/0'),dict(value=0.1))


@pytest.mark.parametrize('field', ['scope','revision','conditions','subject','predicate','polarity','kind'])
def test_scope_is_binding(field):
    assert not same_proposition({field:'a'}, {field:'b'})


def test_reminders_are_blind_to_candidate_values():
    prior = dict(kind='result',predicate='q',derived='hidden',evidence='hidden',observed='hidden')
    data = reminders(dict(continuity=dict(prior=[prior],objective={},response_kind='answer')))
    assert data['prior_obligations']==[dict(kind='result',predicate='q')]
