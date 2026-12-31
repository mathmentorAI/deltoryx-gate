"""Objective and projection contracts only. No model or product invocation."""
import pytest
from claimlayer.v4.context import build_context
from claimlayer.v4.continuity import bind_objective, reminders, EXTRA_FIELDS
from claimlayer.v4.obligations import REVIEW_SCHEMA


def context():
    return build_context({'s':'source'},'assertion')


def test_opt_in_and_review_schema():
    ctx=context()
    assert bind_objective(ctx,None,None,None,'u') is ctx
    assert set(EXTRA_FIELDS)=={'answer_goals','links','unmet_inputs','selectors','unused','account'}
    assert REVIEW_SCHEMA['required']==['issues']


@pytest.mark.parametrize('bad',[{}, {'question':'','value_type':'number'},
                                {'question':'q','value_type':'unsupported'},
                                {'question':'q','value_type':'number','answer':4}])
def test_bad_objective(bad):
    with pytest.raises(ValueError):
        bind_objective(context(),bad,'answer',None,'u')


def test_identity_excludes_response_kind_and_includes_registry():
    objective=dict(question='q',value_type='date')
    def key(kind,registry):
        return bind_objective(context(),objective,kind,None,registry).payload['continuity']['key']
    assert key('answer','a')==key('abstention','a')
    assert key('answer','a')!=key('answer','b')


def test_prior_projection_omits_values():
    cp=dict(continuity=dict(objective={'question':'q','value_type':'number'},response_kind='answer',
                            prior=[dict(derived='private',predicate='length',evidence='private')]))
    assert reminders(cp)['prior_obligations']==[{'predicate':'length'}]


def test_reject_serialized_history():
    with pytest.raises(ValueError):
        bind_objective(context(),{'question':'q','value_type':'text'},'answer',{},'u')
