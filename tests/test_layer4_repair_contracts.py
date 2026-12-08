"""Engineering checks of malformed plan diagnostics and repair feedback, not model quality."""
import hashlib

import pytest

from claimlayer.v4.contracts import ContractError
from claimlayer.v4.orchestration import _repair_feedback
from claimlayer.v4.plan_synthesis import _validate_goal_plans, DERIVATION_PLANNER_PROMPT, DERIVATION_PLANNER_PROMPT_VERSION
from _layer_fixtures import run, step, goal_row


@pytest.mark.parametrize('entry', ["proposed_operations': [], ", None, False, 17, [], ['g']])
def test_nonobject_plan_reports_position_content_and_top_level_operations(entry):
    plans = [{'goal_id': 'g'}, entry]
    with pytest.raises(ContractError) as caught:
        _validate_goal_plans(plans, {'g'})
    issue = caught.value.to_dict()
    assert issue['code'] == 'INVALID_PLAN_ENTRY'
    assert 'plans[1]' in issue['message'] and 'received' in issue['message']
    assert 'proposed_operations belongs at the top level' in issue['message']
    assert issue['repair_owner'] == 'planning'
    assert plans[1] == entry  # The contract never silently repairs the model's proposal.


@pytest.mark.parametrize('entry', [{'goal_id': 'unknown'}, {'goal_id': []}, {'goal_id': 'g'}])
def test_wrong_or_duplicate_goal_is_distinct_from_a_nonobject(entry):
    with pytest.raises(ContractError) as caught:
        _validate_goal_plans([{'goal_id': 'g'}, entry], {'g'})
    assert caught.value.code == 'INVALID_GOAL_PLAN'
    assert 'plans[1]' in str(caught.value)


def test_identity_rejection_explains_missing_derivation_without_relaxing_the_check():
    _, _, _, verification = run(
        {'d': 'source text'}, 'The code blocks the event loop',
        {'subject': 'd', 'predicate': 'blocks_event_loop', 'value': True},
        [{'claim_id': 'p1', 'kind': 'quote', 'document_id': 'd', 'quote': 'source text'}],
        [step('identity', output={'subject': 'd', 'predicate': 'blocks_event_loop'})],
    )
    row = goal_row(verification)
    issue = next(i for i in row['issues'] if i['code'] == 'IDENTITY_CHANGES_PROPOSITION')
    assert row['derivation_status'] == 'invalid' and row['conclusion'] is None
    assert issue['source_proposition']['predicate'] == 'text_span'
    assert issue['declared_output']['predicate'] == 'blocks_event_loop'
    assert 'conclusion_id=null' in issue['required_change']
    assert 'missing_premises' in issue['required_change']
    assert 'instead of renaming the predicate' in issue['required_change']


def test_coverage_is_excluded_only_from_outgoing_repair_feedback():
    coverage = {'code': 'UNCOVERED_CLAIM_SPANS', 'uncovered_spans': ['unrepresented clause']}
    formal = {'code': 'IDENTITY_CHANGES_PROPOSITION', 'required_change': 'declare the gap'}
    issues = [coverage, formal]
    assert _repair_feedback(issues) == [formal]
    assert issues == [coverage, formal]  # Receipt diagnostics remain untouched.
    assert _repair_feedback([coverage]) == []
    assert _repair_feedback(None) is None


def test_current_prompt_has_a_new_version_and_recorded_content():
    # The unchanged-v4 phase remains identified in its historical audit, not as a runtime option.
    assert DERIVATION_PLANNER_PROMPT_VERSION == 'gate-layers-planner-11'
    assert hashlib.sha256(DERIVATION_PLANNER_PROMPT.encode()).hexdigest() == (
        'b5ce7f2c1e697c15006312c986cf760f979ad2446651f2c78716b58784b55a41'
    )


def test_container_shape_is_checked_before_goal_references():
    with pytest.raises(ContractError) as caught:
        _validate_goal_plans([{'goal_id': 'unknown'}, 'proposed_operations'], {'g'})
    assert caught.value.code == 'INVALID_PLAN_ENTRY'
    assert 'plans[1]' in str(caught.value)
