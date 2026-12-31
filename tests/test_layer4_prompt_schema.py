"""Engineering checks of the prompt template; no model is executed or scored."""
import inspect
import json

from claimlayer.v4.orchestration import ClaimVerifier, verify_claim
from claimlayer.v4.plan_synthesis import (
    ClaimDerivationPlanner,
    DERIVATION_PLANNER_PROMPT,
    DERIVATION_PLANNER_PROMPT_VERSION,
)


def schema():
    text = DERIVATION_PLANNER_PROMPT.split('Required JSON structure:\n', 1)[1]
    return json.JSONDecoder().raw_decode(text)[0]


def test_schema_is_json_with_named_facts_and_nested_steps():
    document = schema()
    assert list(document) == ['facts', 'goals', 'subjects']
    assert all('name' in fact for fact in document['facts'])
    assert all('steps' in goal for goal in document['goals'])
    assert all(key not in json.dumps(document) for key in ('claim_id','goal_id','step_id','conclusion_id'))


def test_diff_presence_schema_names_file_and_side_and_limits_their_use():
    premise = schema()['facts'][0]
    assert 'diff_presence' in premise['kind']
    assert 'file' in premise and premise['side'] == 'added|removed|context'
    assert 'for other premise kinds omit file and side' in DERIVATION_PLANNER_PROMPT
    assert 'Gate supplies IDs' in DERIVATION_PLANNER_PROMPT


def test_diff_example_preserves_the_unresolved_original_request():
    text = DERIVATION_PLANNER_PROMPT
    assert 'fictional Quenlo observatory handbook' in text
    assert 'extend VM tests' not in text
    assert 'predicate=text_present' in text
    assert 'Removed or context lines cannot establish a new addition' in text
    assert 'Keep the original request as a recommendation with value=null and a pending conclusion' in text
    assert 'never replace the whole claim with the easier presence check' in text
    assert 'Each original_quote must still be an exact fragment of the actual claim' in text


def test_default_planner_uses_the_versioned_prompt_and_validated_defaults():
    from claimlayer.v4 import build_derivation_planner_model
    fields = ClaimDerivationPlanner.__dataclass_fields__
    assert fields['prompt'].default is None
    assert fields['prompt_version'].default == DERIVATION_PLANNER_PROMPT_VERSION
    assert fields['structured_output'].default is True
    assert fields['synthesis_mode'].default == 'single'
    assert inspect.signature(ClaimVerifier.__init__).parameters['max_retries'].default == 2
    assert inspect.signature(verify_claim).parameters['max_retries'].default == 2
    default_model = build_derivation_planner_model('test-key')
    assert default_model.model == 'nvidia/nemotron-3.5-super-vl-120b-a12b'
    assert default_model.max_tokens == 32768
    assert default_model.timeout == 300.0
    assert default_model.extra_body['chat_template_kwargs']['enable_thinking'] is True


def test_every_premise_must_have_a_source_reference():
    text = DERIVATION_PLANNER_PROMPT
    assert 'Every premise MUST identify document_id.' in text
    assert 'Never omit both reference forms' in text
    assert 'line_start and line_end (both mandatory)' in text
    assert 'never delete the reference' in text
    assert 'boolean_basis="not_mentioned"' in text
    assert 'Do not emit schema placeholders as source values' not in text
    premise = schema()['facts'][0]
    assert isinstance(premise['line_start'], int) and isinstance(premise['line_end'], int)
    assert 'quote' not in premise  # The range example no longer suggests sending both forms.
