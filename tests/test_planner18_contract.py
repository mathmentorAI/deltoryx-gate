"""Schema and data-flow checks only. No planner, model or verification runs."""
from claimlayer.v4.plan_synthesis import build_derivation_plan_schema, build_planner_prompt
from claimlayer.v4.proof_search import expression_dependencies


def test_rule_citation_schema_and_prompt():
    schema = build_derivation_plan_schema(document_ids=[], units=[])
    step = schema['properties']['plans']['items']['properties']['steps']['items']
    assert 'rule_sources' in step['required']
    assert step['properties']['rule_sources']['items']['type'] == 'string'
    for mode in (False, True):
        prompt = build_planner_prompt(structured_output=mode)
        assert 'rule_sources' in prompt and 'Work backwards' in prompt


def test_scoped_dependencies_exclude_dead_and_shadowed_inputs():
    expr = {'let': {'tmp': {'input':'x'}, 'x': {'const': 1}}, 'in': {'input':'x'}}
    assert expression_dependencies(expr, ['x']) == set()
    expr['in'] = {'input':'tmp'}
    assert expression_dependencies(expr, ['x']) == {'x'}


def test_backward_slice_tracks_operands_and_rule_citations_separately():
    from claimlayer.v4.proof_search import backward_slice
    graph = dict(conclusion_id='root', steps=[
        dict(step_id='a', conclusion_id='root', premises=['other','item'], rule_sources=['ref']),
        dict(step_id='b', conclusion_id='other', premises=['item']),
        dict(step_id='c', conclusion_id='unused', premises=[]),
    ])
    trace = backward_slice(graph, {'item': {}})
    assert trace['operand_leaves'] == ['item']
    assert trace['rule_leaves'] == trace['unresolved'] == ['ref']
    assert trace['disconnected_steps'] == ['c']
    assert [edge['step_id'] for edge in trace['backward_edges']] == ['a','b']


def test_cycle_walk_is_bounded_before_topological_validation():
    from claimlayer.v4.proof_search import backward_slice
    trace = backward_slice(dict(conclusion_id='x',steps=[dict(conclusion_id='x',premises=['x'])]), {})
    assert len(trace['backward_edges']) == 1
