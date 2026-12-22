"""Backward dependency discovery over model-supplied proof candidates."""
from __future__ import annotations

from collections import deque


def backward_slice(plan, records):
    """Trace the root to source IDs. Forward graph validation still checks cycles and collisions."""
    root = plan.get('conclusion_id')
    steps = plan.get('steps', [])
    producers = {step.get('conclusion_id'): step for step in steps}
    guards = set()
    agenda = deque([root] if root is not None else [])
    visited, operands, citations, edges = set(), set(), set(), []
    while agenda:
        node = agenda.popleft()
        if not isinstance(node, str) or not node:
            raise ValueError('INVALID_PROOF_NODE_ID')
        if node in visited:
            continue
        visited.add(node)
        if node not in producers:
            operands.add(node)
            continue
        step = producers[node]
        inputs = step.get('premises', [])
        refs = step.get('rule_sources', [])
        for group in (inputs, refs):
            if not isinstance(group, list) or not all(isinstance(x, str) and x for x in group):
                raise ValueError('INVALID_PROOF_REFERENCES')
        conditions = step.get('applicability', [])
        if not isinstance(conditions, list) or len(conditions)>128 or any(
                not isinstance(c,dict) or not isinstance(c.get('fact_id'),str) or not c['fact_id'] for c in conditions):
            raise ValueError('Invalid applicability array, each check needs a fact_id')
        guards.update(c['fact_id'] for c in conditions)
        citations.update(refs)
        edges.append(dict(conclusion_id=node, step_id=step.get('step_id'),
                          operation=step.get('operation'), requires=inputs, rule_sources=refs, applicability=conditions))
        agenda.extend(inputs)
    return dict(root=root, backward_edges=edges, operand_leaves=sorted(operands),
                rule_leaves=sorted(citations), applicability_leaves=sorted(guards),
                unresolved=sorted((operands | citations | guards) - records.keys()),
                disconnected_steps=[s.get('step_id') for s in steps if s.get('conclusion_id') not in visited])


def expression_dependencies(expr, inputs):
    """Free data dependencies of a validated expression, following let bindings and shadowing."""
    def visit(node, env):
        if 'input' in node:
            return env[node['input']]
        if 'const' in node:
            return set()
        if 'let' in node:
            inner = dict(env)
            for name, binding in node['let'].items():
                inner[name] = visit(binding, inner)
            return visit(node['in'], inner)
        return set().union(*(visit(arg, env) for arg in node['args']))

    return visit(expr, {name: {name} for name in inputs})


_EVIDENCE_GAP_OBLIGATION_REASONS = frozenset({
    "UNVERIFIED_POPULATION_COMPLETENESS",
    "SUBTOTAL_PRESENTED_AS_TOTAL",
    "AMBIGUOUS_EVENT_DUPLICATION",
    "TEMPORAL_PRECISION_INSUFFICIENT_FOR_EXACT_VALUE",
    "UNJUSTIFIED_TEMPORAL_PRECISION",
    "APPROXIMATION_HIDES_WIDE_UNCERTAINTY",
    "COMPARISON_OVERLAPPING_INTERVALS",
    "ALLEN_RELATION_AMBIGUOUS",
    "INCOMPLETE_TEMPORAL_INTERVALS",
    "PREMISE_HAS_UNRESOLVED_CONDITION",
    "MISSING_OR_UNPARSEABLE_DATES",
})


def _is_evidence_gap_missing_entry(entry) -> bool:
    if isinstance(entry, str) and entry.strip():
        return True
    if not isinstance(entry, dict):
        return False
    role = entry.get('role')
    if role == 'pending_formal_obligations':
        obs = entry.get('obligations')
        if not obs:
            return False
        for ob in obs:
            if not isinstance(ob, dict):
                return False
            reasons = [str(r) for r in (ob.get('reasons') or ()) if str(r).strip()]
            if not reasons or not (set(reasons) <= _EVIDENCE_GAP_OBLIGATION_REASONS):
                return False
        return True
    if role == 'formal_obligation':
        desc = str(entry.get('description') or '').strip()
        reasons = [r.strip() for r in desc.split(';') if r.strip()]
        return bool(reasons) and set(reasons) <= _EVIDENCE_GAP_OBLIGATION_REASONS
    if role in {'derivation', 'unexecuted_model_assertion'}:
        return False
    return bool(entry.get('description'))


def proof_verdict(row):
    """Separate an open evidence obligation from a failure to construct a proof."""
    status = row['derivation_status']
    if status != 'valid':
        if status == 'incomplete':
            missing = row['missing_premises']
            if missing and all(_is_evidence_gap_missing_entry(m) for m in missing):
                return 'undetermined'
        return 'unverified'
    if row.get('requested_kind') and row['formal_comparison']=='not_evaluated':
        return 'conditional_derived' if row['target'].get('conditions') else 'derived'
    verdict = {'satisfied': 'supported', 'contradicted': 'refuted'}.get(row['formal_comparison'])
    if not verdict:
        return 'unverified'
    return ('conditional_' if row['target'].get('conditions') else '') + verdict
