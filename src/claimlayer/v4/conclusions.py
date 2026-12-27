"""Publish a source-relative conclusion only after two linked, fresh proofs."""

from ..semantic.models import canonical, digest
from ._formal_utils import _value_kind
from .semantic_identity import same_field, same_role, same_value
from .reconstruction import GRADES, weakest


def same_proposition(left, right):
    if not same_field(left,right) or not same_role(left,right):
        return False
    fields = ('subject', 'scope', 'conditions', 'revision', 'polarity', 'kind')
    return all(canonical(left.get(k)) == canonical(right.get(k)) for k in fields)


def proof_record(context, verification, decision, *, supported=False, allow_display=False):
    vp = verification.payload
    state = context.payload.get('continuity')
    progress = vp.get('objective_progress') or {}
    question = state and state['response_kind']=='question'
    verdict = 'derived' if question else 'supported' if supported else 'refuted'
    comparison = 'not_evaluated' if question else 'satisfied' if supported else 'contradicted'
    if (any(c['status']!='rechecked' for c in progress.get('repair_checks',[]))
            or not state or vp.get('unmet_inputs') or state['response_kind'] not in ('answer','question') or decision['disposition'] != 'INFORM'
            or decision['authorized'] or not (decision.get('claim_coverage') or {}).get('complete')
            or vp.get('semantic_review') != 'no_objection' or vp['derivation_status'] != 'valid'
            or len(vp['goals']) != 1 or progress.get('key') != state['key']
            or progress.get('turn') != state['turn'] or not verification.depends_on(context)):
        return None
    goal = vp['goals'][0]
    target, result, proof = goal['target'], goal['conclusion'], goal.get('proof') or {}
    grade = (goal.get('reliability') or {}).get('grade')
    if (not result or grade not in GRADES or goal.get('proof_verdict') != verdict
            or goal['formal_comparison'] != comparison or goal['derivation_status'] != 'valid'
            or progress.get('answer_goals') != [goal['goal_id']]
            or _value_kind(result['value']) != state['objective']['value_type']
            or target['kind'] != 'fact' or target['conditions'] or target['polarity'] != 1
            or any(target[k] != result.get(k) for k in ('subject','predicate','revision','scope','conditions','polarity'))
            or ((goal.get('precision') or {}).get('relation') == 'compatible_if_rounded'
                and not allow_display)
            or proof.get('root') != result.get('claim_id') or not proof.get('forward_steps')
            or any(proof.get(k) for k in ('unresolved','disconnected_steps','open_obligations','hypotheses'))
            or goal.get('missing_premises')):
        return None
    leaves = set(proof['operand_leaves'] + proof['rule_leaves'] + proof['applicability_leaves'])
    refs = {f['claim_id']:f['evidence'] for f in vp['evidence_checks'] if f['claim_id'] in leaves}
    steps = goal['verified_steps']
    if (not proof['operand_leaves'] or set(refs) != leaves
            or [s['step_id'] for s in steps] != proof['forward_steps']
            or steps[-1]['conclusion_id'] != proof['root']):
        return None
    return dict(turn=state['turn'], objective_key=state['key'], goal_id=goal['goal_id'],
                context_digest=context.content_digest, verification_digest=verification.content_digest,
                submitted=target, derived=result, grade=grade, assumptions=goal['assumptions'],
                evidence=refs, steps=[{k:s[k] for k in ('step_id','operation','premises','rule_sources',
                      'applicability','conclusion_id','recomputed_value','recomputed_unit')} for s in steps])


def offer_conclusion(previous, context, verification, decision, registry, *, supported=False, allow_display=False):
    """Previous evidence is inspected only at publication, never used to derive the answer."""
    if previous is None:
        return None, 'no_previous_turn'
    question = context.payload['continuity']['response_kind']=='question'
    expected = 'derived' if question else 'supported' if supported else 'reproduced_discrepancy'
    if decision['answer_resolution']['status'] != expected and not (
            allow_display and decision['answer_resolution']['status']=='rounding_review'):
        return None, 'no_rechecked_discrepancy'
    state = context.payload['continuity']
    if (not context.depends_on(previous.decision) or state['previous_decision'] != previous.decision.content_digest
            or not previous.decision.depends_on(previous.context)
            or not previous.decision.depends_on(previous.verification)):
        return None, 'broken_receipt_chain'
    before = proof_record(previous.context, previous.verification, previous.decision.payload, supported=supported,allow_display=allow_display)
    after = proof_record(context, verification, decision, supported=supported,allow_display=allow_display)
    if not before or not after:
        return None, 'requires_two_complete_confirmations' if supported else 'requires_two_complete_refutations'
    if (before['turn'] + 1 != after['turn'] or before['objective_key'] != after['objective_key']
            or before['verification_digest'] == after['verification_digest']
            or not same_proposition(before['submitted'], after['submitted'])):
        return None, 'different_proposition_or_turn'
    if question and (previous.context.payload['continuity']['response_kind']!='question'
                     or before['submitted']['value'] is not None or after['submitted']['value'] is not None):
        return None, 'different_request'
    if not question and not same_value(before['submitted'], after['submitted'], registry):
        return None, 'submitted_answer_changed'
    if not same_value(before['derived'], after['derived'], registry):
        return None, 'derived_answer_changed'
    checks = decision['objective_progress']['checks']
    if (len(checks) != len(state['prior']) or not all(c['status']=='rechecked' for c in checks)
            or not any(p['kind']=='result' and p['turn']==before['turn']
                       and c['current_id']==after['goal_id'] and c['obligation_id']==p['obligation_id']
                       for p,c in zip(state['prior'],checks))):
        return None, 'open_obligation'
    proofs = [before, after]
    assumptions = {canonical(x):x for p in proofs for x in p['assumptions']}
    answer = {k:v for k,v in after['derived'].items() if k != 'claim_id'}
    certificate = dict(version='gate-conclusion-1', origin='deltoryx_gate',
                       status='demonstrated_and_reproduced', objective=state['objective'], answer=answer,
                       grade=weakest([p['grade'] for p in proofs]), assumptions=list(assumptions.values()),
                       scope='conditional_on_cited_sources_and_model_interpretation',
                       review_required=True, authorized=False, automatically_substituted=False,
                       previous_decision=state['previous_decision'], proofs=proofs)
    readings = [v.payload.get('interpretations',[]) for v in (previous.verification,verification)]
    if any(readings):
        certificate['interpretations'] = readings
    paths = []
    for receipt in (previous.verification,verification):
        operation = receipt.payload['goals'][0].get('operation_certificate') or {}
        paths.append(dict(fingerprint=operation.get('fingerprint'),decisions=operation.get('decisions',[]),
                          selector_nonzero=operation.get('selector_nonzero',{})))
    if any(p['decisions'] for p in paths):
        certificate['branch_proofs'] = paths
        certificate['equivalence_scope'] = 'executed_branches_under_verified_conditions'
        if any('corroboration' in d for p in paths for d in p['decisions']):
            certificate['grade'] = weakest([certificate['grade'],'E'])
    bridges = [a for c in checks for a in c.get('alignments',[])]
    if bridges:
        certificate['selector_alignments'] = bridges
        certificate['grade'] = weakest([certificate['grade'],'E'])
    if certificate['grade'] == 'E':
        reasons = []
        seen_keys = set()
        for receipt in (previous.verification, verification):
            g0 = (receipt.payload.get('goals') or [{}])[0]
            for item in ((g0.get('reliability') or {}).get('grade_e_reasons') or ()):
                key = canonical(item)
                if key not in seen_keys:
                    seen_keys.add(key)
                    reasons.append(item)
        if any('corroboration' in d for p in paths for d in p['decisions']):
            reasons.append({
                'code': 'corroboration',
                'review_priority': 'medium',
                'concept': 'branch_corroboration',
                'interpreted_value': True,
                'document_id': None,
                'quote': '',
            })
        if bridges:
            reasons.append({
                'code': 'selector_alignment',
                'review_priority': 'medium',
                'concept': 'selector_alignment',
                'interpreted_value': len(bridges),
                'document_id': None,
                'quote': '',
            })
        certificate['grade_e_reasons'] = reasons
    return dict(certificate, digest=digest(certificate)), 'offered'


def prior_answer_for_review(previous, context, verification, decision):
    """Retain a linked proof for inspection. A witness never re-proves a calculation."""
    state = context.payload.get('continuity')
    if (previous is None or not state or state['response_kind'] != 'abstention'
            or decision['answer_resolution']['status'] != 'refuted'
            or decision['authorized']
            or not verification.depends_on(context) or not context.depends_on(previous.decision)
            or state['previous_decision'] != previous.decision.content_digest
            or not previous.decision.depends_on(previous.context)
            or not previous.decision.depends_on(previous.verification)):
        return None
    goal = verification.payload['goals'][0]
    target = goal['target']
    if (not str(target['predicate']).startswith('present:') or target['value'] is not False
            or target['conditions'] or target['polarity'] != 1
            or (goal.get('conclusion') or {}).get('value') is not True
            or goal.get('proof_verdict') != 'refuted' or goal['derivation_status'] != 'valid'):
        return None
    prior = proof_record(previous.context, previous.verification, previous.decision.payload)
    if (not prior or prior['objective_key'] != state['key'] or prior['turn']+1 != state['turn']
            or not any(p['kind']=='result' and p['turn']==prior['turn']
                       and p['derived']==prior['derived'] for p in state['prior'])):
        return None
    record = dict(status='previous_calculation_only', proof=prior,
                  witness_coverage=decision.get('claim_coverage'), establishes_sufficiency=False,
                  previous_decision=state['previous_decision'], witness_goal=goal['goal_id'],
                  witness_verification=verification.content_digest, objective=state['objective'],
                  reproduced=False, review_required=True, authorized=False,
                  automatically_substituted=False)
    return dict(record,digest=digest(record))


def is_absence_refuted(goal):
    target=goal['target']
    return (target['predicate'].startswith('present:') and target['value'] is False
            and target['polarity']==1 and goal.get('proof_verdict')=='refuted'
            and (goal.get('conclusion') or {}).get('value') is True)


def reviewed_gaps(verification, decision):
    """A cited requirement supports abstention, never a proof of absence."""
    vp = verification.payload
    if (decision['disposition']=='INFORM' and vp.get('semantic_review')=='no_objection'
            and (decision.get('claim_coverage') or {}).get('complete')
            and vp['derivation_status']=='valid' and vp['goals']
            and all(is_absence_refuted(g) for g in vp['goals'])):
        present={g['target'].get('semantic_id') for g in vp['goals']}
        return {(r['semantic_id'],r['document_id']):r for r in vp.get('unmet_inputs',[])
                if r['semantic_id'] not in present}
    if (decision['escalation_category'] != 'insufficient_evidence'
            or vp.get('semantic_review') != 'no_objection'
            or vp['derivation_status'] != 'incomplete' or not vp['goals']
            or any(g.get('proof_verdict') != 'undetermined' for g in vp['goals'])
            or not (decision.get('claim_coverage') or {}).get('complete')):
        return {}
    return {(r['semantic_id'], r['document_id']):r for r in vp.get('unmet_inputs', [])}


def resolve_objective(previous, context, verification, decision, registry):
    """Report a linked replication independently of whether the solver accepts it."""
    state = context.payload['continuity']
    result = dict(status='unresolved', authorized=False, review_required=True,
                  objective_key=state['key'], automatically_substituted=False)
    if (not previous or not verification.depends_on(context)
            or not context.depends_on(previous.decision)
            or not previous.decision.depends_on(previous.context)
            or not previous.decision.depends_on(previous.verification)
            or state['previous_decision'] != previous.decision.content_digest
            or state['key'] != previous.context.payload['continuity']['key']
            or context.payload['original_claim'] != previous.context.payload['original_claim']
            or state['response_kind'] != previous.context.payload['continuity']['response_kind']):
        return dict(result, reason='requires_linked_repeat_of_original_claim')
    first = reviewed_gaps(previous.verification,previous.decision.payload)
    second = reviewed_gaps(verification,decision)
    shared = sorted(first.keys() & second.keys())
    if shared:
        return dict(result, status='insufficient_evidence', absence_proven=False,
                    requirements=[dict(first=first[k],second=second[k]) for k in shared],
                    verifications=[previous.verification.content_digest,verification.content_digest])
    certificate = decision['gate_conclusion']
    reason = decision['conclusion_check']
    if decision['answer_resolution']['status']=='supported':
        certificate, reason = offer_conclusion(previous,context,verification,decision,registry,supported=True)
    if decision['answer_resolution']['status']=='rounding_review':
        certificate, reason = offer_conclusion(previous,context,verification,decision,registry,allow_display=True)
    if certificate:
        return dict(result,status='reproduced',certificate=certificate,
                    display_comparison=verification.payload['goals'][0].get('precision'))
    progress = decision.get('objective_progress') or {}
    pending = [c for c in progress.get('checks',[]) if c['status']=='open']
    if (pending and state['response_kind'] in ('answer','question')
            and all(c['kind'] in ('input','operation') for c in pending)
            and any(c['kind']=='result' and c['status']=='rechecked' for c in progress['checks'])):
        supported = decision['answer_resolution']['status']=='supported'
        before = proof_record(previous.context, previous.verification, previous.decision.payload, supported=supported)
        after = proof_record(context, verification, decision, supported=supported)
        if (before and after and before['turn']+1==after['turn']
                and same_proposition(before['submitted'],after['submitted'])
                and same_value(before['derived'],after['derived'],registry)):
            result['provisional'] = dict(calculation=after['derived'], reproduced=False,
                                         pending=pending, review_required=True,
                                         verifications=[before['verification_digest'],after['verification_digest']])
    pair = [(decision, verification.payload), (previous.decision.payload, previous.verification.payload)]
    refuted = any(d['disposition']=='INFORM' and v.get('semantic_review')=='no_objection'
                  and v['goals'] and all(is_absence_refuted(g) for g in v['goals']) for d,v in pair)
    trigger = continuation_reason(state['response_kind'], refuted,
                                  [d['escalation_category'] for d,_ in pair],
                                  all_unmet_empty=all(
                                      v.get('semantic_review') == 'no_objection'
                                      and not (d.get('objective_progress') or {}).get('pending_inputs')
                                      for d, v in pair
                                  ))
    if trigger:
        return dict(result, reason=trigger, next_action='derive_question')
    return dict(result,reason=reason)



def continuation_reason(kind, refuted, categories, *, all_unmet_empty=False):
    """Search once more without turning a failed attempt into evidence."""
    categories = set(categories)
    if kind not in ('answer','abstention') or categories - {None,'planner_defect','insufficient_evidence'}:
        return None
    if kind=='abstention' and refuted:
        return 'absence_refuted'
    if 'planner_defect' in categories:
        return 'incomplete_planning'
    if kind=='answer' and categories == {None, 'insufficient_evidence'}:
        return 'inconsistent_evidence_retrieval'
    if kind=='abstention' and not refuted and categories == {'insufficient_evidence'} and all_unmet_empty:
        return 'unrequired_abstention_field'
    return None
