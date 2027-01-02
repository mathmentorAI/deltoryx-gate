"""Layer 5: check source bindings and execute structured goals. No LLM or original claim input."""
from __future__ import annotations
from dataclasses import asdict
from fractions import Fraction
import time
from typing import Any, Mapping, Sequence
from ..semantic.models import EvidenceRef, canonical
from .contracts import ContextBundle, TaskSpec, PremiseSet, DerivationPlan, VerificationReceipt, problem
from .context import documents
from .premise_builder import bind_premise
from ._formal_utils import (
    _annualized_currency_dimensions_compatible,
    _comparable,
    _rate_spread_dimensions_compatible,
    _topological_steps,
    _value_kind,
    _values_match,
)
from .operations import DEFAULT_OPERATION_CATALOG, OperationCatalog
from .justification import ClaimNode, InferenceStep, JustificationGraph, VerificationObligation
from .evaluation import evaluate_response, VerificationBudget
from .verifiers import DEFAULT_VERIFIER_REGISTRY, VerifierRegistry, VerifierResult
from .reconstruction import classify_grade_e_reasons, parse_proposed_operations, proposed_operation_specs, step_grade, weakest
from .confidence import compute_verification_confidence, goal_confidence_interval

from .proof_search import backward_slice, proof_verdict
from .obligations import check_condition, presence_signature
from .semantic_identity import check_observation, same_property, same_role, same_value
from .quantities import measurement_witness, contextual_witness
from .precision import rational, node_value, compare_display, display, measurement_groups, power_of_ten

CORE_VERSION='verification-core-3'


class _CatalogVerifier:
    """Keep existing v4 formal obligations; use the declared catalog for extended operators."""
    def __init__(self,base,catalog):
        self.base,self.catalog=base,catalog
        self.family,self.verifier_id,self.version,self.guarantee_kind=base.family,base.verifier_id,base.version,base.guarantee_kind

    def verify(self,obligation,context):
        spec=self.catalog.get(context.step.operation)
        proposed=spec is not None and spec.version.startswith('proposed-') and obligation.origin!='engine_mandatory'
        if not proposed:
            result=self.base.verify(obligation,context)
            if result.status!='not_applicable' or obligation.origin=='engine_mandatory':return result
        if spec is None or spec.family!=self.family:
            return self.base.verify(obligation,context)
        out=self.catalog.execute(context.step.operation,context.premises,{**context.step.parameters,**obligation.parameters},context.domain_profile)
        matched=out.ok and same_value(
            dict(value=out.value,unit=out.unit,exact_ratio=out.details.get('exact_ratio')),
            dict(value=context.conclusion.value,unit=context.conclusion.unit,
                 exact_ratio=context.conclusion.metadata.get('exact_ratio')),
            context.domain_profile.effective_unit_registry())
        return VerifierResult(obligation.obligation_id,context.step.step_id,self.family,
                              'verified' if matched else 'unknown' if out.error_kind=='missing_input' else 'refuted',
                              'deterministic_formal',evidence=out.to_dict(),
                              reasons=('CATALOG_OPERATION_VERIFIED' if matched else str(out.error_code or 'CATALOG_OPERATION_MISMATCH'),),
                              verifier_id=f'catalog:{spec.name}',verifier_version=spec.version)


class _NoOpenSemantics:
    family='open_semantics';verifier_id='core:no-open-semantics';version=CORE_VERSION;guarantee_kind='probabilistic_model'
    def verify(self,obligation,context):
        return VerifierResult(obligation.obligation_id,context.step.step_id,self.family,'unknown',
                              'probabilistic_model',reasons=('SEMANTIC_INTERPRETATION_NOT_CERTIFIED_BY_CORE',),
                              verifier_id=self.verifier_id,verifier_version=self.version)


def _formal_registry(base,catalog):
    registry=base or DEFAULT_VERIFIER_REGISTRY
    return VerifierRegistry([_NoOpenSemantics() if f=='open_semantics' else _CatalogVerifier(registry.get(f),catalog) for f in registry.families()])


def _revision_ok(actual,expected):
    return actual==expected or expected in ('source','change') or (expected=='head' and actual in ('added','context')) or (expected=='base' and actual in ('removed','context'))


def _count_scope(details,premise,definition,docs):
    """Qualifiers of a count that make it narrower than 'all lines of the cited subject'."""
    scope={}
    if details.get('structural'):
        diff=premise.metadata.get('diff') or {}
        if details.get('scope')=='range' and details.get('range_covers_file') is False:
            scope['document_lines']=list(diff.get('range') or [])
            scope['file_lines_of_side']=details.get('file_total_observed')
        side=details.get('line_prefix')
        if side==' ':scope['side']='context'
    else:
        ev=premise.evidence[0] if premise.evidence else None
        doc=docs.get(ev.document_id) if ev is not None else None
        whole=doc is not None and ev.start==0 and ev.end>=len(doc.text.rstrip('\n'))
        if ev is not None and not whole:scope['source_span']=[ev.start,ev.end]
    if details.get('contains') is not None and definition is None:
        scope['contains']=details['contains']
    return scope


def _norm_conditions(items: Any) -> list[dict[str, Any]]:
    return [dict(c) if isinstance(c, Mapping) else {'condition': str(c).strip()} for c in (items or ()) if isinstance(c, Mapping) or (isinstance(c, str) and c.strip())]


def _collect_expr_ops(expr: Any) -> tuple[str, ...]:
    """Collect sorted unique primitive operator names present in a proposed expression AST."""
    ops: set[str] = set()
    def _walk(node: Any) -> None:
        if isinstance(node, Mapping):
            op_name = node.get('op')
            if isinstance(op_name, str) and op_name:
                ops.add(op_name)
            for arg in (node.get('args') or ()):
                _walk(arg)
            if isinstance(node.get('let'), Mapping):
                for val in node['let'].values():
                    _walk(val)
                _walk(node.get('in'))
    _walk(expr)
    return tuple(sorted(ops))


# A term of a formula: the power of ten of its own numbers, the product of its other numbers, the scale of its data.
PLAIN = (0, Fraction(1), Fraction(1))


def _number_term(value: Any) -> tuple[int, Fraction, Fraction]:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value:
        return PLAIN
    tens = power_of_ten(abs(value))
    return (0, abs(rational(value)), Fraction(1)) if tens is None else (tens, Fraction(1), Fraction(1))


def _terms(node: Any, inputs: Mapping[str, set]) -> set:
    if not isinstance(node, Mapping):
        return {PLAIN}
    if 'const' in node:
        return {_number_term(node['const'])}
    if 'input' in node:
        return inputs.get(node['input'], {PLAIN})
    if isinstance(node.get('let'), Mapping):
        inner = dict(inputs)
        for name, value in node['let'].items():
            inner[name] = _terms(value, inner)
        return _terms(node.get('in'), inner)
    return _combine(node.get('op'), [_terms(arg, inputs) for arg in node.get('args') or ()]) or {PLAIN}


def _combine(op: Any, args: Sequence[set]) -> set:
    if op not in ('mul', 'div') or not args:
        return set().union(*args)
    sign, out = 1 if op == 'mul' else -1, args[0]
    for other in args[1:]:
        # Only the terms with the largest effect are kept in a very long formula.
        out = set(sorted({(a+sign*x, b*y**sign, c*z**sign) for a, b, c in out for x, y, z in other},
                         key=lambda term: (-abs(term[0]), term))[:256])
    return out


def _removes(term: tuple[int, Fraction, Fraction]) -> bool:
    """Whether the numbers of a term cancel the scale of its data, in one step or in several."""
    tens, number, scale = term
    if scale == 1:
        return False
    if scale < 1:
        tens, number, scale = -tens, 1/number, 1/scale
    return Fraction(10)**-tens >= scale or (number*Fraction(10)**tens).denominator % scale == 0


def _undone_scale(row, records, operations):
    """The declared scale of a datum that the derivation removes again, when the answer states no scale.

    The result then depends on a multiplier that a reader of the answer cannot see. Gate follows the numbers that the
    formulas of the model multiply and divide by. It reads no words.
    """
    if row['target'].get('scale') or row['derivation_status'] != 'valid':
        return None
    leaves = {pid: records[pid] for pid in (row.get('proof') or {}).get('operand_leaves') or () if pid in records}
    scaled = [r['scale'] for r in leaves.values() if r.get('scale')]
    if not scaled:
        return None
    terms = {}
    for pid, record in leaves.items():
        value = record['value']
        # A datum of the case is not a conversion. An exact power of ten can be one, such as "1 million = 1000000".
        own = PLAIN if record.get('scale') else _number_term(value)
        terms[pid] = {(own[0], Fraction(1), rational((record.get('scale') or {}).get('factor', 1)))}
    last = set()
    for step in row['verified_steps']:
        args = [terms.get(pid, {PLAIN}) for pid in step['premises']]
        operation = operations.get(step['operation'])
        if operation is not None and operation.expression is not None:
            last = _terms(operation.expression, dict(zip(operation.inputs, args)))
        else:
            last = _combine(step['operation'], args)
        terms[step['conclusion_id']] = last
    return scaled[0] if any(map(_removes, last)) else None


def _signature(node, predicate):
    return (node.subject, predicate, canonical(node.scope), canonical(node.conditions))


def verify_derivation(context: ContextBundle, task: TaskSpec, premises: PremiseSet, plan: DerivationPlan,
                      *, profile: Any, catalog: OperationCatalog=DEFAULT_OPERATION_CATALOG,
                      verifier_registry=None, count_definitions=None,
                      what_if: Mapping[str, Mapping[str, Any]] | None = None) -> VerificationReceipt:
    """No semantic comparison to original_claim. Formal inputs are untrusted and rechecked.

    what_if replaces checked data with other values, to see whether the answer depends on them. It never supports a result.
    """
    start=time.monotonic();issues=[];registry=profile.effective_unit_registry();docs=documents(context)
    def bad(code,message,owner='planning',**details):
        return problem(code,message,stage='verification',detected_by='verification_core',repair_owner=owner,**details)
    if not task.depends_on(context) or not premises.depends_on(context) or not premises.depends_on(task) or not plan.depends_on(task) or not plan.depends_on(premises):
        issues.append(bad('STALE_ARTIFACT_DEPENDENCY','Input artifact parent hashes do not match','orchestration'))
    # Do not trust stored admitted values or a model's assertion of successful grounding.
    records={};source_issues={}
    for raw in premises.payload.get('proposed',[]):
        try:
            rec=bind_premise(raw,docs,registry)
            if rec['claim_id'] in records:raise ValueError('DUPLICATE_PREMISE_ID')
            records[rec['claim_id']]=rec
        except (ValueError,TypeError,KeyError) as exc:
            pid=str(raw.get('claim_id') or '') if isinstance(raw,dict) else ''
            source_issues[pid]=bad(str(exc),'Source binding failed','premises',claim_id=pid)
    for pid, rec in records.items():
        rule_ref = rec.get('default_rule_id')
        if rule_ref is not None:
            target_rule = records.get(rule_ref)
            if (target_rule is None or target_rule.get('kind') != 'quote'
                    or not str((target_rule.get('evidence') or {}).get('quote') or '').strip()):
                source_issues[pid] = bad(
                    'INVALID_DEFAULT_RULE_REFERENCE',
                    'default_rule_id must reference an admitted quote premise in the source',
                    'premises',
                    claim_id=pid,
                    default_rule_id=rule_ref,
                )
    if canonical(list(records.values()))!=canonical(premises.payload.get('admitted',[])):
        issues.append(bad('PREMISE_ARTIFACT_MISMATCH','Stored premise values do not match independent source checks','premises'))
    records.update(what_if or {})
    measurements = measurement_groups(records,registry)
    for check in measurements:
        if check['relation'] in ('unresolved','inconsistent'):
            issues.append(bad('MEASUREMENT_GROUP_CONFLICT','Review the grouped readings, precision and cited units.',
                              'premises',measurement=check))
    if source_issues:
        issues.append(bad('REJECTED_SOURCE_PREMISES','Repair rejected premises even if omitted from operands.',
                          'premises',claim_ids=sorted(source_issues),
                          required_change='Preserve branch selectors. Use verbatim values or mark semantic mappings interpreted.'))
    proposed,op_defects=parse_proposed_operations(plan.payload.get('proposed_operations'),core_catalog=catalog,registry=registry)
    for d in op_defects:
        extra={}
        if d['code']=='PROPOSED_OPERATION_SHADOWS_EXISTING':
            extra['required_change']='Set proposed_operations to [] (never redefine catalog operations); keep your admitted premises and call the existing catalog operation directly in plans[].steps[].'
        issues.append(bad(d['code'],d['message'],**extra))
    opmap={o.name:o for o in proposed}
    active=catalog.extend(proposed_operation_specs([o for o in proposed if o.grade=='C']))
    results=[]
    goal_plans={p['goal_id']:p for p in plan.payload['goals']}
    for goal in task.payload['goals']:
        row=dict(goal_id=goal['goal_id'],target=goal,derivation_status='not_run',formal_comparison='not_evaluated',
                 conclusion=None,verified_steps=[],issues=list(issues),missing_premises=[],assumptions=[],
                 formal_validity_scope='Conditional on the stated premises and declared operation meanings',
                 semantic_responsibility='model',semantic_review='not_assessed',reliability=None)
        gp=goal_plans.get(goal['goal_id'])
        if issues:
            row['derivation_status']='invalid';results.append(row);continue
        try:
            proof = backward_slice(gp or {}, records)
            row['proof'] = proof
            proof['hypotheses'] = goal.get('conditions', [])
            proof['declared_assumptions'] = plan.payload.get('assumptions', [])
            proof['rule_interpretation'] = 'model_proposed'
            proof['forward_steps'] = []
            proof['applicability_checks'] = []
            proof['source_completeness'] = {s['document']['document_id']:s['metadata']['completeness']
                                            for s in context.payload['sources']}
            needed = set(proof['operand_leaves'] + proof['rule_leaves'] + proof['applicability_leaves'])
            relevant = [issue for pid, issue in source_issues.items() if pid in needed]
            if relevant:
                row.update(derivation_status='invalid', issues=relevant)
                results.append(row)
                continue
            if proof['root'] is not None and proof['disconnected_steps']:
                row['issues'].append(bad('DISCONNECTED_PROOF', 'Remove steps outside the goal dependency graph',
                                         step_ids=proof['disconnected_steps']))
                row['derivation_status']='invalid'
                results.append(row)
                continue
        except (ValueError,TypeError,KeyError) as exc:
            row.update(derivation_status='invalid', issues=[bad('INVALID_PROOF_GRAPH', str(exc))])
            results.append(row)
            continue
        if gp is None or gp.get('conclusion_id') is None:
            missing=(gp or {}).get('missing_premises',[])
            if not missing:
                row.update(derivation_status='invalid',issues=[bad('MISSING_GOAL_JUSTIFICATION',
                    'Supply the goal derivation or identify the specific missing evidence in missing_premises.',
                    goal_id=goal['goal_id'])])
            else:
                row.update(derivation_status='incomplete',formal_comparison='undetermined',missing_premises=missing)
            results.append(row);continue
        row['missing_premises']=gp.get('missing_premises',[])
        try:
            if (context.payload.get('continuity') or {}).get('response_kind')=='question':
                row['requested_kind']=context.payload['continuity']['objective']['value_type']
            _execute_goal(row,gp,goal,records,profile,active,opmap,docs,context.payload.get('as_of'),verifier_registry,count_definitions or {})
        except (ValueError,TypeError,KeyError,IndexError,ArithmeticError) as exc:
            row['issues'].append(bad('INVALID_STRUCTURED_PLAN',str(exc)))
            row.update(derivation_status='invalid',formal_comparison='not_evaluated')
        results.append(row)
    for row in results:
        row['proof_verdict'] = proof_verdict(row)
        undone = _undone_scale(row, records, opmap)
        if undone:
            row['undone_scale'] = undone
        if row['target']['predicate'].startswith('present:') and row['derivation_status']!='valid':
            row['availability'] = dict(status='unresolved' if row['proof_verdict']=='undetermined' else 'unverified',
                                       requested_unit=row['target'].get('requested_unit'))
        if 'proof' in row:
            row['proof']['forward_steps'] = [s['step_id'] for s in row['verified_steps']]
            row['proof']['open_obligations'] = row['missing_premises']
        row['confidence_interval'] = goal_confidence_interval(row)
    statuses={r['derivation_status'] for r in results}
    if statuses=={'valid'} and results:
        used_leaves={pid for r in results for pid in ((r.get('proof') or {}).get('operand_leaves') or [])+((r.get('proof') or {}).get('applicability_leaves') or [])}
        used_sem={records[pid].get('semantic_id') for pid in used_leaves if pid in records and records[pid].get('semantic_id')}
        used_spans={(records[pid]['evidence'].get('document_id'),records[pid]['evidence'].get('start'),records[pid]['evidence'].get('end'))
                    for pid in used_leaves if pid in records and isinstance(records[pid].get('evidence'),dict)
                    and records[pid]['evidence'].get('start') is not None}
        orphan_ids=[]
        for pid, rec in records.items():
            if rec.get('kind') not in ('literal','interpreted') or not rec.get('semantic_id'):
                continue
            if pid in used_leaves or rec['semantic_id'] in used_sem:
                continue
            ev=rec.get('evidence') if isinstance(rec.get('evidence'),dict) else {}
            if (ev.get('document_id'),ev.get('start'),ev.get('end')) in used_spans:
                continue
            orphan_ids.append(pid)
        if orphan_ids:
            orphan_issue=bad(
                'UNUSED_SOURCE_OBSERVATION',
                'Extracted source observation(s) are not connected to any step operand or applicability selector.',
                'planning',
                claim_ids=sorted(orphan_ids),
                required_change='Connect every extracted selector observation (such as category or sex) to step.applicability on the branch steps that depend on it, or remove unused observations that do not participate in the derivation.',
            )
            issues.append(orphan_issue)
            for row in results:
                row['issues'].append(orphan_issue)
                row['derivation_status']='invalid'
                row['proof_verdict']=proof_verdict(row)
                row['confidence_interval']=goal_confidence_interval(row)
            statuses={r['derivation_status'] for r in results}
    if statuses=={'valid'} and results and context.payload.get('continuity'):
        from .equivalence import atom as _op_atom, fixed_scales as _fixed_scales, scale_step as _scale_step
        registry = profile.effective_unit_registry()
        rules_by_name = {op['name']: op for op in (plan.payload.get('proposed_operations') or [])}
        dup_any = False
        for row in results:
            op_leaves = (row.get('proof') or {}).get('operand_leaves') or []
            if len(op_leaves) < 2:
                continue
            try:
                candidates = _fixed_scales(row, records, registry)
                fixed = {
                    pid for pid in candidates
                    if all(_scale_step(s, candidates, records, rules_by_name, registry)
                           for s in row.get('verified_steps', []) if pid in s.get('premises', []))
                }
            except (ValueError, KeyError, ArithmeticError):
                fixed = set()
            by_atom: dict[str, list[str]] = {}
            for pid in op_leaves:
                if pid not in records or pid in fixed:
                    continue
                try:
                    key = _op_atom(records[pid], registry)
                except (ValueError, KeyError):
                    continue
                by_atom.setdefault(key, []).append(pid)
            dup_ids = sorted(pid for group in by_atom.values() if len(group) > 1 for pid in group)
            if dup_ids:
                dup_issue = bad(
                    'DUPLICATE_OPERAND_IDENTITY',
                    'Distinct operand facts in the same goal collide on the same (concept, entity, dimension) identity.',
                    'planning',
                    claim_ids=dup_ids,
                    required_change='Give each distinct item, substance, or component its own specific concept (or entity) so no two distinct operands share the same (concept, entity, dimension), and keep each observation bound to its own exact source span.',
                )
                issues.append(dup_issue)
                row['issues'].append(dup_issue)
                row['derivation_status'] = 'invalid'
                row['proof_verdict'] = proof_verdict(row)
                row['confidence_interval'] = goal_confidence_interval(row)
                dup_any = True
        if dup_any:
            statuses={r['derivation_status'] for r in results}
    ci, empirical_ci, calibrated_prob, cal_status = compute_verification_confidence(
        results,
        claim_coverage=task.payload.get('claim_coverage'),
        calibration=getattr(profile, 'calibration', None),
    )
    aggregate='invalid' if 'invalid' in statuses else 'incomplete' if statuses!={'valid'} else 'valid'
    payload=dict(derivation_status=aggregate,goals=results,issues=issues,measurement_groups=measurements,
                 evidence_checks=list(records.values()),source_issues=list(source_issues.values()),proposed_operations=[o.describe() for o in proposed],
                 declared_goal_count=len(results),goals_with_conclusion=sum(r['conclusion'] is not None for r in results),
                 semantic_coverage='not_assessed',semantic_correctness_probability=None,
                 confidence_interval=ci,
                 empirical_confidence_interval=empirical_ci,
                 calibrated_correctness_probability=calibrated_prob,calibration_status=cal_status,
                 catalog_id=catalog.catalog_id,catalog_version=catalog.version,catalog_fingerprint=catalog.fingerprint(),
                 verifier_latency_ms=round((time.monotonic()-start)*1000,3),
                 guarantee='Execution and source checks for structured goals, not semantic equivalence to the original request')
    return VerificationReceipt.create(payload,producer=dict(component='verification',version=CORE_VERSION),parents=[context,task,premises,plan])


def _execute_goal(row,gp,goal,records,profile,catalog,proposed,docs,as_of,verifier_registry,count_defs):
    def bad(code,message,repair_owner='planning',**details):
        row['issues'].append(problem(code,message,stage='verification',detected_by='verification_core',repair_owner=repair_owner,**details))
    registry=profile.effective_unit_registry()
    if goal.get('unit') is not None:
        try:registry.lookup(goal['unit'])
        except ValueError:
            bad('UNKNOWN_TARGET_UNIT',str(goal['unit']))
            row['derivation_status']='invalid';return
    ordered,errors=_topological_steps(gp.get('steps',[]),set(records))
    ids=[s.get('step_id') for s in ordered]
    if errors or None in ids or len(ids)!=len(set(ids)):
        bad('INVALID_GRAPH','; '.join(errors) or 'Missing or duplicate step IDs')
        row['derivation_status']='invalid';return
    nodes={};sem={};grades={};graph_steps=[]
    for pid,r in records.items():
        md={'premise_kind':r['kind'],'event':r['event'],'direction':r['direction'],'anchor_reference':r['anchor_reference']}
        if r.get('semantic_id'):
            md['semantic_id'] = r['semantic_id']
        if r.get('boolean_basis') is not None:
            md['boolean_basis'] = r['boolean_basis']
        if r['diff']:md['diff']=r['diff']
        ev_tuple = (EvidenceRef(**r['evidence']),) if r['evidence'].get('quote') else ()
        nodes[pid]=ClaimNode(pid,subject=r['entity'],predicate=r['predicate'],value=r['value'],unit=r['unit'],
                            polarity=r['polarity'],text=r['evidence']['quote'],evidence=ev_tuple,
                            conditions=tuple(r['conditions']),scope=r['scope'],metadata=md,
                            condition_status='conditional' if r['conditions'] else 'unconditional')
        sem[pid]=r['revision_mode'];grades[pid]=r['grade']
    for st in ordered:
        sid=st['step_id'];op=str(st.get('operation') or '');spec=catalog.get(op)
        if spec is not None and spec.name in proposed:
            op=spec.name
        refs=st.get('rule_sources',[])
        st_params = st.get('parameters') or {}
        needs_rule_citation = (op in proposed and proposed[op].grade=='C') or (
            op == 'unit_conversion' and (st_params.get('scale') is not None or st_params.get('offset') is not None)
        )
        if (needs_rule_citation and not refs) or any(
                ref in st.get('premises',[]) or ref not in records or records[ref]['kind']!='quote' or records[ref]['polarity']!=1
                or records[ref]['conditions'] or records[ref]['scope']
                or not records[ref]['evidence']['quote'].strip() for ref in refs):
            bad('INVALID_RULE_SOURCES','An expression needs independent, unconditional source citations.',
                step_id=sid, field='rule_sources',
                required_change='Cite the source rule with kind=quote and put its claim_id in step.rule_sources, separate from operands. Use a full plan for new IDs. If unavailable, declare the missing rule.')
            row['derivation_status']='invalid'
            return
        checks = st.get('applicability', [])
        if (op in proposed and 'applicability' not in st) or (checks and not refs):
            bad('MISSING_APPLICABILITY_DECLARATION','Declare branch selectors and their rule citation.',
                step_id=sid, field='applicability', required_change='Supply fact_id/operator/value/unit checks and cite the rule. Use [] only if unconditional or tested inside the expression.')
            row['derivation_status']='invalid'
            return
        for index, condition in enumerate(checks):
            try:
                checked=check_condition(condition, records, registry)
                row['proof']['applicability_checks'].append(dict(step_id=sid, **checked))
                if not checked['passed']:
                    raise ValueError('Source fact does not satisfy this rule selector')
            except ValueError as exc:
                bad('INVALID_RULE_CONDITION',str(exc),step_id=sid,field=f'applicability[{index}]',
                    required_change='Check the cited selector, comparison, and branch. Use a missing premise for absent evidence.')
                row['derivation_status']='invalid'
                return
        if op in proposed and proposed[op].grade=='D':
            row['missing_premises'].append(dict(role='unexecuted_model_assertion',description=f'{sid}: model assertion without executable definition'))
            row.update(derivation_status='incomplete',formal_comparison='undetermined');return
        if spec is None:
            bad('UNKNOWN_OPERATION',op,step_id=sid);row['derivation_status']='invalid';return
        pids=st.get('premises',[]);pn=tuple(nodes[p] for p in pids);params=dict(st.get('parameters') or {})
        if not pn:raise ValueError('A derivation step requires at least one premise')
        if any(str(k).startswith('__') for k in params):raise ValueError('Reserved operation parameter')
        if st.get('rule_id'):params['rule_id']=st['rule_id']
        if st.get('rule_version'):params['rule_version']=st['rule_version']
        if spec.name=='rule_application':
            rule=profile.declared_rules.get(str(params.get('rule_id')))
            if rule is None or (params.get('rule_version') and params['rule_version']!=rule.version):
                raise ValueError('UNDECLARED_RULE_OR_VERSION')
        definition=None
        if spec.name=='count_lines' and params.get('definition'):
            definition=count_defs.get(str(params['definition']))
            if definition is None:raise ValueError('UNDECLARED_COUNT_DEFINITION')
            if params.get('contains') is not None and params['contains']!=definition.contains:
                raise ValueError('COUNT_DEFINITION_FILTER_OVERRIDDEN')
            params.update(contains=definition.contains,definition_version=definition.version)
            if definition.line_prefix:params['line_prefix']=definition.line_prefix
        out=catalog.execute(op,pn,params,profile)
        if not out.ok:
            extra=dict(step_id=sid,details=out.details)
            if out.error_code=='MISSING_TARGET_UNIT':
                extra['required_change']='Set parameters.target_unit to a named compatible unit. For a scalar magnitude divide by one quantity of the desired unit instead. Preserve the source unit.'
            elif out.error_code=='UNDECLARED_COMPOUND_UNIT':
                extra['required_change']='Use unit_conversion for conversions. For a compound formula declare an expression with its explicit output_unit.'
            elif str(out.error_code)=='ARITHMETIC_INCOMPATIBLE_UNIT_DIMENSIONS':
                extra['required_change']=(
                    'Operands have incompatible unit dimensions. If the sources genuinely use incommensurable units '
                    '(e.g., calendar_days vs business_days) without a declared conversion policy, keep your admitted '
                    'premises unchanged, set conclusion_id=null and steps=[], and declare the missing conversion rule '
                    'in missing_premises.'
                )
            elif str(out.error_code) in {
                'ADDITION_REQUIRES_AT_LEAST_TWO_OPERANDS',
                'SUBTRACTION_REQUIRES_AT_LEAST_TWO_OPERANDS',
                'MULTIPLICATION_REQUIRES_AT_LEAST_TWO_OPERANDS',
                'DIVISION_REQUIRES_TWO_OPERANDS',
            }:
                extra['required_change']=(
                    'Core arithmetic operations (add, sub, mul, div) require 2+ premise IDs in step.premises with parameters={}. '
                    'Never pass numeric constants inside step.parameters (such as factor_1, term_1, or subtrahend); either extract '
                    'each source constant as a literal premise or define a proposed_operation whose expression uses ONLY '
                    '{"input":"<name>"}, {"const":<number>}, and {"op":"<primitive>","args":[...]}.'
                )
            elif str(out.error_code).startswith(('PROPOSED_EXPRESSION_UNIT_MISMATCH','PROPOSED_OPERATION_INPUT_UNIT_MISMATCH')):
                extra['required_change']=(
                    'Repair the indicated expression in proposed_operations. Keep all grounded premise units. '
                    'For an additive constant supply {"const":7,"unit":"m"} using the appropriate value and unit. '
                    'For a scalar magnitude divide by {"const":1,"unit":"m"} in the required dimension. '
                    'Convert between compatible units before adding. Never relabel a scalar with output_unit.'
                )
            bad(str(out.error_code),f'Cannot execute {op}',**extra)
            row['derivation_status']='incomplete' if out.error_kind=='missing_input' else 'invalid'
            row['formal_comparison']='undetermined' if out.error_kind=='missing_input' else 'not_evaluated';return
        declared_type=spec.output_type
        actual_type=_value_kind(out.value)
        expected_types={'number':{'number'},'number_or_quantity':{'number'},'quantity':{'number'},
                        'integer':{'number'},'boolean':{'boolean'},'weekday':{'weekday'},'date':{'date'},
                        'string':{'text','weekday','date'},'text':{'text','weekday','date'}}
        if declared_type in expected_types and actual_type not in expected_types[declared_type]:
            bad('OPERATION_OUTPUT_TYPE_MISMATCH',f'{spec.name} declares {declared_type} but returns {actual_type}',step_id=sid)
            row['derivation_status']='invalid';return
        if op in proposed and declared_type not in {*expected_types,'any','object','array'}:
            bad('UNSUPPORTED_PROPOSED_OUTPUT_TYPE',declared_type,step_id=sid)
            row['derivation_status']='invalid';return
        output=dict(st.get('output') or {})
        inherit_goal = (op in proposed and st['conclusion_id']==gp.get('conclusion_id')
                        and not goal.get('conditions') and not goal.get('scope') and goal['revision']=='source'
                        and not any(p.conditions for p in pn))
        if st.get('output') is None and (inherit_goal or spec.name in {'add','sub','mul','div','unit_conversion','date_offset','temporal_duration','temporal_age','weekday_shift'}):
            # The model's conclusion edge supplies semantics, never the asserted value.
            if any(p.scope for p in pn) or any(sem[p]!='source' for p in pids):
                raise ValueError('QUALIFIED_INPUT_REQUIRES_EXPLICIT_OUTPUT')
            final=st['conclusion_id']==gp.get('conclusion_id')
            output=dict(subject=goal['subject'] if final else st['conclusion_id'],
                        predicate=goal['predicate'] if final else spec.name,
                        conditions=[c for p in pn for c in p.conditions],revision='source',scope={})
        if spec.name=='identity':
            source=pn[0]
            if output.get('revision',sem[pids[0]])!=sem[pids[0]]:
                raise ValueError('IDENTITY_CHANGES_REVISION')
            expected=dict(subject=source.subject,predicate=source.predicate,scope=source.scope,conditions=list(source.conditions))
            if any(k in output and canonical(output[k])!=canonical(v) for k,v in expected.items()):
                bad('IDENTITY_CHANGES_PROPOSITION',
                    'identity preserves the input subject, predicate, scope and conditions; it cannot rename a proposition to establish a different goal.',
                    step_id=sid,source_proposition=expected,declared_output=output,
                    required_change='Preserve the input proposition exactly. If no executable derivation establishes the goal, '
                                    'set conclusion_id=null and declare the missing evidence or rule in missing_premises, '
                                    'instead of renaming the predicate. Keep the frozen task unchanged.')
                row['derivation_status']='invalid';return
            output={**output,**expected,'revision':sem[pids[0]]}
        elif spec.name=='count_lines':
            # The measured proposition is fixed by the core: subject of the cited source, the
            # declared definition's predicate (or line_count), and every qualifier of what was
            # actually counted (partial range, model-chosen filter) recorded in its scope, so a
            # partial or filtered count can never be compared as if it were the whole subject.
            measured_predicate=definition.output_predicate if definition is not None else 'line_count'
            measured_scope=_count_scope(out.details,pn[0],definition,docs)
            if output.get('predicate',measured_predicate)!=measured_predicate or output.get('subject',pn[0].subject)!=pn[0].subject:
                bad('COUNT_CHANGES_MEASUREMENT',f'count_lines measures {measured_predicate} of its cited subject',step_id=sid)
                row['derivation_status']='invalid';return
            if 'scope' in output and canonical(output['scope'])!=canonical(measured_scope):
                bad('COUNT_SCOPE_NOT_MEASURED','The declared output scope differs from what count_lines actually measured',
                    step_id=sid,measured_scope=measured_scope,declared_scope=output['scope'])
                row['derivation_status']='invalid';return
            output={**output,'predicate':measured_predicate,'subject':pn[0].subject,'scope':measured_scope}
            if out.details.get('truncated') or out.details.get('convention_sensitive'):
                row['missing_premises'].append(dict(role='count_scope_or_convention',description='Source is truncated or newline convention is ambiguous'))
        if spec.name == 'is_present':
            try:
                literal = records.get(pids[0], {})
                signature = presence_signature(literal)
                check_observation(goal, literal)
                if same_property(goal, literal) and goal['predicate'].startswith('present:'):
                    signature['predicate'] = goal['predicate']
                if (st['conclusion_id'] != gp.get('conclusion_id')
                        or type(goal['value']) is not bool or goal['polarity'] != 1
                        or goal.get('unit') is not None
                        or any(goal.get(k) != val or output.get(k, val) != val
                               for k, val in signature.items())):
                    raise ValueError('Presence must be the final positive field proposition')
                if params.get('source_equality') is True:
                    if len(refs)!=1 or not same_property(goal,literal):
                        raise ValueError('A contextual scale needs one quote and a scoped concept')
                    row['availability'] = contextual_witness(literal,goal.get('requested_unit'),records[refs[0]],registry)
                    row['assumptions'].append('model_interpreted_scale_applicability')
                else:
                    row['availability'] = measurement_witness(literal, goal.get('requested_unit'), registry)
                if literal.get('semantic_id'):
                    row['availability']['semantic_id'] = literal['semantic_id']
                output = signature
            except ValueError as exc:
                bad('INVALID_PRESENCE_SIGNATURE', str(exc), step_id=sid, field='output',
                    required_change='For a presence goal, declare the same concept, entity and event on the cited literal and goal. Set witness to the literal name, steps=[], unit=null and requested_unit to the desired measurement unit. For distinct dimensions use conversion_rule naming an applicable quote of a single explicit quantity equality. Otherwise leave the missing rule open.')
                row['derivation_status']='invalid'
                return
        elif str(output.get('predicate','')).startswith('present:'):
            bad('RESERVED_PRESENCE_PREDICATE','Only is_present may establish a present: field',step_id=sid)
            row['derivation_status']='invalid'
            return
        if not output.get('subject') or not output.get('predicate'):
            bad('MISSING_STEP_PROPOSITION','Missing subject or predicate on step.output',step_id=sid,
                field='output',required_change='Replace this step with a complete output object including subject, predicate, revision, scope and conditions. Leave operation.output_type unchanged.',
                goal_signature={k:goal[k] for k in ('subject','predicate','revision','scope','conditions')})
            row['derivation_status']='invalid'
            return
        inherited={canonical(c) for p in pn for c in p.conditions}
        conditions=_norm_conditions(output.get('conditions',[]))
        if not inherited <= {canonical(c) for c in conditions}:raise ValueError('DROPPED_REQUIRED_CONDITION')
        cid=st['conclusion_id']
        metadata = {k:out.details[k] for k in ('exact_ratio',) if k in out.details}
        if cid==gp.get('conclusion_id') and goal.get('semantic_id'):
            metadata['semantic_id'] = goal['semantic_id']
        elif spec.name=='identity' and pn[0].metadata.get('semantic_id'):
            metadata['semantic_id'] = pn[0].metadata['semantic_id']
        nodes[cid]=ClaimNode(cid,kind='derivation',subject=output['subject'],predicate=output['predicate'],
                             metadata=metadata,
                             value=out.value,unit=out.unit,polarity=pn[0].polarity if spec.name=='identity' else 1,
                             text=f'{spec.name}({",".join(pids)}) = {out.value}',conditions=tuple(conditions),
                             condition_status='conditional' if conditions else 'unconditional',scope=output.get('scope',{}),
                             assumptions=tuple(out.assumptions)+tuple(st.get('assumptions',[])))
        sem[cid]=output.get('revision',goal['revision'])
        grade='B' if definition is not None else step_grade(spec.name,proposed)
        if (op in proposed and out.details.get('unit_interpreted')) or (spec.name=='is_present' and params.get('source_equality') is True):
            grade='E'
        grades[cid]=weakest([grade,*[grades[p] for p in pids],*[grades[c['fact_id']] for c in checks]])
        ob=VerificationObligation(f'{sid}::{spec.family}',spec.family,description=f'Check {spec.name}',parameters=params)
        expr_ops = _collect_expr_ops(proposed[op].expression) if (op in proposed and proposed[op].expression is not None) else ()
        graph_steps.append(InferenceStep(sid,tuple(pids),cid,spec.name,rule_id=st.get('rule_id'),
                                         rule_version=st.get('rule_version'),parameters=params,obligations=(ob,),
                                         assumptions=nodes[cid].assumptions,rule_sources=tuple(refs),
                                         expression_ops=expr_ops))
        row['verified_steps'].append(dict(step_id=sid,operation=spec.name,operation_version=spec.version,premises=pids,rule_sources=refs,applicability=checks,
                                          conclusion_id=cid,recomputed_value=out.value,recomputed_unit=out.unit,
                                          details=out.details,output={**output,'revision':sem[cid]},grade=grades[cid],
                                          semantic_mapping='preserved' if spec.name=='identity' else 'source_measurement' if spec.name in {'count_lines','is_present'} else 'model_proposed',
                                          model_proposed_value=st.get('proposed_value'),
                                          model_disagreed=st.get('proposed_value') is not None and not _values_match(out.value,out.unit,st['proposed_value'],st.get('proposed_unit'),profile.effective_unit_registry())))
        row['assumptions'].extend(nodes[cid].assumptions)
    cid=str(gp['conclusion_id'])
    if cid not in nodes:raise ValueError('MISSING_CONCLUSION')
    conc=nodes[cid]
    if str(conc.predicate).startswith('present:') and cid in records:
        bad('RESERVED_PRESENCE_PREDICATE','Direct premises cannot assert a presence verdict')
        row['derivation_status']='invalid'
        return
    row['conclusion']=dict(claim_id=cid,subject=conc.subject,predicate=conc.predicate,value=conc.value,unit=conc.unit,
                           scope=conc.scope,conditions=list(conc.conditions),polarity=conc.polarity,revision=sem[cid])
    if goal.get('semantic_id'):
        row['conclusion'].update({k:goal[k] for k in ('concept','event','semantic_id')})
    # A direct reference or a single conversion must preserve the observation.
    if len(ordered)==1 and spec.name in ('identity','unit_conversion') and len(pids)==1:
        literal = records.get(pids[0], {})
        if literal.get('kind') in ('literal','interpreted'):
            check_observation(goal, literal)
            if not same_role(goal, literal):
                raise ValueError('Presence and field value are distinct obligations')
            if same_property(goal, literal) and spec.name=='identity' and conc.predicate != goal['predicate']:
                row['assumptions'].append('model_declared_property_equivalence')
                row['conclusion']['source_predicate'] = conc.predicate
                row['conclusion']['predicate'] = goal['predicate']
    actual = _signature(conc, row['conclusion']['predicate'])
    if actual!=(goal['subject'],goal['predicate'],canonical(goal['scope']),canonical(_norm_conditions(goal['conditions']))) or not _revision_ok(sem[cid],goal['revision']):
        mismatched_fields={}
        if conc.subject!=goal['subject']:
            mismatched_fields['subject']=dict(expected_goal=goal['subject'],computed_output=conc.subject)
        if conc.predicate!=goal['predicate']:
            mismatched_fields['predicate']=dict(expected_goal=goal['predicate'],computed_output=conc.predicate)
        if not _revision_ok(sem[cid],goal['revision']):
            mismatched_fields['revision']=dict(expected_goal=goal['revision'],computed_output=sem[cid])
        if canonical(conc.scope)!=canonical(goal['scope']):
            mismatched_fields['scope']=dict(expected_goal=goal['scope'],computed_output=conc.scope)
        norm_goal_conds=_norm_conditions(goal['conditions'])
        if canonical(list(conc.conditions))!=canonical(norm_goal_conds):
            mismatched_fields['conditions']=dict(expected_goal=norm_goal_conds,computed_output=list(conc.conditions))
        bad('FORMAL_TARGET_MISMATCH',
            f"The computed proposition differs from goal on: {', '.join(mismatched_fields)}",
            mismatched_fields=mismatched_fields,
            required_change='Align the final step output fields with the goal signature, or set reinterpretation=true to revise the goal')
        row['derivation_status']='invalid';return
    # Revision compatibility is checked from actual source diff sides, not model labels.
    proof=row['proof']
    leaves=set(proof['operand_leaves'] + proof['rule_leaves'] + proof['applicability_leaves'])
    visited=leaves | {edge['conclusion_id'] for edge in proof['backward_edges']}
    row['assumptions'].extend(f'unit_inferred_by_model:{pid}:{records[pid]["unit"]}'
                              for pid in sorted(leaves) if records[pid].get('unit_provenance')=='inferred')
    row['assumptions'].extend(f'unit_shared_by_model:{pid}:{records[pid]["unit"]}'
                              for pid in sorted(leaves) if records[pid].get('unit_provenance')=='shared')
    row['assumptions'].extend(f'unit_quoted_by_model:{pid}:{records[pid]["unit"]}'
                              for pid in sorted(leaves) if records[pid].get('unit_provenance')=='quoted')
    diff_sides=[set((records[p].get('diff_binding') or {}).get('sides',[])) for p in leaves if records[p].get('diff_binding')]
    mode=goal['revision']
    if mode in ('head','added','change') and diff_sides:
        if mode in ('head','added') and any(s=={'-'} for s in diff_sides):
            bad('BASE_ONLY_EVIDENCE_FOR_HEAD','A dependency is supported only by removed lines')
        if mode=='added' and not any('+' in s for s in diff_sides):
            bad('NO_ADDED_LINE_EVIDENCE','The target requires added lines')
        if mode=='change' and not any(s & {'+','-'} for s in diff_sides):
            bad('NO_CHANGED_LINE_EVIDENCE','The target concerns change but dependencies are unchanged context')
        if row['issues']:
            row['derivation_status']='invalid';return
    if _value_kind(conc.value)=='number' and ((conc.unit is None)!=(goal['unit'] is None)):
        bad('MISSING_COMPARISON_UNIT',
            'Both numeric quantities must declare compatible units, or both must be dimensionless',
            computed_unit=conc.unit,
            goal_unit=goal['unit'],
            required_change='Declare compatible units on conclusion and goal. Copy missing goal.unit verbatim from original_quote. If the claim gives a bare number, give goal.unit the unit of the source and goal.scale_factor with the scale_quote of the source. For a changed interpretation return full goals with reinterpretation=true.')
        row['derivation_status']='invalid';return
    def _node_has_annual_rate(node_id: str) -> bool:
        if node_id in records:
            u = records[node_id].get('unit')
        elif node_id in nodes:
            u = nodes[node_id].unit
        else:
            return False
        if not u:
            return False
        if str(u).endswith(('_per_annum', '_per_year', '/year')):
            return True
        try:
            return registry.lookup(str(u)).dimension.startswith('annual_rate')
        except Exception:
            return False

    has_annual_rate_input = any(_node_has_annual_rate(nid) for nid in visited)
    if conc.unit is not None and goal['unit'] is not None:
        conc_u=registry.lookup(conc.unit)
        goal_u=registry.lookup(goal['unit'])
        if conc_u.dimension!=goal_u.dimension:
            if _rate_spread_dimensions_compatible(conc_u.dimension,goal_u.dimension):
                if 'annual_rate_spread_unit_assumed' not in row['assumptions']:
                    row['assumptions'].append('annual_rate_spread_unit_assumed')
            elif _annualized_currency_dimensions_compatible(
                conc_u.dimension,
                goal_u.dimension,
                has_annual_rate_input=has_annual_rate_input,
            ):
                if 'annual_period_currency_unit_assumed' not in row['assumptions']:
                    row['assumptions'].append('annual_period_currency_unit_assumed')
            elif (conc_u.dimension.startswith('currency:') and goal_u.dimension.startswith('currency:')
                    and not goal.get('unit_supposed')):
                # The answer states its currency and the sources give another one. No repair of the plan changes that.
                row['different_currency'] = True
            else:
                bad('INCOMPATIBLE_TARGET_DIMENSIONS',
                    f"Computed unit '{conc_u.name}' (dimension '{conc_u.dimension}') is incompatible with goal unit '{goal_u.name}' (dimension '{goal_u.dimension}'); a dimension mismatch is not a refutation",
                    repair_owner='interpretation',
                    computed_unit=conc_u.name,
                    computed_dimension=conc_u.dimension,
                    goal_unit=goal_u.name,
                    goal_dimension=goal_u.dimension,
                    required_change=(
                        'If goal.unit has the wrong dimension (e.g., percent instead of percentage_point for a '
                        'difference between percentages), set reinterpretation=true and emit a full corrected task; '
                        'if the claim wording is genuinely ambiguous between absolute percentage points and relative '
                        'percent change, keep your admitted premises, set conclusion_id=null and steps=[], and explain '
                        'the ambiguity in missing_premises.'
                    ))
                row['derivation_status']='invalid';return
    # Run existing v4 mandatory formal obligations with semantic calls disabled.
    if graph_steps:
        graph=JustificationGraph(nodes,tuple(graph_steps),cid)
        assessment=evaluate_response(graph,evidence=docs,domain_profile=profile,
                                     verifier_registry=_formal_registry(verifier_registry,catalog),
                                     budget=VerificationBudget(max_semantic_calls=0),as_of=as_of)
        row['graph']=graph.to_dict() if hasattr(graph,'to_dict') else graph.canonical_payload()
        row['formal_checks']=assessment.to_summary_dict()
        row['assumptions'].extend(assessment.assumptions)
        # A deferred mandatory check must never disappear merely because it did
        # not produce a completed VerifierResult (e.g. graph resource limits).
        if assessment.pending_obligations or assessment.critical_unverified_steps:
            row['missing_premises'].append(dict(
                role='pending_formal_obligations',
                description='Mandatory checks are pending or critical steps remain unverified',
                obligations=list(assessment.pending_obligations),
                critical_steps=list(assessment.critical_unverified_steps)))
        failures=[c for c in assessment.completed_checks if c.status=='refuted']
        unknown=[c for c in assessment.completed_checks if c.status=='unknown']
        if failures:
            for c in failures:
                extra=dict(step_id=c.step_id,obligation_id=c.obligation_id)
                if isinstance(c.evidence,Mapping) and c.evidence:
                    extra['evidence']=dict(c.evidence)
                if 'TRUNCATED_CLAUSE_CONTEXT' in c.reasons:
                    extra['field']='evidence.quote'
                    extra['required_change']='Expand evidence.quote for this premise to the full enclosing sentence in the source document (from sentence start to terminal punctuation) so no leading/trailing condition or negation is dropped.'
                bad('FORMAL_OBLIGATION_REFUTED',';'.join(c.reasons),**extra)
            row['derivation_status']='invalid';return
        if unknown:
            row['missing_premises'].extend(dict(role='formal_obligation',description=';'.join(c.reasons)) for c in unknown)
    reliability = dict(grade=grades[cid],meaning='Weakest execution/source dependency; not semantic correctness',
                       semantic_mapping_responsibility='model')
    if grades[cid] == 'E':
        reliability['grade_e_reasons'] = classify_grade_e_reasons(
            conclusion_id=cid, records=records, verified_steps=row['verified_steps'],
        )
    row['reliability'] = reliability
    if row['missing_premises']:
        row.update(derivation_status='incomplete',formal_comparison='undetermined');return
    if row.get('requested_kind') and goal['value'] is None:
        if _value_kind(conc.value)!=row['requested_kind'] or conc.polarity!=goal['polarity']:
            bad('INCOMPARABLE_TARGET_VALUE','Derive the requested type and polarity')
            row['derivation_status']='invalid'
            return
        if row['requested_kind']=='number':
            value=rational(node_value(conc))
            if conc.unit and goal['unit']:
                a,b=registry.lookup(conc.unit),registry.lookup(goal['unit'])
                if a.dimension!=b.dimension:
                    raise ValueError('Incompatible requested dimension')
                value=rational(value*rational(a.factor)/rational(b.factor))
                row['conclusion'].update(value=display(value),unit=b.name)
            row['conclusion']['exact_ratio']=str(value)
        row.update(derivation_status='valid',formal_comparison='not_evaluated')
        return
    if not _comparable(conc.value,goal['value']):
        bad('INCOMPARABLE_TARGET_VALUE','Computed and asserted values have incompatible kinds')
        row['derivation_status']='invalid';return
    matched=_values_match(
        conc.value,
        conc.unit,
        goal['value'],
        goal['unit'],
        profile.effective_unit_registry(),
        allow_annualized_currency=has_annual_rate_input,
    ) and conc.polarity==goal['polarity']
    if _value_kind(conc.value)=='number':
        value = rational(node_value(conc))
        comparable_units = True
        if conc.unit and goal['unit']:
            a, b = registry.lookup(conc.unit), registry.lookup(goal['unit'])
            comparable_units = a.dimension == b.dimension
            if comparable_units:
                value = value * rational(a.factor) / rational(b.factor)
        if comparable_units:
            row['conclusion']['exact_ratio'] = str(rational(value))
            matched = (conc.polarity==goal['polarity'] and same_value(
                dict(value=display(value),exact_ratio=str(value),unit=goal['unit']),goal,registry))
            row['precision'] = compare_display(value,goal['value'],goal['original_quote'])
    if conc.unit is not None and goal['unit'] is not None and _value_kind(conc.value)=='number':
        try:
            conc_u=registry.lookup(conc.unit)
            goal_u=registry.lookup(goal['unit'])
            if conc_u.dimension==goal_u.dimension and conc_u.name!=goal_u.name:
                target_dec=value
                row['conclusion']={
                    **row['conclusion'],
                    'value': display(target_dec),
                    'unit': goal_u.name,
                    'base_value': conc.value,
                    'base_unit': conc.unit,
                }
        except Exception:
            pass
    row.update(derivation_status='valid',formal_comparison='satisfied' if matched else 'contradicted')
