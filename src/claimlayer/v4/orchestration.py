"""Bounded live synthesis/repair over the six explicit layer contracts."""
from __future__ import annotations
from dataclasses import replace
from copy import deepcopy
import json
import re
import time
from typing import Any
from ..semantic.adapters import OpenAICompatibleModel
from ..semantic.models import canonical, digest
from .contracts import GateResult, VerificationReceipt, ContractError, problem
from .context import build_context, documents
from .repair import validation_state, restore_validated, fills_units, same_frozen_goals
from .intermediate import compile_named, merge_named
from .structural import normalize_named
from .equivalence import certify
from .continuity import bind_objective, progress, EXTRA_FIELDS
from .selector_alignment import reviewed_readings
from .reasoning_state import (resolve_handles, reviewed_registry, unmet_inputs, challenged_items, unused_evidence, partition_assumed_inputs,
                              repair_requirements, extend_registry, public_registry)
from .assurance import PARTS
from .relevance import mark_effects
from .obligations import selector_findings, review_findings, REVIEW_MODE, review_payload
from .task_interpretation import capture_task
from .premise_builder import build_premises
from .plan_synthesis import ClaimDerivationPlanner, DEFAULT_PLANNER_MAX_RETRIES, capture_plan
from .verification_core import verify_derivation, CORE_VERSION
from .confidence import vacuous_confidence_interval
from .decision_policy import decide, _validate_threshold
from .capacity import assess_capacity_envelope, diagnose_runtime_capacity, format_capacity_remediation
from ._formal_utils import _resolve_derivation_profile
from .operations import DEFAULT_OPERATION_CATALOG
from .count_definitions import count_definition_registry


_SYMBOL_TOKEN_RE = re.compile(r'\b(?:p\d+|s\d+_\d+|c\d+_\d+)\b')


def _reverse_symbols(compilation):
    """Map Gate-generated premise/step/conclusion IDs back to the planner's symbolic names."""
    if not isinstance(compilation, dict):
        return {}
    mapping = {}
    for name, pid in (compilation.get('facts') or {}).items():
        if isinstance(pid, str) and isinstance(name, str):
            mapping[pid] = name
    for goal_data in (compilation.get('goals') or {}).values():
        if not isinstance(goal_data, dict):
            continue
        for key in ('steps', 'conclusions'):
            for name, gid in (goal_data.get(key) or {}).items():
                if isinstance(gid, str) and isinstance(name, str):
                    mapping[gid] = name
    return mapping


def _latest_proposal_draft(traces):
    """Return the most recent dict proposal from prior traces without promoting it to verified state."""
    for entry in reversed(traces or ()):
        for key in ('effective_proposal', 'merged_proposal', 'normalized_proposal', 'raw_proposal'):
            candidate = entry.get(key)
            if isinstance(candidate, dict):
                return candidate
    return None


def _resolve_review_context(planner) -> str:
    """Classify whether semantic review ran in an isolated call, shared conversation, or unknown context."""
    model = getattr(planner, 'model', None)
    if model is None:
        return 'unknown'
    identity = getattr(model, 'identity', None)
    if isinstance(identity, dict):
        transport = identity.get('transport')
        # Host-managed / MCP transports answer in the active conversation and can never be isolated.
        if transport in ('conversation', 'mcp', 'artifact'):
            return 'shared'
        declared = identity.get('review_context')
        if declared in ('isolated', 'shared', 'unknown'):
            return declared
    if isinstance(model, OpenAICompatibleModel):
        return 'isolated'
    return 'unknown'


def _repair_feedback(issues):
    """Keep coverage diagnostics in receipts/policy, outside plan repair instructions."""
    if issues is None:
        return None
    return [issue for issue in issues if issue.get('code')!='UNCOVERED_CLAIM_SPANS']


class ClaimVerifier:
    def __init__(self, *, model=None, planner=None, catalog=DEFAULT_OPERATION_CATALOG,
                 domain_profile=None, verifier_registry=None, max_retries=DEFAULT_PLANNER_MAX_RETRIES, unit_profile='auto',
                 count_definitions=None, action_policy=None,
                 repair_model=None, repair_planner=None,
                 structured_output: bool = True, synthesis_mode: str = 'single',
                 repair_synthesis_mode: str | None = None,
                 allow_fresh_task_on_escalation: bool = False,
                 enforce_capacity: bool = True,
                 min_confidence_lower: float | None = None,
                 max_uncertainty_width: float | None = None,
                 escalate_on_unmentioned_assumptions: bool = False):
        if model is None and planner is None:raise ValueError('Provide a real model or a live planner adapter')
        if type(max_retries) is not int or not 0<=max_retries<=5:raise ValueError('max_retries must be in [0,5]')
        if type(allow_fresh_task_on_escalation) is not bool:
            raise ValueError('allow_fresh_task_on_escalation must be a boolean')
        if model is not None and planner is not None:raise ValueError('Provide model or planner, not both')
        if repair_model is not None and repair_planner is not None:raise ValueError('Provide repair_model or repair_planner, not both')
        self.min_confidence_lower=_validate_threshold('min_confidence_lower',min_confidence_lower)
        self.max_uncertainty_width=_validate_threshold('max_uncertainty_width',max_uncertainty_width)
        self.escalate_on_unmentioned_assumptions=bool(escalate_on_unmentioned_assumptions)
        self.count_definitions=count_definition_registry(count_definitions)
        self.planner=planner if planner is not None else ClaimDerivationPlanner(
            model=model,count_definitions=self.count_definitions,
            structured_output=structured_output,synthesis_mode=synthesis_mode)
        eff_repair_model = (
            repair_model
            if repair_model is not None
            else (model if (repair_synthesis_mode and repair_synthesis_mode != synthesis_mode) else None)
        )
        self.repair_planner = (
            repair_planner
            if repair_planner is not None
            else (
                ClaimDerivationPlanner(
                    model=eff_repair_model,
                    count_definitions=self.count_definitions,
                    structured_output=structured_output,
                    synthesis_mode=repair_synthesis_mode or synthesis_mode,
                )
                if eff_repair_model is not None
                else None
            )
        )
        self.allow_fresh_task_on_escalation=allow_fresh_task_on_escalation
        self.enforce_capacity=bool(enforce_capacity)
        self.catalog,self.domain_profile,self.verifier_registry=catalog,domain_profile,verifier_registry
        self.max_retries,self.unit_profile=max_retries,unit_profile
        self.action_policy=action_policy

    def verify(self,sources,claim,*,as_of=None,context=None,operation=None,objective=None,response_kind=None,previous_result=None):
        started=time.monotonic();bundle=build_context(sources,claim,context=context,as_of=as_of)
        profile,label,unit_fp=_resolve_derivation_profile(self.domain_profile,self.unit_profile,claim,documents(bundle))
        bundle=bind_objective(bundle,objective,response_kind,previous_result,unit_fp)
        continuity=bundle.payload.get('continuity')
        active_model = getattr(self.planner, 'model', None)
        if self.enforce_capacity and hasattr(active_model, 'max_tokens'):
            source_rows = bundle.payload.get('sources') or []
            corpus_chars = sum(len((row.get('document') or {}).get('text') or '') for row in source_rows)
            doc_count = max(1, len(source_rows))
            extra_body = getattr(active_model, 'extra_body', None) or {}
            enable_thinking = bool(
                (extra_body.get('chat_template_kwargs') or {}).get('enable_thinking', False)
                or bool(extra_body.get('reasoning_effort'))
            )
            reasoning_effort = extra_body.get('reasoning_effort')
            preflight = assess_capacity_envelope(
                corpus_chars=corpus_chars,
                document_count=doc_count,
                max_source_chars=max(1, corpus_chars),
                max_tokens=int(active_model.max_tokens),
                timeout_seconds=float(getattr(active_model, 'timeout', 300.0)),
                max_retries=self.max_retries,
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
            )
            if preflight['status'] == 'insufficient':
                pre_issues = [
                    problem(
                        str(adv.get('code') or 'CAPACITY_LIMIT_EXCEEDED'),
                        str(adv.get('message') or 'Preflight capacity limits are insufficient'),
                        stage='capacity',
                        detected_by='capacity_preflight',
                        repair_owner='operator',
                    )
                    for adv in preflight['advisories']
                ]
                verification = VerificationReceipt.create(
                    dict(
                        derivation_status='not_run',
                        goals=[],
                        issues=pre_issues,
                        evidence_checks=[],
                        semantic_coverage='not_assessed',
                        verifier_latency_ms=0,
                        confidence_interval=vacuous_confidence_interval('capacity_limit'),
                        empirical_confidence_interval=None,
                        calibrated_correctness_probability=None,
                        calibration_status='uncalibrated',
                        guarantee='Preflight capacity check failed; raise configured limits before running verification',
                    ),
                    producer=dict(component='verification', version=CORE_VERSION),
                    parents=[bundle],
                )
                decision = decide(
                    bundle,
                    None,
                    verification,
                    action_policy=self.action_policy,
                    operation=operation,
                    capacity_limit=True,
                    capacity_advisories=preflight['advisories'],
                    min_confidence_lower=self.min_confidence_lower,
                    max_uncertainty_width=self.max_uncertainty_width,
                )
                pre_trace = dict(
                    orchestrator_version='orchestration-2',
                    status='capacity_blocked',
                    infrastructure_error=None,
                    capacity_advisory=preflight['advisories'],
                    capacity_remediation=preflight['remediation'],
                    calls=0,
                    retries=0,
                    attempts=[],
                    unit_profile=label,
                    unit_registry_fingerprint=unit_fp,
                    planning_latency_ms=0.0,
                    verifier_latency_ms=0.0,
                    total_latency_ms=round((time.monotonic() - started) * 1000, 3),
                    usage={'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0},
                )
                return GateResult(bundle, None, None, None, verification, decision, canonical(pre_trace))
        traces=[];task=premises=plan=None;feedback=None;verification=None;infrastructure=False
        repair_base=None
        required={}
        concepts=(continuity or {}).get('concept_registry',[])
        pending=[]
        last_failure=None
        semantic_attempts=0;format_retries_used=0
        max_format_retries=1 if self.max_retries>0 else 0
        attempt=0
        while semantic_attempts<=self.max_retries:
            attempt+=1
            escalated=attempt>1 and self.repair_planner is not None
            fresh_escalation=bool(escalated and self.allow_fresh_task_on_escalation)
            active_planner=self.repair_planner if escalated else self.planner
            repair_input=_repair_feedback(feedback)
            allow_patch=(repair_base is not None and bool(repair_base["facts"]) and not fresh_escalation
                         and isinstance(active_planner, ClaimDerivationPlanner)
                         and active_planner.synthesis_mode=='single')
            if feedback and last_failure is not None and len(traces)>1:
                if traces[-1].get('repeated_defect'):
                    allow_patch=False
                    repair_input=[*(repair_input or []),dict(code='REPEATED_DEFECT',
                        required_change='Rebuild the complete proposal. Do not send a patch or repeat the failed representation.')]
            if repair_base is not None and not fresh_escalation and isinstance(active_planner, ClaimDerivationPlanner):
                repair_input=dict(issues=repair_input,validated=repair_base,
                                  allow_patch=allow_patch,base_digest=digest(repair_base),
                                  symbols=traces[-1].get('compilation',{}))
            if attempt>1 and isinstance(active_planner,ClaimDerivationPlanner):
                if not isinstance(repair_input,dict):
                    repair_input=dict(issues=repair_input,allow_patch=False)
                if 'symbols' not in repair_input and traces and traces[-1].get('compilation'):
                    repair_input['symbols'] = traces[-1].get('compilation', {})
                if not fresh_escalation and not (traces and traces[-1].get('repeated_defect')):
                    draft = _latest_proposal_draft(traces)
                    if draft is not None and len(json.dumps(draft, ensure_ascii=False)) <= 32768:
                        repair_input['previous_proposal'] = deepcopy(draft)
                        repair_input['previous_proposal_note'] = (
                            'Untrusted prior draft for surgical repair only; nothing in it is verified. '
                            'Fix the reported issues while preserving valid logic and connected steps, '
                            'and return a complete fresh proof.'
                        )
                repair_input.update(concept_registry=public_registry(concepts),
                                    pending_checks=pending, required_links=required)
            call=active_planner.plan(context=bundle,catalog=self.catalog,domain_profile=profile,
                                     repair_feedback=repair_input,
                                     frozen_task=None if fresh_escalation or isinstance(active_planner, ClaimDerivationPlanner) else task)
            producer={**dict(active_planner.identity),'attempt':attempt}
            event=dict(attempt=attempt,producer=producer,repair_diagnostics=_repair_feedback(feedback),usage=dict(call.usage),planning_latency_ms=round(call.latency_ms,3),
                       response_model=call.raw_model,raw_proposal=call.proposal,provider_response=call.provider_response,
                       input_context_digest=bundle.content_digest,issues=[],status='received')
            if not call.ok or call.proposal is None:
                infrastructure=call.error_kind=='provider_error'
                is_cap=call.error_kind=='capacity_limit'
                err_code='PLANNER_OUTPUT_TRUNCATED' if is_cap else (call.error_kind or 'MALFORMED_PROPOSAL')
                err_stage='infrastructure' if infrastructure else ('capacity' if is_cap else 'planning')
                err_owner='infrastructure' if infrastructure else ('operator' if is_cap else 'planning')
                event['issues']=[problem(err_code,call.error_message or 'No proposal',
                                        stage=err_stage,
                                        detected_by='provider_adapter',repair_owner=err_owner)]
                event['status']='provider_error' if infrastructure else ('capacity_limit' if is_cap else 'rejected')
                traces.append(event)
                if infrastructure or is_cap:
                    feedback=event['issues']
                    break
                prior=[i for i in (feedback or ()) if i.get('code')!=err_code]
                feedback=[*prior,*event['issues']]
                if format_retries_used<max_format_retries:
                    format_retries_used+=1
                    continue
                semantic_attempts+=1
                continue
            semantic_attempts+=1
            raw=call.proposal
            try:
                if not isinstance(raw,dict):
                    raise ValueError('Expected proposal object')
                named = isinstance(active_planner,ClaimDerivationPlanner)
                if named:
                    audit = event['normalization'] = {}
                    raw = normalize_named(raw,base=repair_base if allow_patch else None,audit=audit)
                    if audit['before']!=audit['after']:
                        event['normalized_proposal']=raw
                if raw.get('patch') is True:
                    if not allow_patch:
                        raise ValueError('NO_REPAIR_BASE')
                    raw=merge_named(repair_base,raw)
                    event['merged_proposal']=raw
                if named:
                    named_source=resolve_handles(raw,concepts)
                    if 'normalized_proposal' in event or named_source!=raw:
                        event['effective_proposal']=named_source
                    if repair_base is not None and not fresh_escalation:
                        audit=event['repair_contract']=dict(base_digest=digest(repair_base))
                        audit['allow_quote_extension'] = bool(task and task.payload['claim_coverage']['uncovered_spans'])
                        named_source=restore_validated(repair_base,named_source,audit)
                        audit['candidate_digest']=digest(named_source)
                        if audit['restored']:
                            event['effective_proposal']=named_source
                    for item in [*named_source.get('goals',[]),
                                 *(f for f in named_source.get('facts',[]) if f.get('kind','literal') in ('literal','interpreted'))]:
                        if not item.get('concept'):
                            raise ValueError('Supply concept for each goal and each literal or interpreted observation. Reuse scoped registry refs where applicable.')
                    raw, event['compilation']=compile_named(named_source,bundle.payload)
                raw_task = raw.get('task')
                eff_unit_reg = profile.effective_unit_registry()
                if task is not None and raw.get('reinterpretation') is not True and not fresh_escalation:
                    if raw_task is not None:
                        candidate = capture_task(raw_task, bundle, producer, unit_registry=eff_unit_reg)
                        if named and fills_units(task.payload['goals'],candidate.payload['goals']):
                            event['unit_completion']=True
                            event['invalidated_artifacts']=[a.artifact_id for a in (task,premises,plan,verification) if a is not None]
                            task=candidate
                            premises=plan=verification=None
                        elif not same_frozen_goals(task.payload['goals'],candidate.payload['goals'],eff_unit_reg,
                                allow_extension=bool(task.payload['claim_coverage']['uncovered_spans']
                                                     and candidate.payload['claim_coverage']['complete'])):
                            raise ContractError(
                                'TASK_CHANGED_IN_REPAIR',
                                'Preserve frozen_goals exactly. For a corrected interpretation use reinterpretation=true with complete goals.',
                                'interpretation',
                            )
                        elif canonical(candidate.payload['goals']) != canonical(task.payload['goals']):
                            event['equivalent_goal_labels']=True
                            event['invalidated_artifacts']=[a.artifact_id for a in (task,premises,plan,verification) if a is not None]
                            task=candidate
                            premises=plan=verification=None
                else:
                    if raw_task is None:
                        raise ContractError(
                            'MISSING_TASK',
                            'task object is required on initial attempt or when reinterpretation is true',
                            'interpretation',
                        )
                    candidate = capture_task(raw_task, bundle, producer, unit_registry=eff_unit_reg)
                    if task is not None and canonical(candidate.payload) != canonical(task.payload):
                        event['invalidated_artifacts'] = [a.artifact_id for a in (task, premises, plan, verification) if a is not None]
                        if fresh_escalation and raw.get('reinterpretation') is not True:
                            event['escalation_reinterpretation'] = True
                        task = candidate; premises = plan = verification = None
                    elif task is None:
                        task = candidate
                premises=build_premises(raw.get('premises'),bundle,task,profile,producer)
                plan=capture_plan(raw,task,premises,producer,pending=pending)
                verification=verify_derivation(bundle,task,premises,plan,profile=profile,catalog=self.catalog,
                                               verifier_registry=self.verifier_registry,count_definitions=self.count_definitions)
                vp=verification.payload
                issues=[*premises.payload['rejected'],*vp['issues'],*[i for g in vp['goals'] for i in g['issues']]]
                issues=list({canonical(i):i for i in issues}.values())
                if named and event.get('compilation'):
                    rev_map = _reverse_symbols(event['compilation'])
                    enriched = []
                    for iss in issues:
                        cids = iss.get('claim_ids')
                        if isinstance(cids, list) and 'referenced_symbols' not in iss:
                            refs = {pid: rev_map[pid] for pid in cids if pid in rev_map}
                            if refs:
                                enriched.append({**iss, 'referenced_symbols': refs})
                                continue
                        enriched.append(iss)
                    issues = enriched
                cov=task.payload.get('claim_coverage') or {}
                if cov.get('uncovered_spans'):
                    issues.append(problem('UNCOVERED_CLAIM_SPANS','Parts of the original claim are not quoted by any goal',
                                          stage='interpretation',detected_by='task_capture',repair_owner='interpretation',
                                          uncovered_spans=[sp['text'] for sp in cov['uncovered_spans']],
                                          required_change='Represent these parts as goals (reinterpretation=true) or state why they are out of scope in ambiguities'))
                repairable_incomplete=vp['derivation_status']=='incomplete' and bool(
                    premises.payload.get('rejected') or vp.get('source_issues')
                    or any(g.get('proof_verdict')=='unverified' for g in vp['goals']))
                needs_repair=vp['derivation_status']=='invalid' or repairable_incomplete
                if (continuity and cov.get('uncovered_spans') and not needs_repair
                        and semantic_attempts <= self.max_retries and named):
                    # Only synthesis sees the claim. The independent source reviewer stays blind.
                    issues.append(problem('INCOMPLETE_OBJECTIVE_COVERAGE',
                        'Some clauses of the original objective have no goal.',
                        stage='interpretation',detected_by='task_capture',repair_owner='interpretation',
                        spans=[sp['text'] for sp in cov['uncovered_spans']],
                        required_change='Preserve every goal and its evidence. Extend its original_quote only '
                        'to cover the actual claim dependency it represents. Do not mask an unrelated clause.'))
                    needs_repair=True
                if not needs_repair and isinstance(active_planner,ClaimDerivationPlanner):
                    event['synthesis_usage']=event['usage']
                    # One fresh review of the unchanged graph on malformed output only.
                    for review_index in range(1+max_format_retries):
                        trial = deepcopy(vp)
                        review=active_planner.review(bundle,task,premises,plan)
                        review_input=review_payload(bundle.payload,task.payload,premises.payload,plan.payload)
                        event['review']=dict(mode=REVIEW_MODE,input_digest=digest(review_input),raw_proposal=review.proposal,provider_response=review.provider_response,
                                             response_model=review.raw_model,usage=review.usage,latency_ms=round(review.latency_ms,3),
                                             error_kind=review.error_kind)
                        event['usage']={k:int(event['usage'].get(k) or 0)+int(review.usage.get(k) or 0)
                                        for k in ('prompt_tokens','completion_tokens','total_tokens')}
                        event['planning_latency_ms']+=round(review.latency_ms,3)
                        infrastructure=review.error_kind=='provider_error'
                        try:
                            proposal=review.proposal
                            if review.ok and review_input.get('interpretation_ids') and isinstance(proposal,dict):
                                if not proposal.get('issues'):
                                    trial['interpretations'] = reviewed_readings(review_input,proposal.get('interpretations'))
                                proposal = {k:v for k,v in proposal.items() if k!='interpretations'}
                            if continuity and review.ok:
                                optional = {'alignments'} if review_input.get('selector_pairs') else set()
                                if not isinstance(proposal,dict) or set(proposal)-optional != {'issues',*EXTRA_FIELDS}:
                                    raise ValueError('Missing objective review fields')
                                findings=review_findings({'issues':proposal['issues']},bundle.payload['sources'])
                                if not findings:
                                    findings=selector_findings(proposal['selectors'],trial,bundle.payload['sources'])
                                    trial['selector_review']=proposal['selectors']
                                try:
                                    trial['semantic_review']='no_objection'
                                    validated_unmet=unmet_inputs(proposal['unmet_inputs'],bundle.payload['sources'])
                                    remaining_unmet, assumed_list = partition_assumed_inputs(validated_unmet, trial)
                                    trial['unmet_inputs']=remaining_unmet
                                    trial['assumed_inputs']=assumed_list
                                    trial['challenged']=challenged_items(
                                        proposal['account'],review_input['account_ids'],bundle.payload['sources'])
                                    trial['unused']=unused_evidence(
                                        proposal['unused'],[i for i in review_input['account_ids'] if not i.endswith(PARTS)],bundle.payload['sources'])
                                    mark_effects(trial,premises.payload['proposed'],documents(bundle),profile.effective_unit_registry(),
                                                 lambda change: verify_derivation(bundle,task,premises,plan,profile=profile,catalog=self.catalog,
                                                     verifier_registry=self.verifier_registry,count_definitions=self.count_definitions,what_if=change).payload)
                                    certify(trial,plan.payload,profile.effective_unit_registry())
                                    trial['repair_checks']=list(pending)
                                    trial['objective_progress']=progress(continuity,trial,proposal,profile.effective_unit_registry())
                                except ValueError:
                                    # An objection stands by itself. Without one, the rest of the review has to be complete.
                                    if not findings:
                                        raise
                            else:
                                findings=review_findings(proposal,bundle.payload["sources"]) if review.ok else None
                        except ValueError as exc:
                            event['review']['validation_error']=str(exc)
                            findings=None
                        if findings is not None:
                            vp=trial
                            break
                        if infrastructure or review_index==max_format_retries or review.error_kind=='capacity_limit':
                            break
                        event.setdefault('rejected_reviews',[]).append(event['review'])
                    if findings is None:
                        issues.append(problem(review.error_kind or 'INVALID_SEMANTIC_REVIEW',
                            review.error_message or event['review'].get('validation_error') or 'Malformed review findings',
                            stage='infrastructure' if infrastructure else 'planning',detected_by='semantic_review',
                            repair_owner='infrastructure' if infrastructure else 'planning',
                            required_change='Return a complete proposal for a fresh review.'))
                    else:
                        id_to_name = _reverse_symbols(event.get('compilation') or {}) if named else {}
                        for finding in findings:
                            sym_extra = {}
                            if id_to_name:
                                tokens = set(_SYMBOL_TOKEN_RE.findall(str(finding.get('description') or '')))
                                field_id = finding.get('field')
                                if isinstance(field_id, str) and field_id in id_to_name:
                                    sym_extra['affected_symbol'] = id_to_name[field_id]
                                    tokens.add(field_id)
                                matched = {tok: id_to_name[tok] for tok in sorted(tokens) if tok in id_to_name}
                                if matched:
                                    sym_extra['referenced_symbols'] = matched
                            issues.append(problem('SEMANTIC_REVIEW_CONCERN',finding['description'],
                                stage='interpretation',detected_by='semantic_review',repair_owner='planning',
                                field=finding['field'],kind=finding['kind'],
                                document_id=finding['document_id'],quote=finding['quote'],
                                required_change=finding['description'] + ' (If fixing this requires changing declared goals, include top-level reinterpretation=true with complete goals.)',**sym_extra))
                    needs_repair=bool(findings) or findings is None
                    vp['semantic_review']='failed' if findings is None else 'flagged' if findings else 'no_objection'
                    vp['review_context']=_resolve_review_context(active_planner)
                    vp['review_findings']=findings
                    if continuity:
                        vp['concept_registry']=reviewed_registry(continuity,vp,concepts)
                    verification=VerificationReceipt.create(vp,producer=verification.producer,
                                                            parents=[bundle,task,premises,plan])
                stands=False
                if needs_repair and not _repair_feedback(issues):
                    open_obs = [g['missing_premises'] for g in vp['goals']]
                    ob_summaries = []
                    for mp_list in open_obs:
                        for mp in (mp_list or ()):
                            if not isinstance(mp, dict):
                                continue
                            if mp.get('role') == 'pending_formal_obligations':
                                for ob in (mp.get('obligations') or ()):
                                    if isinstance(ob, dict):
                                        oid = ob.get('obligation_id') or ob.get('family') or 'obligation'
                                        rs = ', '.join(str(r) for r in (ob.get('reasons') or ()))
                                        ob_summaries.append(f"{oid} ({ob.get('family')}): {rs}" if rs else f"{oid} ({ob.get('family')})")
                    detail_msg = (
                        f"Open proof obligation(s): {'; '.join(ob_summaries)}"
                        if ob_summaries
                        else 'A proof obligation is still open'
                    )
                    req_change = (
                        f"Resolve or document the open obligation(s): {'; '.join(ob_summaries)}. "
                        "If source completeness or evidence is missing, name it explicitly in missing_premises."
                        if ob_summaries
                        else 'Supply an executable derivation or name the missing source evidence explicitly.'
                    )
                    issues.append(problem('UNRESOLVED_PROOF_OBLIGATION',detail_msg,
                        stage='verification',detected_by='orchestration',repair_owner='planning',
                        open_obligations=open_obs,
                        required_change=req_change))
                if needs_repair:
                    fingerprint=canonical([(i.get('code'),i.get('field'),i.get('step_id'),i.get('claim_id'))
                                           for i in _repair_feedback(issues)])
                    event['repeated_defect']=last_failure==fingerprint
                    last_failure=fingerprint
                    # The same objection twice is not a slip. The reader sees it instead of a third attempt.
                    stands=event['repeated_defect'] and bool(vp.get('review_findings')) and vp['derivation_status']=='valid'
                event.update(status='rejected' if needs_repair else 'completed',
                             issues=issues,verification=verification.to_dict(),artifacts=dict(
                                 task=task.to_dict(),premises=premises.to_dict(),plan=plan.to_dict()))
                if named:
                    event['validation_state']=validation_state(event)
                    checked=event['validation_state']['validated']
                    required=repair_requirements(required,checked)
                    if checked is not None:
                        repair_base=checked
                        admitted={event['compilation']['facts'][f['name']] for f in checked['facts']}
                        concepts=extend_registry(concepts,[*task.payload['goals'],
                            *(f for f in vp['evidence_checks'] if f['claim_id'] in admitted)])
                    else:
                        repair_base=None
                    if needs_repair and checked is not None:
                        for g in vp['goals']:
                            for gap in g.get('missing_premises',[]):
                                if gap.get('role') in ('derivation','unexecuted_model_assertion',
                                                       'pending_formal_obligations','formal_obligation'):
                                    continue
                                check=dict(goal=g['goal_id'],description=gap['description'],kind='gap')
                                if not any(all(row[k]==v for k,v in check.items()) for row in pending):
                                    pending.append(dict(check,obligation_id=f'r{len(pending)+1}'))
                    event['reasoning_state']=dict(concept_registry=vp.get('concept_registry',concepts),
                        pending_checks=list(pending),required_links=required)
                traces.append(event);feedback=issues
                if infrastructure:
                    event['status']='provider_error'
                    feedback=[i for i in issues if i['stage']=='infrastructure']
                    break
                if not needs_repair or stands:break
            except (ContractError,ValueError,TypeError,KeyError,IndexError) as exc:
                issue=exc.to_dict() if isinstance(exc,ContractError) else problem('MALFORMED_PROPOSAL',str(exc),stage='planning',detected_by='layer_contracts',repair_owner='planning')
                failure=digest([issue.get('code'),issue.get('message')])
                event.update(status='rejected',issues=[issue],repeated_defect=last_failure==failure)
                last_failure=failure
                traces.append(event)
                feedback=[issue]
                if isinstance(active_planner,ClaimDerivationPlanner):
                    event['validation_state']=validation_state(event)
                    # Contract rejection cannot promote any part of this proposal.
                    # Keep only the prior independently checked snapshot.
                # Never reuse a successful receipt after a later failed attempt.
                verification=None
        if verification is None or infrastructure or traces[-1]['status']=='rejected' and 'verification' not in traces[-1]:
            verification=VerificationReceipt.create(dict(derivation_status='not_run',goals=[],issues=feedback or [],
                                                         evidence_checks=[],semantic_coverage='not_assessed',verifier_latency_ms=0,
                                                         confidence_interval=vacuous_confidence_interval('provider_error' if infrastructure else 'not_run'),
                                                         empirical_confidence_interval=None,
                                                         calibrated_correctness_probability=None,calibration_status='uncalibrated',
                                                         guarantee='No completed formal verification for the current attempt'),
                                                     producer=dict(component='verification',version=CORE_VERSION),
                                                     parents=[bundle]+([task] if task else [])+([premises] if premises else [])+([plan] if plan else []))
        active_model = getattr(self.planner, 'model', None)
        cap_fatal, cap_advisories = diagnose_runtime_capacity(
            traces,
            bundle,
            configured_max_tokens=getattr(active_model, 'max_tokens', None),
            configured_timeout=getattr(active_model, 'timeout', None),
            max_retries=self.max_retries,
        )
        if verification.payload.get('derivation_status') == 'not_run' and cap_fatal and not infrastructure:
            verification.payload['confidence_interval'] = vacuous_confidence_interval('capacity_limit')
        decision=decide(bundle,task,verification,previous_result=previous_result,
                        unit_registry=profile.effective_unit_registry(),action_policy=self.action_policy,operation=operation,
                        infrastructure=infrastructure,capacity_limit=cap_fatal,capacity_advisories=cap_advisories,
                        min_confidence_lower=self.min_confidence_lower,
                        max_uncertainty_width=self.max_uncertainty_width,
                        escalate_on_unmentioned_assumptions=self.escalate_on_unmentioned_assumptions)
        trace=dict(orchestrator_version='orchestration-2',
                   status='blocked' if infrastructure else ('capacity_blocked' if cap_fatal else 'completed'),
                   infrastructure_error=feedback[0] if infrastructure and feedback else None,
                   capacity_advisory=cap_advisories,
                   capacity_remediation=format_capacity_remediation(cap_advisories) if cap_advisories else '',
                   calls=len(traces)+sum(int('review' in t)+len(t.get('rejected_reviews',[])) for t in traces),
                   semantic_review_calls=sum(int('review' in t)+len(t.get('rejected_reviews',[])) for t in traces),retries=max(0,len(traces)-1),attempts=traces,
                   unit_profile=label,unit_registry_fingerprint=unit_fp,
                   planning_latency_ms=round(sum(t['planning_latency_ms'] for t in traces),3),
                   verifier_latency_ms=round(sum(t.get('verification',{}).get('payload',{}).get('verifier_latency_ms',0) for t in traces),3),
                   total_latency_ms=round((time.monotonic()-started)*1000,3),
                   usage={k:sum(int(t['usage'].get(k) or 0) for t in traces) for k in ('prompt_tokens','completion_tokens','total_tokens')})
        return GateResult(bundle,task,premises,plan,verification,decision,canonical(trace))


def verify_claim(sources,claim,*,objective=None,response_kind=None,previous_result=None,model=None,planner=None,catalog=DEFAULT_OPERATION_CATALOG,
                 domain_profile=None,verifier_registry=None,as_of=None,max_retries=DEFAULT_PLANNER_MAX_RETRIES,unit_profile='auto',
                 count_definitions=None,context=None,operation=None,action_policy=None,
                 repair_model=None,repair_planner=None,structured_output:bool=True,synthesis_mode:str='single',
                 repair_synthesis_mode:str|None=None,allow_fresh_task_on_escalation:bool=False,
                 enforce_capacity:bool=True,
                 min_confidence_lower:float|None=None,max_uncertainty_width:float|None=None,
                 escalate_on_unmentioned_assumptions:bool=False):
    return ClaimVerifier(model=model,planner=planner,catalog=catalog,domain_profile=domain_profile,
                         verifier_registry=verifier_registry,max_retries=max_retries,unit_profile=unit_profile,
                         count_definitions=count_definitions,action_policy=action_policy,
                         repair_model=repair_model,repair_planner=repair_planner,
                         structured_output=structured_output,
                         synthesis_mode=synthesis_mode,
                         repair_synthesis_mode=repair_synthesis_mode,
                         allow_fresh_task_on_escalation=allow_fresh_task_on_escalation,
                         enforce_capacity=enforce_capacity,
                         min_confidence_lower=min_confidence_lower,
                         max_uncertainty_width=max_uncertainty_width,
                         escalate_on_unmentioned_assumptions=escalate_on_unmentioned_assumptions).verify(
                             sources,claim,as_of=as_of,context=context,operation=operation,
                             objective=objective,response_kind=response_kind,previous_result=previous_result)


def infrastructure_result(sources, claim, issue, *, context=None, as_of=None):
    """Represent a deployment failure without fabricating a planner or evidence result."""
    bundle=build_context(sources,claim,context=context,as_of=as_of)
    verification=VerificationReceipt.create(
        dict(derivation_status='not_run',goals=[],issues=[issue],evidence_checks=[],verifier_latency_ms=0,
             confidence_interval=vacuous_confidence_interval('infrastructure_unavailable'),
             empirical_confidence_interval=None,
             calibrated_correctness_probability=None,calibration_status='uncalibrated',
             guarantee='Provider/configuration unavailable; no semantic or formal result'),
        producer=dict(component='verification',version=CORE_VERSION),parents=[bundle])
    decision=decide(bundle,None,verification,infrastructure=True)
    return GateResult(bundle,None,None,None,verification,decision,
                      canonical(dict(status='blocked',infrastructure_error=issue,calls=0,retries=0,attempts=[])))
