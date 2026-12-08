"""Bounded live synthesis/repair over the six explicit layer contracts."""
from __future__ import annotations
from dataclasses import replace
import json
import time
from typing import Any
from ..semantic.models import canonical, digest
from .contracts import GateResult, VerificationReceipt, ContractError, problem
from .context import build_context, documents
from .task_interpretation import capture_task
from .premise_builder import build_premises
from .plan_synthesis import ClaimDerivationPlanner, DEFAULT_PLANNER_MAX_RETRIES, capture_plan
from .verification_core import verify_derivation, CORE_VERSION
from .confidence import vacuous_confidence_interval
from .decision_policy import decide, _validate_threshold
from ._formal_utils import _resolve_derivation_profile
from .operations import DEFAULT_OPERATION_CATALOG
from .count_definitions import count_definition_registry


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
                 min_confidence_lower: float | None = None,
                 max_uncertainty_width: float | None = None):
        if model is None and planner is None:raise ValueError('Provide a real model or a live planner adapter')
        if type(max_retries) is not int or not 0<=max_retries<=5:raise ValueError('max_retries must be in [0,5]')
        if type(allow_fresh_task_on_escalation) is not bool:
            raise ValueError('allow_fresh_task_on_escalation must be a boolean')
        if model is not None and planner is not None:raise ValueError('Provide model or planner, not both')
        if repair_model is not None and repair_planner is not None:raise ValueError('Provide repair_model or repair_planner, not both')
        self.min_confidence_lower=_validate_threshold('min_confidence_lower',min_confidence_lower)
        self.max_uncertainty_width=_validate_threshold('max_uncertainty_width',max_uncertainty_width)
        self.count_definitions=count_definition_registry(count_definitions)
        self.planner=planner if planner is not None else ClaimDerivationPlanner(
            model=model,count_definitions=self.count_definitions,
            structured_output=structured_output,synthesis_mode=synthesis_mode)
        self.repair_planner=repair_planner if repair_planner is not None else (
            ClaimDerivationPlanner(
                model=repair_model,count_definitions=self.count_definitions,
                structured_output=structured_output,
                synthesis_mode=repair_synthesis_mode or synthesis_mode)
            if repair_model is not None else None)
        self.allow_fresh_task_on_escalation=allow_fresh_task_on_escalation
        self.catalog,self.domain_profile,self.verifier_registry=catalog,domain_profile,verifier_registry
        self.max_retries,self.unit_profile=max_retries,unit_profile
        self.action_policy=action_policy

    def verify(self,sources,claim,*,as_of=None,context=None,operation=None):
        started=time.monotonic();bundle=build_context(sources,claim,context=context,as_of=as_of)
        profile,label,unit_fp=_resolve_derivation_profile(self.domain_profile,self.unit_profile,claim,documents(bundle))
        traces=[];task=premises=plan=None;feedback=None;verification=None;infrastructure=False
        for attempt in range(1,self.max_retries+2):
            escalated=attempt>1 and self.repair_planner is not None
            fresh_escalation=bool(escalated and self.allow_fresh_task_on_escalation)
            active_planner=self.repair_planner if escalated else self.planner
            call=active_planner.plan(context=bundle,catalog=self.catalog,domain_profile=profile,
                                     repair_feedback=_repair_feedback(feedback),
                                     frozen_task=None if fresh_escalation else task)
            producer={**dict(active_planner.identity),'attempt':attempt}
            event=dict(attempt=attempt,producer=producer,usage=dict(call.usage),planning_latency_ms=round(call.latency_ms,3),
                       raw_proposal=call.proposal,provider_response=call.provider_response,
                       input_context_digest=bundle.content_digest,issues=[],status='received')
            if not call.ok or call.proposal is None:
                infrastructure=call.error_kind=='provider_error'
                event['issues']=[problem(call.error_kind or 'MALFORMED_PROPOSAL',call.error_message or 'No proposal',
                                        stage='infrastructure' if infrastructure else 'planning',
                                        detected_by='provider_adapter',repair_owner='infrastructure' if infrastructure else 'planning')]
                event['status']='provider_error' if infrastructure else 'rejected'
                traces.append(event);feedback=event['issues']
                if infrastructure:break
                continue
            raw=call.proposal
            try:
                raw_task = raw.get('task')
                if task is not None and raw.get('reinterpretation') is not True and not fresh_escalation:
                    if raw_task is not None:
                        candidate = capture_task(raw_task, bundle, producer)
                        if canonical(candidate.payload.get('goals')) != canonical(task.payload.get('goals')):
                            raise ContractError(
                                'TASK_CHANGED_IN_REPAIR',
                                'Task goals are frozen; set reinterpretation=false and task=null to reuse frozen_task, or explicitly set reinterpretation=true to modify goals',
                                'interpretation',
                            )
                else:
                    if raw_task is None:
                        raise ContractError(
                            'MISSING_TASK',
                            'task object is required on initial attempt or when reinterpretation is true',
                            'interpretation',
                        )
                    candidate = capture_task(raw_task, bundle, producer)
                    if task is not None and canonical(candidate.payload) != canonical(task.payload):
                        event['invalidated_artifacts'] = [a.artifact_id for a in (task, premises, plan, verification) if a is not None]
                        if fresh_escalation and raw.get('reinterpretation') is not True:
                            event['escalation_reinterpretation'] = True
                        task = candidate; premises = plan = verification = None
                    elif task is None:
                        task = candidate
                premises=build_premises(raw.get('premises'),bundle,task,profile,producer)
                plan=capture_plan(raw,task,premises,producer)
                verification=verify_derivation(bundle,task,premises,plan,profile=profile,catalog=self.catalog,
                                               verifier_registry=self.verifier_registry,count_definitions=self.count_definitions)
                vp=verification.payload
                issues=[*premises.payload['rejected'],*vp['issues'],*[i for g in vp['goals'] for i in g['issues']]]
                issues=list({canonical(i):i for i in issues}.values())
                cov=task.payload.get('claim_coverage') or {}
                if cov.get('uncovered_spans'):
                    issues.append(problem('UNCOVERED_CLAIM_SPANS','Parts of the original claim are not quoted by any goal',
                                          stage='interpretation',detected_by='task_capture',repair_owner='interpretation',
                                          uncovered_spans=[sp['text'] for sp in cov['uncovered_spans']],
                                          required_change='Represent these parts as goals (reinterpretation=true) or state why they are out of scope in ambiguities'))
                repairable_incomplete=vp['derivation_status']=='incomplete' and bool(premises.payload.get('rejected') or vp.get('source_issues'))
                needs_repair=vp['derivation_status']=='invalid' or repairable_incomplete
                event.update(status='rejected' if needs_repair else 'completed',
                             issues=issues,verification=verification.to_dict(),artifacts=dict(
                                 task=task.to_dict(),premises=premises.to_dict(),plan=plan.to_dict()))
                traces.append(event);feedback=issues
                if not needs_repair:break
            except (ContractError,ValueError,TypeError,KeyError,IndexError) as exc:
                issue=exc.to_dict() if isinstance(exc,ContractError) else problem('MALFORMED_PROPOSAL',str(exc),stage='planning',detected_by='layer_contracts',repair_owner='planning')
                event.update(status='rejected',issues=[issue]);traces.append(event);feedback=[issue]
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
        decision=decide(bundle,task,verification,action_policy=self.action_policy,operation=operation,
                        infrastructure=infrastructure,min_confidence_lower=self.min_confidence_lower,
                        max_uncertainty_width=self.max_uncertainty_width)
        trace=dict(orchestrator_version='orchestration-2',status='blocked' if infrastructure else 'completed',
                   infrastructure_error=feedback[0] if infrastructure and feedback else None,
                   calls=len(traces),retries=max(0,len(traces)-1),attempts=traces,
                   unit_profile=label,unit_registry_fingerprint=unit_fp,
                   planning_latency_ms=round(sum(t['planning_latency_ms'] for t in traces),3),
                   verifier_latency_ms=round(sum(t.get('verification',{}).get('payload',{}).get('verifier_latency_ms',0) for t in traces),3),
                   total_latency_ms=round((time.monotonic()-started)*1000,3),
                   usage={k:sum(int(t['usage'].get(k) or 0) for t in traces) for k in ('prompt_tokens','completion_tokens','total_tokens')})
        return GateResult(bundle,task,premises,plan,verification,decision,canonical(trace))


def verify_claim(sources,claim,*,model=None,planner=None,catalog=DEFAULT_OPERATION_CATALOG,
                 domain_profile=None,verifier_registry=None,as_of=None,max_retries=DEFAULT_PLANNER_MAX_RETRIES,unit_profile='auto',
                 count_definitions=None,context=None,operation=None,action_policy=None,
                 repair_model=None,repair_planner=None,structured_output:bool=True,synthesis_mode:str='single',
                 repair_synthesis_mode:str|None=None,allow_fresh_task_on_escalation:bool=False,
                 min_confidence_lower:float|None=None,max_uncertainty_width:float|None=None):
    return ClaimVerifier(model=model,planner=planner,catalog=catalog,domain_profile=domain_profile,
                         verifier_registry=verifier_registry,max_retries=max_retries,unit_profile=unit_profile,
                         count_definitions=count_definitions,action_policy=action_policy,
                         repair_model=repair_model,repair_planner=repair_planner,
                         structured_output=structured_output,
                         synthesis_mode=synthesis_mode,
                         repair_synthesis_mode=repair_synthesis_mode,
                         allow_fresh_task_on_escalation=allow_fresh_task_on_escalation,
                         min_confidence_lower=min_confidence_lower,
                         max_uncertainty_width=max_uncertainty_width).verify(
                             sources,claim,as_of=as_of,context=context,operation=operation)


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
