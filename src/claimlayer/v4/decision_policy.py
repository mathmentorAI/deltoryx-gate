"""Layer 6: explicit application authorization; default decisions only inform."""
from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Any, Mapping
from ..semantic.models import digest
from .contracts import ContextBundle, TaskSpec, VerificationReceipt, DecisionReceipt
from .reconstruction import GRADES, grade_at_least


def _validate_threshold(name: str, value: float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{name} must be a number in [0, 1] or None')
    f = float(value)
    if not math.isfinite(f) or not 0.0 <= f <= 1.0:
        raise ValueError(f'{name} must be finite in [0, 1]')
    return round(f, 6)


@dataclass(frozen=True)
class ActionPolicy:
    policy_id: str
    version: str
    operation_id: str
    payload_digest: str
    accept_model_interpretation: bool
    context_digest: str
    pass_min_grade: str = 'B'
    require_full_claim_coverage: bool = True
    min_confidence_lower: float | None = None
    max_uncertainty_width: float | None = None

    def __post_init__(self):
        if not all(isinstance(v,str) and v.strip() for v in (self.policy_id,self.version,self.operation_id,self.payload_digest,self.context_digest)):
            raise ValueError('An action policy must identify policy, version, operation and payload digest')
        if type(self.accept_model_interpretation) is not bool or type(self.require_full_claim_coverage) is not bool or self.pass_min_grade not in GRADES:
            raise ValueError('Invalid action policy')
        object.__setattr__(self, 'min_confidence_lower', _validate_threshold('min_confidence_lower', self.min_confidence_lower))
        object.__setattr__(self, 'max_uncertainty_width', _validate_threshold('max_uncertainty_width', self.max_uncertainty_width))


def decide(context: ContextBundle, task: TaskSpec | None, verification: VerificationReceipt, *,
           action_policy: ActionPolicy | None = None, operation: Mapping[str,Any] | None = None,
           infrastructure: bool = False,
           min_confidence_lower: float | None = None,
           max_uncertainty_width: float | None = None) -> DecisionReceipt:
    eff_min_lower = action_policy.min_confidence_lower if (action_policy is not None and action_policy.min_confidence_lower is not None) else _validate_threshold('min_confidence_lower', min_confidence_lower)
    eff_max_width = action_policy.max_uncertainty_width if (action_policy is not None and action_policy.max_uncertainty_width is not None) else _validate_threshold('max_uncertainty_width', max_uncertainty_width)

    vp=verification.payload;goals=vp.get('goals',[]);reasons=[]
    coverage=(task.payload.get('claim_coverage') if task is not None else None) or {}
    active_iv=vp.get('empirical_confidence_interval') or vp.get('confidence_interval')
    disposition='INFORM';authorized=False;scope='report';escalation_category=None
    dependencies_current=verification.depends_on(context) and (task is None or verification.depends_on(task))
    if not dependencies_current:
        disposition='ESCALATE';escalation_category='stale_snapshot';reasons.append('VERIFICATION_SNAPSHOT_NOT_CURRENT')
    elif infrastructure:
        disposition='ESCALATE';escalation_category='infrastructure_error';reasons.append('PROVIDER_ERROR')
    elif vp['derivation_status']=='incomplete':
        if vp.get('source_issues'):
            disposition='ESCALATE';escalation_category='planner_defect';reasons.append('PLANNER_OR_FORMAL_DEFECT')
        else:
            disposition='ESCALATE';escalation_category='insufficient_evidence';reasons.append('INSUFFICIENT_EVIDENCE_IN_CORPUS')
    elif vp['derivation_status']!='valid':
        disposition='ESCALATE';escalation_category='planner_defect';reasons.append('PLANNER_OR_FORMAL_DEFECT')
    elif action_policy is None:
        threshold_breaches=[]
        if active_iv is not None:
            has_contradiction=any(g.get('formal_comparison')=='contradicted' for g in goals)
            directional_certainty=(round(1.0-float(active_iv['upper']),6) if has_contradiction else float(active_iv['lower']))
            if eff_min_lower is not None and directional_certainty<eff_min_lower:
                threshold_breaches.append('CONFIDENCE_LOWER_BELOW_THRESHOLD')
            if eff_max_width is not None and float(active_iv['width'])>eff_max_width:
                threshold_breaches.append('UNCERTAINTY_WIDTH_ABOVE_THRESHOLD')
        if threshold_breaches:
            disposition='ESCALATE';escalation_category='confidence_threshold';reasons.extend(threshold_breaches)
        else:
            reasons.append('INFORMATION_ONLY_NO_ACTION_POLICY')
    else:
        scope='action'
        non_conf_reasons=[]
        conf_reasons=[]
        if action_policy.context_digest!=context.content_digest:non_conf_reasons.append('POLICY_SNAPSHOT_MISMATCH')
        if not action_policy.accept_model_interpretation:non_conf_reasons.append('MODEL_INTERPRETATION_NOT_ACCEPTED')
        if not operation or operation.get('operation_id')!=action_policy.operation_id or digest(operation.get('payload'))!=action_policy.payload_digest:
            non_conf_reasons.append('ACTION_PAYLOAD_NOT_BOUND_TO_POLICY')
        if not goals or any(g['formal_comparison']!='satisfied' for g in goals):non_conf_reasons.append('ACTION_REQUIRES_ALL_GOALS_SATISFIED')
        if any(not g.get('reliability') or not grade_at_least(g['reliability']['grade'],action_policy.pass_min_grade) for g in goals):
            non_conf_reasons.append('EXECUTION_GRADE_BELOW_POLICY')
        if action_policy.require_full_claim_coverage and not coverage.get('complete',False):
            non_conf_reasons.append('CLAIM_COVERAGE_INCOMPLETE')
        if active_iv is not None:
            if eff_min_lower is not None and float(active_iv['lower'])<eff_min_lower:
                conf_reasons.append('CONFIDENCE_LOWER_BELOW_THRESHOLD')
            if eff_max_width is not None and float(active_iv['width'])>eff_max_width:
                conf_reasons.append('UNCERTAINTY_WIDTH_ABOVE_THRESHOLD')
        reasons=[*non_conf_reasons,*conf_reasons]
        authorized=not reasons;disposition='PASS' if authorized else 'ESCALATE'
        if authorized:reasons.append('EXPLICIT_ACTION_POLICY_SATISFIED')
        else:escalation_category='policy_requirement' if non_conf_reasons else 'confidence_threshold'
    payload=dict(disposition=disposition,escalation_category=escalation_category,authorized=authorized,scope=scope,reasons=reasons,
                 confidence_interval=vp.get('confidence_interval'),
                 empirical_confidence_interval=vp.get('empirical_confidence_interval'),
                 confidence_thresholds=dict(min_confidence_lower=eff_min_lower,max_uncertainty_width=eff_max_width),
                 policy=action_policy.__dict__ if action_policy else None,
                 operation_digest=digest(operation) if operation is not None else None,
                 context_digest=context.content_digest,verification_digest=verification.content_digest,
                 interpretation='model_proposed' if task is not None else 'not_available',
                 claim_coverage=dict(complete=coverage.get('complete'),coverage_ratio=coverage.get('coverage_ratio'),
                                     uncovered_spans=[sp['text'] for sp in coverage.get('uncovered_spans',[])]) if coverage else None,
                 presentation=('Formal result for the model-structured goals and explicit premises; original-language interpretation is not certified by the core'
                               + (f"; parts of the claim not covered by any goal: {[sp['text'] for sp in coverage.get('uncovered_spans',[])]}" if coverage.get('uncovered_spans') else '')))
    return DecisionReceipt.create(payload,producer=dict(component='decision_policy',version='policy-3'),
                                   parents=[context,verification]+([task] if task else []))


def decision_is_current(decision: DecisionReceipt, context: ContextBundle, verification: VerificationReceipt,
                        operation: Mapping[str,Any] | None = None,
                        action_policy: ActionPolicy | None = None) -> bool:
    p=decision.payload
    if p['authorized'] and (action_policy is None or p['policy']!=action_policy.__dict__):
        return False
    return (verification.depends_on(context) and decision.depends_on(context) and decision.depends_on(verification)
            and p['context_digest']==context.content_digest and p['verification_digest']==verification.content_digest
            and p['operation_digest']==(digest(operation) if operation is not None else None))
