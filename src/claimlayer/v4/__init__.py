"""Deltoryx Gate: the six-layer live claim-verification architecture."""
from .contracts import (
    CONTRACT_VERSION, ContextBundle, TaskSpec, PremiseSet, DerivationPlan,
    VerificationReceipt, DecisionReceipt, GateResult, ContractError,
)
from .planner import (
    ClaimVerifier, ClaimDerivationPlanner, DerivationPlanner, PlannerCallResult, verify_claim,
    build_derivation_planner_model, DEFAULT_PLANNER_BASE_URL, DEFAULT_PLANNER_MODEL,
    FAST_PLANNER_MODEL, DEFAULT_PLANNER_TIMEOUT, DEFAULT_PLANNER_ENABLE_THINKING,
    DEFAULT_PLANNER_MAX_TOKENS, DEFAULT_PLANNER_MAX_RETRIES, DERIVATION_PLANNER_PROMPT_VERSION,
    build_named_schema, build_derivation_plan_schema, build_planner_response_format,
    build_planner_prompt, compact_catalog_for_planner,
)
from .decision_policy import ActionPolicy, decision_is_current
from .capacity import assess_capacity_envelope, diagnose_runtime_capacity, format_capacity_remediation
from .doctor import run_provider_doctor
from .confidence import (
    GRADE_LOWER_WEIGHTS, wilson_interval, goal_confidence_interval, compute_verification_confidence,
)
from ..semantic.models import SourceDocument
from .domain_profile import DomainProfile
from .operations import OperationCatalog, DEFAULT_OPERATION_CATALOG

__all__ = [
    "CONTRACT_VERSION", "ContextBundle", "TaskSpec", "PremiseSet", "DerivationPlan",
    "VerificationReceipt", "DecisionReceipt", "GateResult", "ContractError", "ClaimVerifier",
    "ClaimDerivationPlanner", "DerivationPlanner", "PlannerCallResult", "verify_claim",
    "build_derivation_planner_model", "DEFAULT_PLANNER_BASE_URL", "DEFAULT_PLANNER_MODEL",
    "FAST_PLANNER_MODEL", "DEFAULT_PLANNER_TIMEOUT", "DEFAULT_PLANNER_ENABLE_THINKING",
    "DEFAULT_PLANNER_MAX_TOKENS", "DEFAULT_PLANNER_MAX_RETRIES", "DERIVATION_PLANNER_PROMPT_VERSION",
    "build_named_schema", "build_derivation_plan_schema", "build_planner_response_format",
    "build_planner_prompt", "compact_catalog_for_planner",
    "ActionPolicy", "decision_is_current", "assess_capacity_envelope", "diagnose_runtime_capacity", "format_capacity_remediation",
    "run_provider_doctor",
    "GRADE_LOWER_WEIGHTS", "wilson_interval", "goal_confidence_interval", "compute_verification_confidence",
    "SourceDocument", "DomainProfile", "OperationCatalog", "DEFAULT_OPERATION_CATALOG",
]
