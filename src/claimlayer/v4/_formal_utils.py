"""Pure source normalization, unit selection and formal comparison utilities."""
from __future__ import annotations
from dataclasses import replace
import re
from typing import Any, Mapping, Sequence
from ..semantic.models import SourceDocument, digest
from .domain_profile import DomainProfile
from .semantic_identity import same_value, _value_kind
from .vocabulary import STANDARD_UNITS, UNIT_PROFILES, UnitRegistry, UnmappedProposal

def normalize_sources(
    sources: (
        Mapping[str, SourceDocument]
        | Mapping[str, str]
        | Mapping[str, Mapping[str, Any]]
        | Sequence[SourceDocument | Mapping[str, Any] | str]
    ),
) -> tuple[dict[str, SourceDocument], list[SourceDocument]]:
    """Coerce flexible consumer source containers into validated SourceDocument instances."""
    docs_map: dict[str, SourceDocument] = {}
    docs_list: list[SourceDocument] = []
    if isinstance(sources, Mapping):
        for key, val in sources.items():
            if isinstance(val, SourceDocument):
                doc = val
            elif isinstance(val, str):
                doc = SourceDocument(document_id=str(key), text=val, authority_rank=80, weight=1.0)
            elif isinstance(val, Mapping):
                doc = SourceDocument(
                    document_id=str(val.get("document_id") or val.get("id") or key),
                    text=str(val["text"]),
                    authority_rank=int(val.get("authority_rank", 80)),
                    weight=float(val.get("weight", 1.0)),
                    dependence_group=val.get("dependence_group"),
                    attribution=str(val.get("attribution", "source_statement")),
                )
            else:
                raise ValueError(f"Unsupported source entry for '{key}': {type(val).__name__}.")
            docs_map[doc.document_id] = doc
            docs_list.append(doc)
        return docs_map, docs_list

    if isinstance(sources, Sequence) and not isinstance(sources, (str, bytes)):
        for idx, item in enumerate(sources):
            if isinstance(item, SourceDocument):
                doc = item
            elif isinstance(item, str):
                doc = SourceDocument(document_id=f"doc_{idx + 1}", text=item, authority_rank=80, weight=1.0)
            elif isinstance(item, Mapping):
                doc = SourceDocument(
                    document_id=str(item.get("document_id") or item.get("id") or f"doc_{idx + 1}"),
                    text=str(item["text"]),
                    authority_rank=int(item.get("authority_rank", 80)),
                    weight=float(item.get("weight", 1.0)),
                    dependence_group=item.get("dependence_group"),
                    attribution=str(item.get("attribution", "source_statement")),
                )
            else:
                raise ValueError(f"Unsupported source entry at index {idx}: {type(item).__name__}.")
            docs_map[doc.document_id] = doc
            docs_list.append(doc)
        return docs_map, docs_list

    raise ValueError("sources must be a mapping or sequence of SourceDocuments/strings.")

def _rate_spread_dimensions_compatible(dim_a: str | None, dim_b: str | None) -> bool:
    """Allow explicit spread comparisons between ratio_difference (pp/bps) and annual_rate_difference (pp/bps p.a.)."""
    return {dim_a, dim_b} == {"ratio_difference", "annual_rate_difference"}


def _annualized_currency_dimensions_compatible(
    dim_a: str | None,
    dim_b: str | None,
    *,
    has_annual_rate_input: bool = False,
) -> bool:
    """Allow currency:X vs currency_rate:X/year only when a derivation involves an annual rate operand."""
    if not has_annual_rate_input or not dim_a or not dim_b:
        return False
    dims = sorted((dim_a, dim_b))
    if not dims[0].startswith("currency:") or not dims[1].startswith("currency_rate:"):
        return False
    ccy = dims[0].split(":", 1)[1]
    return dims[1] == f"currency_rate:{ccy}/year"


def _values_match(
    val_a: Any,
    unit_a: str | None,
    val_b: Any,
    unit_b: str | None,
    registry: UnitRegistry,
    *,
    allow_annualized_currency: bool = False,
) -> bool:
    left = dict(value=val_a,unit=unit_a)
    right = dict(value=val_b,unit=unit_b)
    if unit_a and unit_b and _value_kind(val_a)=='number' and _value_kind(val_b)=='number':
        try:
            a, b = registry.lookup(unit_a), registry.lookup(unit_b)
        except UnmappedProposal:
            return False
        # These explicit domain assumptions apply only at the assertion boundary.
        if (_rate_spread_dimensions_compatible(a.dimension,b.dimension)
                or _annualized_currency_dimensions_compatible(a.dimension,b.dimension,
                                                              has_annual_rate_input=allow_annualized_currency)):
            from .precision import rational
            left.update(unit=None,exact_ratio=str(rational(val_a)*rational(a.factor)))
            right.update(unit=None,exact_ratio=str(rational(val_b)*rational(b.factor)))
    return same_value(left,right,registry)


def _comparable(val_a: Any, val_b: Any) -> bool:
    """A computed conclusion can only confirm or contradict a claim value of the same kind.
    Mismatched kinds (e.g. boolean vs text) are a planning defect, never a refutation."""
    return _value_kind(val_a) == _value_kind(val_b) and _value_kind(val_a) != "null"

def _coerce_polarity(raw: Any) -> int:
    if isinstance(raw, str):
        return -1 if raw.strip().lower() in {"-1", "negated", "negative"} else 1
    try:
        return -1 if int(raw) == -1 else 1
    except (TypeError, ValueError):
        return 1

def _topological_steps(
    steps: Sequence[Mapping[str, Any]],
    leaf_ids: set[str],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Validate step IDs, missing inputs, and cycles, returning steps in execution order."""
    errors: list[str] = []
    produced_by: dict[str, int] = {}
    step_dicts = [dict(s) for s in steps]
    for idx, st in enumerate(step_dicts):
        cid = str(st.get("conclusion_id") or "").strip()
        if not cid:
            errors.append(f"Step at index {idx} has empty conclusion_id.")
        elif cid in leaf_ids:
            errors.append(f"Step conclusion_id '{cid}' collides with a premise claim_id.")
        elif cid in produced_by:
            errors.append(f"Duplicate step conclusion_id '{cid}'.")
        else:
            produced_by[cid] = idx

    if errors:
        return [], errors

    available: set[str] = set(leaf_ids)
    remaining = list(range(len(step_dicts)))
    ordered: list[dict[str, Any]] = []
    while remaining:
        progressed = False
        next_remaining: list[int] = []
        for idx in remaining:
            st = step_dicts[idx]
            prems = [str(p) for p in (st.get("premises") or ())]
            if all(p in available for p in prems):
                ordered.append(st)
                available.add(str(st["conclusion_id"]))
                progressed = True
            else:
                next_remaining.append(idx)
        if not progressed:
            unresolved_details = []
            for idx in next_remaining:
                st = step_dicts[idx]
                missing = [str(p) for p in (st.get("premises") or ()) if str(p) not in available]
                unresolved_details.append(f"{st.get('step_id', idx)} missing/cyclic {missing}")
            errors.append(f"Cyclic or unresolved step dependencies: {'; '.join(unresolved_details)}.")
            return [], errors
        remaining = next_remaining
    return ordered, []

UNIT_PROFILE_CHOICES = ("auto", "standard", "es", "physical")

_ES_MARKERS = frozenset(
    "el la los las del que y es fue era son hoy ayer mañana días dias antes después despues "
    "con por una un su sus se para al lo como quedé quedamos cuando entre sobre está esta".split()
)

_EN_MARKERS = frozenset(
    "the and of is was were are today yesterday tomorrow days before after with by an his her "
    "its for to as on at that this when between".split()
)

def detect_text_language(*texts: str) -> str:
    """Deterministic lexical language guess used ONLY to choose a unit-label profile.

    Returns 'es', 'en' or 'und'. It never touches premises or verdicts: it only decides which
    surface labels (e.g. 'días', 'dólares') the unit registry recognises. The choice is recorded
    in telemetry so every result stays reproducible.
    """
    joined = " ".join(t for t in texts if isinstance(t, str)).lower()
    tokens = re.findall(r"[a-záéíóúüñ]+", joined)
    es = sum(1 for t in tokens if t in _ES_MARKERS)
    en = sum(1 for t in tokens if t in _EN_MARKERS)
    if re.search(r"[ñ¿¡áéíóú]", joined):
        es += 2
    if es > en:
        return "es"
    if en > es:
        return "en"
    return "und"

def resolve_unit_profile(unit_profile: str, claim: str, source_texts: Sequence[str]) -> tuple[str, UnitRegistry]:
    """Map 'auto' | 'standard' | 'es' | 'physical' to a named registry from UNIT_PROFILES.

    'auto' always enables compositional + source-grounded units ('physical', or 'es' with
    Spanish aliases on top of the compositional physical registry).
    """
    if unit_profile not in UNIT_PROFILE_CHOICES:
        raise ValueError(f"unit_profile must be one of {UNIT_PROFILE_CHOICES}, got {unit_profile!r}")
    name = unit_profile
    if name == "auto":
        name = "es" if detect_text_language(claim, *source_texts) == "es" else "physical"
    return name, UNIT_PROFILES[name]

def _resolve_derivation_profile(
    domain_profile: DomainProfile | None,
    unit_profile: str,
    claim: str,
    docs_map: Mapping[str, SourceDocument],
) -> tuple[DomainProfile, str, str]:
    """Return (profile, unit_profile_label, unit_registry_fingerprint).

    An explicitly supplied DomainProfile always wins (its own units are used unchanged).
    Otherwise a default profile is built over the named unit profile.
    """
    source_texts = [d.text for d in docs_map.values()]
    if domain_profile is not None:
        reg = domain_profile.effective_unit_registry()
        if reg.compositional and source_texts and not getattr(reg, "_source_texts", ()):
            from dataclasses import replace as _dc_replace
            try:
                domain_profile = _dc_replace(domain_profile, unit_registry=reg.with_source_units(source_texts))
                reg = domain_profile.effective_unit_registry()
            except TypeError:
                pass
        return domain_profile, f"domain_profile:{domain_profile.profile_id}", digest(reg.describe())
    name, reg = resolve_unit_profile(unit_profile, claim, source_texts)
    if reg.compositional and source_texts:
        reg = reg.with_source_units(source_texts)
    return DomainProfile(profile_id="default", unit_registry=reg), name, digest(reg.describe())
