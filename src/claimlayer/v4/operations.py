"""Controlled, versioned OperationCatalog and calendar/arithmetic executors for v4.

All executable derivation logic lives here (or inside declared v4 verifiers).
Models propose structured plans referencing catalog operation names; Deltoryx
controls operation semantics, validates inputs, and recomputes conclusions
deterministically without executing model-generated code or reading the system clock.
"""
from __future__ import annotations

from calendar import monthrange
from fractions import Fraction
from .precision import rational, display, node_value
from .semantic_identity import value_key
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
import re
from typing import Any, Callable, Mapping, Sequence
import unicodedata

from ..semantic.models import canonical, digest
from .domain_profile import DomainProfile
from .justification import ClaimNode, VERIFIER_FAMILIES
from .vocabulary import STANDARD_UNITS, Unit, UnitRegistry, UnmappedProposal, label_key, normalize_date

CANONICAL_WEEKDAYS_ES: tuple[str, ...] = (
    "lunes",
    "martes",
    "miércoles",
    "jueves",
    "viernes",
    "sábado",
    "domingo",
)

CANONICAL_WEEKDAYS_EN: tuple[str, ...] = (
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
)

_WEEKDAY_ALIASES: dict[str, tuple[int, str]] = {
    # Spanish (canonical + unaccented + common abbreviations)
    "lunes": (0, "es"),
    "lun": (0, "es"),
    "martes": (1, "es"),
    "mar": (1, "es"),
    "miercoles": (2, "es"),
    "mie": (2, "es"),
    "jueves": (3, "es"),
    "jue": (3, "es"),
    "viernes": (4, "es"),
    "vie": (4, "es"),
    "sabado": (5, "es"),
    "sab": (5, "es"),
    "domingo": (6, "es"),
    "dom": (6, "es"),
    # English (canonical + common abbreviations)
    "monday": (0, "en"),
    "mon": (0, "en"),
    "tuesday": (1, "en"),
    "tue": (1, "en"),
    "tues": (1, "en"),
    "wednesday": (2, "en"),
    "wed": (2, "en"),
    "thursday": (3, "en"),
    "thu": (3, "en"),
    "thur": (3, "en"),
    "thurs": (3, "en"),
    "friday": (4, "en"),
    "fri": (4, "en"),
    "saturday": (5, "en"),
    "sat": (5, "en"),
    "sunday": (6, "en"),
    "sun": (6, "en"),
}


def _strip_accents(text: str) -> str:
    norm = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in norm if unicodedata.category(ch) != "Mn")


def normalize_weekday(value: Any) -> tuple[int, str, str] | None:
    """Normalize a Spanish or English weekday string to `(index_0_to_6, canonical_es, lang)`."""
    if not isinstance(value, str):
        return None
    cleaned = _strip_accents(value.strip()).casefold().strip(".,;:()[]{}\"' ")
    if not cleaned:
        return None
    hit = _WEEKDAY_ALIASES.get(cleaned)
    if hit is None:
        return None
    idx, lang = hit
    return idx, CANONICAL_WEEKDAYS_ES[idx], lang


def weekday_name(index: int, lang: str = "es") -> str:
    """Return the canonical weekday name for index `0..6` in `'es'` or `'en'`."""
    idx = index % 7
    return CANONICAL_WEEKDAYS_EN[idx] if lang == "en" else CANONICAL_WEEKDAYS_ES[idx]


def compute_weekday_shift(anchor_weekday: Any, offset_days: int) -> dict[str, Any]:
    """Deterministically shift a weekday by signed `offset_days` across week boundaries."""
    if isinstance(offset_days, bool) or not isinstance(offset_days, int):
        raise ValueError(f"offset_days must be an integer, got {offset_days!r}.")
    norm = normalize_weekday(anchor_weekday)
    if norm is None:
        raise ValueError(f"Unrecognized weekday anchor {anchor_weekday!r}.")
    anchor_idx, anchor_es, lang = norm
    raw_sum = anchor_idx + offset_days
    target_idx = raw_sum % 7
    crossed_week_boundary = raw_sum < 0 or raw_sum >= 7
    return {
        "anchor_weekday": weekday_name(anchor_idx, lang),
        "anchor_weekday_es": anchor_es,
        "anchor_index": anchor_idx,
        "offset_days": offset_days,
        "computed_weekday": weekday_name(target_idx, lang),
        "computed_weekday_es": CANONICAL_WEEKDAYS_ES[target_idx],
        "computed_weekday_en": CANONICAL_WEEKDAYS_EN[target_idx],
        "target_index": target_idx,
        "language": lang,
        "crossed_week_boundary": crossed_week_boundary,
    }


def compute_date_offset(anchor_date: str, offset_days: int) -> dict[str, Any]:
    """Deterministically shift a full ISO `YYYY-MM-DD` date by signed `offset_days`."""
    if isinstance(offset_days, bool) or not isinstance(offset_days, int):
        raise ValueError(f"offset_days must be an integer, got {offset_days!r}.")
    if not isinstance(anchor_date, str) or not anchor_date.strip():
        raise ValueError("anchor_date must be a non-empty ISO date string.")
    iso = normalize_date(anchor_date.strip())
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", iso):
        raise ValueError(f"date_offset requires YYYY-MM-DD granularity, got {anchor_date!r}.")
    d = date.fromisoformat(iso)
    target = d + timedelta(days=offset_days)
    return {
        "anchor_date": d.isoformat(),
        "offset_days": offset_days,
        "computed_date": target.isoformat(),
        "computed_weekday": CANONICAL_WEEKDAYS_ES[target.weekday()],
        "computed_weekday_en": CANONICAL_WEEKDAYS_EN[target.weekday()],
    }


# ---------------------------------------------------------------------------
# Shared numeric, quantity, and date helpers
# ---------------------------------------------------------------------------

def _to_decimal(val: Any) -> Decimal | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, Decimal):
        return val if val.is_finite() else None
    if isinstance(val, (int, float, str)):
        try:
            d = Decimal(str(val).strip())
            return d if d.is_finite() else None
        except (InvalidOperation, ValueError):
            return None
    return None


def _decimal_to_json(val: Decimal) -> int | float | str:
    norm = val.normalize()
    if norm == norm.to_integral_value():
        return int(norm)
    as_float = float(norm)
    try:
        if Decimal(str(as_float)) == norm:
            return as_float
    except (InvalidOperation, ValueError):
        pass
    return format(norm, "f")


def _to_fraction(value):
    if isinstance(value,Fraction):
        return rational(value)
    d = _to_decimal(value)
    return rational(d) if d is not None else None


def _extract_quantity_pair(
    node_or_val: ClaimNode | Mapping[str, Any] | Any,
    default_unit: str | None = None,
) -> tuple[Fraction | None, str | None]:
    if isinstance(node_or_val, ClaimNode):
        val = node_value(node_or_val)
        unit = node_or_val.unit
    elif isinstance(node_or_val, Mapping):
        if "value" in node_or_val and ("unit" in node_or_val or default_unit is not None):
            val = node_or_val.get("value")
            unit = node_or_val.get("unit", default_unit)
        else:
            return None, default_unit
    else:
        return _to_fraction(node_or_val), default_unit

    if isinstance(val, Mapping) and "value" in val:
        return _to_fraction(val.get("value")), val.get("unit") or unit
    return _to_fraction(val), unit


def _convert_to_base_decimal(
    value: Fraction,
    unit_label: str | None,
    registry: UnitRegistry,
) -> tuple[Fraction, str | None, str | None]:
    if not unit_label:
        return value, None, None
    unit_obj = registry.lookup(unit_label)
    base_val = value * rational(unit_obj.factor)
    return base_val, unit_obj.dimension, registry.base(unit_obj.dimension)


def normalize_day_offset(
    node_or_val: ClaimNode | Mapping[str, Any] | Any,
    unit_hint: str | None = None,
    registry: UnitRegistry | None = None,
) -> tuple[int | None, str | None]:
    """Extract an exact integer day offset from a value or ClaimNode.

    Accepts calendar days or weeks (converted x7 via `UnitRegistry`), and rejects
    incommensurable units such as `business_days`, `months`, `years`, or `USD`.
    """
    reg = registry or STANDARD_UNITS
    val, unit = _extract_quantity_pair(node_or_val, default_unit=unit_hint)
    if val is None:
        return None, "NON_NUMERIC_DAY_OFFSET"
    if unit:
        try:
            u_obj = reg.lookup(unit)
        except UnmappedProposal:
            return None, f"INCOMPATIBLE_OFFSET_UNIT:{unit}"
        if u_obj.dimension != "duration_calendar_days":
            return None, f"INCOMPATIBLE_OFFSET_UNIT:{unit}"
        scaled = val * rational(u_obj.factor)
    else:
        scaled = val
    if scaled.denominator != 1:
        return None, "NON_INTEGER_DAY_OFFSET"
    return int(scaled), None


def _parse_date_bounds(raw: Any) -> tuple[date, date, str] | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        iso = normalize_date(raw)
    except ValueError:
        return None
    if re.fullmatch(r"\d{4}", iso):
        y = int(iso)
        return date(y, 1, 1), date(y, 12, 31), "year"
    if re.fullmatch(r"\d{4}-\d{2}", iso):
        y, m = int(iso[:4]), int(iso[5:7])
        last_d = monthrange(y, m)[1]
        return date(y, m, 1), date(y, m, last_d), "month"
    d_part = date.fromisoformat(iso[:10])
    return d_part, d_part, "day"


def _completed_years(start: date, end: date) -> int:
    years = end.year - start.year
    if (end.month, end.day) < (start.month, start.day):
        years -= 1
    return years


def _completed_months(start: date, end: date) -> int:
    months = (end.year - start.year) * 12 + (end.month - start.month)
    if end.day < start.day:
        months -= 1
    return months


# ---------------------------------------------------------------------------
# Controlled Operation Catalog contracts
# ---------------------------------------------------------------------------

ERROR_KINDS: tuple[str, ...] = ("missing_input", "formal_error", "undeclared_rule")


@dataclass(frozen=True)
class OperationOutput:
    """Result emitted by a controlled operation executor."""

    ok: bool
    value: Any = None
    unit: str | None = None
    details: dict[str, Any] = field(default_factory=dict)
    assumptions: tuple[str, ...] = ()
    error_code: str | None = None
    error_kind: str | None = None  # 'missing_input' | 'formal_error' | 'undeclared_rule' | None

    def __post_init__(self) -> None:
        if self.error_kind is not None and self.error_kind not in ERROR_KINDS:
            raise ValueError(f"Unsupported error_kind {self.error_kind!r}; expected one of {ERROR_KINDS}.")
        clean_details = dict(self.details or {})
        if isinstance(self.value, Fraction):
            clean_details['exact_ratio'] = str(rational(self.value))
            object.__setattr__(self, 'value', display(self.value))
        canonical({"value": self.value, "details": clean_details})
        object.__setattr__(self, "details", clean_details)
        object.__setattr__(self, "assumptions", tuple(str(a) for a in (self.assumptions or ())))

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "value": self.value,
            "unit": self.unit,
            "details": dict(self.details),
            "assumptions": list(self.assumptions),
            "error_code": self.error_code,
            "error_kind": self.error_kind,
        }


OperationExecutor = Callable[[Sequence[ClaimNode], Mapping[str, Any], DomainProfile], OperationOutput]


@dataclass(frozen=True)
class OperationSpec:
    """Application-declared executable operation specification."""

    name: str
    version: str
    family: str
    description: str
    inputs: tuple[dict[str, Any], ...]
    output_type: str
    executor: OperationExecutor = field(repr=False, compare=False)
    aliases: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Operation name must be a non-empty string.")
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError("Operation version must be a non-empty string.")
        if self.family not in VERIFIER_FAMILIES or self.family == "open_semantics":
            raise ValueError(f"Controlled operations must belong to a deterministic verifier family, got {self.family!r}.")
        if not callable(self.executor):
            raise TypeError("OperationSpec.executor must be callable.")
        clean_inputs = tuple(dict(i) for i in (self.inputs or ()))
        canonical(clean_inputs)
        object.__setattr__(self, "inputs", clean_inputs)
        object.__setattr__(self, "aliases", tuple(str(a) for a in (self.aliases or ())))

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "family": self.family,
            "description": self.description,
            "inputs": list(self.inputs),
            "output_type": self.output_type,
            "aliases": list(self.aliases),
        }


class OperationCatalog:
    """Immutable-by-copy registry of controlled deterministic derivation operations."""

    def __init__(
        self,
        specs: Sequence[OperationSpec] = (),
        *,
        catalog_id: str = "default",
        version: str = "1.0.0",
    ) -> None:
        self.catalog_id = catalog_id
        self.version = version
        self._specs: dict[str, OperationSpec] = {}
        self._aliases: dict[str, str] = {}
        for spec in specs:
            self.register(spec)

    @staticmethod
    def _norm_op_key(name: str) -> str:
        return label_key(name).replace(" ", "_")

    def register(self, spec: OperationSpec) -> None:
        canon_key = self._norm_op_key(spec.name)
        if canon_key in self._specs:
            raise ValueError(f"Duplicate operation {spec.name!r} in OperationCatalog.")
        self._specs[canon_key] = spec
        self._aliases[canon_key] = canon_key
        for alias in spec.aliases:
            ak = self._norm_op_key(alias)
            if ak in self._aliases and self._aliases[ak] != canon_key:
                raise ValueError(f"Ambiguous operation alias {alias!r}.")
            self._aliases[ak] = canon_key

    def extend(
        self,
        specs: Sequence[OperationSpec],
        *,
        catalog_id: str | None = None,
        version: str | None = None,
    ) -> "OperationCatalog":
        new_cat = OperationCatalog(
            list(self._specs.values()),
            catalog_id=catalog_id or self.catalog_id,
            version=version or self.version,
        )
        for spec in specs:
            new_cat.register(spec)
        return new_cat

    def get(self, name: str) -> OperationSpec | None:
        if not isinstance(name, str) or not name.strip():
            return None
        key = self._aliases.get(self._norm_op_key(name))
        return self._specs.get(key) if key is not None else None

    def has(self, name: str) -> bool:
        return self.get(name) is not None

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(spec.name for spec in self._specs.values()))

    def describe_for_planner(self) -> list[dict[str, Any]]:
        return [self._specs[k].describe() for k in sorted(self._specs)]

    def fingerprint(self) -> str:
        return digest({
            "catalog_id": self.catalog_id,
            "version": self.version,
            "operations": self.describe_for_planner(),
        })

    def execute(
        self,
        operation: str,
        premises: Sequence[ClaimNode],
        parameters: Mapping[str, Any] | None = None,
        domain_profile: DomainProfile | None = None,
    ) -> OperationOutput:
        spec = self.get(operation)
        if spec is None:
            return OperationOutput(
                ok=False,
                error_code=f"UNKNOWN_OPERATION:{operation}",
                error_kind="undeclared_rule",
                details={"operation": operation, "catalog_id": self.catalog_id, "catalog_version": self.version},
            )
        profile = domain_profile or DomainProfile(profile_id="default")
        return spec.executor(tuple(premises), dict(parameters or {}), profile)


# ---------------------------------------------------------------------------
# Controlled Executors
# ---------------------------------------------------------------------------

def _exec_weekday_shift(
    premises: Sequence[ClaimNode],
    parameters: Mapping[str, Any],
    profile: DomainProfile,
) -> OperationOutput:
    if len(premises) == 0:
        return OperationOutput(
            ok=False,
            error_code="MISSING_WEEKDAY_ANCHOR",
            error_kind="missing_input",
        )
    if len(premises) == 1:
        if normalize_weekday(premises[0].value) is not None:
            return OperationOutput(ok=False, error_code="MISSING_WEEKDAY_OFFSET", error_kind="missing_input")
        return OperationOutput(ok=False, error_code="MISSING_WEEKDAY_ANCHOR", error_kind="missing_input")
    if len(premises) > 2:
        return OperationOutput(
            ok=False,
            error_code="TOO_MANY_PREMISES_FOR_WEEKDAY_SHIFT",
            error_kind="formal_error",
            details={"premise_count": len(premises)},
        )

    reg = profile.effective_unit_registry()
    p0, p1 = premises[0], premises[1]
    w0 = normalize_weekday(p0.value)
    w1 = normalize_weekday(p1.value)

    if w0 is not None and w1 is None:
        anchor_node, offset_node = p0, p1
        reordered = False
    elif w1 is not None and w0 is None:
        anchor_node, offset_node = p1, p0
        reordered = True
    elif w0 is None and w1 is None:
        return OperationOutput(
            ok=False,
            error_code="INVALID_OR_MISSING_WEEKDAY_ANCHOR",
            error_kind="missing_input",
            details={"premise_values": [p0.value, p1.value]},
        )
    else:
        return OperationOutput(
            ok=False,
            error_code="MISSING_WEEKDAY_OFFSET",
            error_kind="missing_input",
            details={"premise_values": [p0.value, p1.value]},
        )

    offset_days, off_err = normalize_day_offset(offset_node, registry=reg)
    if offset_days is None:
        err_kind = "formal_error" if (off_err or "").startswith(("INCOMPATIBLE_OFFSET_UNIT", "NON_INTEGER")) else "missing_input"
        return OperationOutput(
            ok=False,
            error_code=off_err or "INVALID_WEEKDAY_OFFSET",
            error_kind=err_kind,
            details={"offset_value": offset_node.value, "offset_unit": offset_node.unit},
        )

    res = compute_weekday_shift(anchor_node.value, offset_days)
    res["anchor_claim_id"] = anchor_node.claim_id
    res["offset_claim_id"] = offset_node.claim_id
    res["value_type"] = "weekday"
    if reordered:
        res["inputs_reordered_by_type"] = True
    return OperationOutput(ok=True, value=res["computed_weekday"], unit=None, details=res)


def _exec_date_offset(
    premises: Sequence[ClaimNode],
    parameters: Mapping[str, Any],
    profile: DomainProfile,
) -> OperationOutput:
    if len(premises) == 0:
        return OperationOutput(ok=False, error_code="MISSING_ANCHOR_DATE", error_kind="missing_input")
    if len(premises) == 1:
        b = _parse_date_bounds(str(premises[0].value or ""))
        if b is not None:
            return OperationOutput(ok=False, error_code="MISSING_DATE_OFFSET", error_kind="missing_input")
        return OperationOutput(ok=False, error_code="MISSING_ANCHOR_DATE", error_kind="missing_input")
    if len(premises) > 2:
        return OperationOutput(ok=False, error_code="TOO_MANY_PREMISES_FOR_DATE_OFFSET", error_kind="formal_error")

    reg = profile.effective_unit_registry()
    p0, p1 = premises[0], premises[1]
    b0 = _parse_date_bounds(p0.value if isinstance(p0.value, str) else "")
    b1 = _parse_date_bounds(p1.value if isinstance(p1.value, str) else "")
    if b0 is not None and b0[2] == "day" and b1 is None:
        anchor_node, offset_node = p0, p1
    elif b1 is not None and b1[2] == "day" and b0 is None:
        anchor_node, offset_node = p1, p0
    else:
        return OperationOutput(
            ok=False,
            error_code="INVALID_OR_MISSING_ANCHOR_DATE",
            error_kind="missing_input" if (b0 is None and b1 is None) else "formal_error",
        )

    offset_days, off_err = normalize_day_offset(offset_node, registry=reg)
    if offset_days is None:
        return OperationOutput(
            ok=False,
            error_code=off_err or "INVALID_DATE_OFFSET",
            error_kind="formal_error",
        )
    res = compute_date_offset(str(anchor_node.value), offset_days)
    res["anchor_claim_id"] = anchor_node.claim_id
    res["offset_claim_id"] = offset_node.claim_id
    res["value_type"] = "date"
    return OperationOutput(ok=True, value=res["computed_date"], unit=None, details=res)


def _exec_temporal_age(
    premises: Sequence[ClaimNode],
    parameters: Mapping[str, Any],
    profile: DomainProfile,
) -> OperationOutput:
    if not premises:
        return OperationOutput(ok=False, error_code="MISSING_BIRTH_DATE", error_kind="missing_input")
    p0 = premises[0]
    start_raw = parameters.get("birth_date") or parameters.get("start_date") or p0.value or p0.valid_from
    end_raw = parameters.get("reference_date") or parameters.get("end_date")
    if end_raw is None and len(premises) >= 2:
        p1 = premises[1]
        end_raw = p1.value if isinstance(p1.value, str) else p1.valid_from
    if end_raw is None:
        return OperationOutput(ok=False, error_code="MISSING_REFERENCE_DATE", error_kind="missing_input")

    sb = _parse_date_bounds(start_raw)
    eb = _parse_date_bounds(end_raw)
    if sb is None or eb is None:
        return OperationOutput(ok=False, error_code="MISSING_OR_UNPARSEABLE_DATES", error_kind="missing_input")
    if sb[0] > eb[1]:
        return OperationOutput(ok=False, error_code="START_DATE_AFTER_REFERENCE_DATE", error_kind="formal_error")
    lo = _completed_years(sb[1], eb[0])
    hi = _completed_years(sb[0], eb[1])
    if lo == hi:
        return OperationOutput(ok=True, value=lo, unit="years", details={"birth_date": start_raw, "reference_date": end_raw})
    return OperationOutput(
        ok=True,
        value={"min": lo, "max": hi},
        unit="years",
        assumptions=(f"coarse_date_granularity:{sb[2]}->{eb[2]}",),
        details={"computed_interval": [lo, hi]},
    )


def _exec_temporal_duration(
    premises: Sequence[ClaimNode],
    parameters: Mapping[str, Any],
    profile: DomainProfile,
) -> OperationOutput:
    if len(premises) < 2:
        return OperationOutput(ok=False, error_code="MISSING_DURATION_DATES", error_kind="missing_input")
    s_raw = parameters.get("start_date") or (premises[0].value if isinstance(premises[0].value, str) else premises[0].valid_from)
    e_raw = parameters.get("end_date") or (premises[1].value if isinstance(premises[1].value, str) else premises[1].valid_from)
    sb = _parse_date_bounds(s_raw)
    eb = _parse_date_bounds(e_raw)
    if sb is None or eb is None:
        return OperationOutput(ok=False, error_code="MISSING_OR_UNPARSEABLE_DATES", error_kind="missing_input")
    if sb[0] > eb[1]:
        return OperationOutput(ok=False, error_code="START_DATE_AFTER_REFERENCE_DATE", error_kind="formal_error")

    unit_hint = str(parameters.get("duration_unit") or parameters.get("unit") or "days").lower().strip()
    if unit_hint in {"month", "months", "mes", "meses"}:
        lo, hi = _completed_months(sb[1], eb[0]), _completed_months(sb[0], eb[1])
        unit_out = "months"
    elif unit_hint in {"year", "years", "año", "años"}:
        lo, hi = _completed_years(sb[1], eb[0]), _completed_years(sb[0], eb[1])
        unit_out = "years"
    else:
        lo, hi = max(0, (eb[0] - sb[1]).days), max(0, (eb[1] - sb[0]).days)
        unit_out = "calendar_days"

    if lo == hi:
        return OperationOutput(ok=True, value=lo, unit=unit_out, details={"start_date": s_raw, "end_date": e_raw})
    return OperationOutput(
        ok=True,
        value={"min": lo, "max": hi},
        unit=unit_out,
        assumptions=(f"coarse_date_granularity:{sb[2]}->{eb[2]}",),
        details={"computed_interval": [lo, hi]},
    )


def _select_additive_unit(
    raw_pairs: Sequence[tuple[Fraction, str | None]],
    expected_dim: str,
    parameters: Mapping[str, Any],
    reg: UnitRegistry,
) -> str:
    """Pick output unit: explicit target_unit -> shared operand unit -> finer operand unit."""
    target_u = parameters.get("target_unit")
    if target_u:
        try:
            tu = reg.lookup(str(target_u))
            if tu.dimension == expected_dim:
                return tu.name
        except UnmappedProposal:
            pass
    canon_objs = [reg.lookup(u) for _, u in raw_pairs if u]
    if canon_objs:
        names = [u.name for u in canon_objs]
        if len(set(names)) == 1:
            return names[0]
        return min(canon_objs, key=lambda u: rational(u.factor)).name
    return reg.base(expected_dim)


def _exec_additive(
    op: str,
    premises: Sequence[ClaimNode],
    parameters: Mapping[str, Any],
    profile: DomainProfile,
) -> OperationOutput:
    if len(premises) < 2:
        return OperationOutput(
            ok=False,
            error_code="SUBTRACTION_REQUIRES_AT_LEAST_TWO_OPERANDS" if op == "sub" else "ADDITION_REQUIRES_AT_LEAST_TWO_OPERANDS",
            error_kind="formal_error",
        )
    reg = profile.effective_unit_registry()
    converted: list[Fraction] = []
    dims: list[str | None] = []
    raw_pairs: list[tuple[Fraction, str | None]] = []
    for p in premises:
        val, unit = _extract_quantity_pair(p)
        if val is None:
            return OperationOutput(
                ok=False,
                error_code="NON_NUMERIC_ARITHMETIC_OPERAND",
                error_kind="formal_error",
                details={"claim_id": p.claim_id, "value": p.value},
            )
        try:
            base_v, dim, _ = _convert_to_base_decimal(val, unit, reg)
        except UnmappedProposal as exc:
            return OperationOutput(
                ok=False,
                error_code=f"UNKNOWN_UNIT:{exc.detail}",
                error_kind="formal_error",
            )
        converted.append(base_v)
        dims.append(dim)
        raw_pairs.append((val, unit))

    non_null_dims = {d for d in dims if d is not None}
    if len(non_null_dims) > 1 or (len(non_null_dims) == 1 and any(d is None for d in dims)):
        return OperationOutput(
            ok=False,
            error_code="ARITHMETIC_INCOMPATIBLE_UNIT_DIMENSIONS",
            error_kind="formal_error",
            details={"premise_dimensions": dims},
        )

    expected_dim = next(iter(non_null_dims), None)
    if op == "add":
        res = sum(converted, rational(0))
    else:
        res = converted[0] - sum(converted[1:], rational(0))

    if expected_dim is not None:
        if op == "sub" and expected_dim == "ratio":
            out_unit: str | None = "percentage_point"
            res_out = res
        elif op == "sub" and expected_dim == "annual_rate":
            out_unit = "percentage_points_per_annum"
            res_out = res
        else:
            out_unit = _select_additive_unit(raw_pairs, expected_dim, parameters, reg)
            res_out = res / rational(reg.lookup(out_unit).factor)
    else:
        out_unit = None
        res_out = res

    return OperationOutput(
        ok=True,
        value=res_out,
        unit=out_unit,
        details={
            "operation": op,
            "operands_base": [str(v) for v in converted],
            "dimension": expected_dim,
            "computed_exact": str(res_out),
            "computed_base": str(res),
        },
    )


def _exec_mul(
    premises: Sequence[ClaimNode],
    parameters: Mapping[str, Any],
    profile: DomainProfile,
) -> OperationOutput:
    if len(premises) < 2:
        return OperationOutput(ok=False, error_code="MULTIPLICATION_REQUIRES_AT_LEAST_TWO_OPERANDS", error_kind="formal_error")
    reg = profile.effective_unit_registry()
    pairs = [_extract_quantity_pair(p) for p in premises]
    if any(v is None for v, _ in pairs):
        return OperationOutput(ok=False, error_code="NON_NUMERIC_ARITHMETIC_OPERAND", error_kind="formal_error")

    dims: list[str | None] = []
    for _, u in pairs:
        if u:
            try:
                dims.append(reg.lookup(u).dimension)
            except UnmappedProposal as exc:
                return OperationOutput(ok=False, error_code=f"UNKNOWN_UNIT:{exc.detail}", error_kind="formal_error")
        else:
            dims.append(None)

    non_rate_dim_entries = [
        (idx, dim, pairs[idx][1])
        for idx, dim in enumerate(dims)
        if dim is not None and not reg.is_rate_or_ratio_dimension(dim)
    ]
    out_unit: str | None = None
    res = rational(1)
    if len(non_rate_dim_entries) > 1:
        from .quantities import dim_signature, mul_signatures, resolve_signature_unit
        sigs = [dim_signature(u, reg) for _, u in pairs]
        combined = mul_signatures(sigs)
        resolved = resolve_signature_unit(combined, reg, allow_dynamic=False)
        if resolved is None:
            return OperationOutput(ok=False, error_code="UNDECLARED_COMPOUND_UNIT", error_kind="formal_error",
                                   details={"dimensions": dims})
        # Preserve legacy exact factor=1 requirement on same-dimension products (e.g. ft * in != ft^2).
        raw_prod = rational(1)
        for raw_v, _ in pairs:
            assert raw_v is not None
            raw_prod = rational(raw_prod * raw_v)
        out_unit, scale_fac = resolved
        if scale_fac != 1 and not any(
            d is not None and (d in ("count", "multiplier", "score_points") or reg.is_rate_or_ratio_dimension(d))
            for d in dims
        ):
            # Allow exact cancellation of distinct dimensions with differing scales (e.g. min * EUR/hour -> EUR)
            # while still rejecting unscaled same-dimension products (e.g. ft * in -> length^2).
            raw_dim_set = {d for d in dims if d is not None}
            if len(raw_dim_set) == 1:
                return OperationOutput(ok=False, error_code="UNDECLARED_COMPOUND_UNIT", error_kind="formal_error",
                                       details={"dimensions": dims})
        res = rational(raw_prod * scale_fac)
        return OperationOutput(
            ok=True,
            value=res,
            unit=out_unit,
            details={"computed_exact": str(res), "dimensions": dims},
        )
    if len(non_rate_dim_entries) == 1:
        _, _, single_u = non_rate_dim_entries[0]
        assert single_u is not None
        out_unit = reg.lookup(single_u).name
        for (raw_v, raw_u), dim in zip(pairs, dims):
            assert raw_v is not None
            if reg.is_rate_or_ratio_dimension(dim) and raw_u:
                factor = reg.rate_factor_to_unitless(raw_u)
                assert factor is not None
                res = rational(res * raw_v * rational(factor))
            else:
                res = rational(res * raw_v)
    elif not any(d is not None for d in dims):
        for raw_v, _ in pairs:
            assert raw_v is not None
            res = rational(res * raw_v)
    else:
        for (raw_v, raw_u), dim in zip(pairs, dims):
            assert raw_v is not None
            if reg.is_rate_or_ratio_dimension(dim) and raw_u:
                factor = reg.rate_factor_to_unitless(raw_u)
                assert factor is not None
                res = rational(res * raw_v * rational(factor))
            else:
                res = rational(res * raw_v)
    return OperationOutput(
        ok=True,
        value=res,
        unit=out_unit,
        details={"computed_exact": str(res), "dimensions": dims},
    )


def _exec_div(
    premises: Sequence[ClaimNode],
    parameters: Mapping[str, Any],
    profile: DomainProfile,
) -> OperationOutput:
    if len(premises) != 2:
        return OperationOutput(ok=False, error_code="DIVISION_REQUIRES_TWO_OPERANDS", error_kind="formal_error")
    reg = profile.effective_unit_registry()
    (n_val, n_unit), (d_val, d_unit) = _extract_quantity_pair(premises[0]), _extract_quantity_pair(premises[1])
    if n_val is None or d_val is None:
        return OperationOutput(ok=False, error_code="NON_NUMERIC_ARITHMETIC_OPERAND", error_kind="formal_error")
    if d_val == 0:
        return OperationOutput(ok=False, error_code="DIVISION_BY_ZERO", error_kind="formal_error")
    try:
        nb, ndim, _ = _convert_to_base_decimal(n_val, n_unit, reg)
        db, ddim, _ = _convert_to_base_decimal(d_val, d_unit, reg)
    except UnmappedProposal as exc:
        return OperationOutput(ok=False, error_code=f"UNKNOWN_UNIT:{exc.detail}", error_kind="formal_error")
    if ndim is not None and ndim == ddim:
        res = nb / db
        target_u = parameters.get("target_unit")
        if target_u and reg.lookup(str(target_u)).dimension == "ratio":
            res = res * rational(100)
            return OperationOutput(ok=True, value=res, unit="percent", details={"computed_exact": str(res)})
        return OperationOutput(ok=True, value=res, unit=None, details={"computed_exact": str(res)})
    if ndim is not None and ddim is None:
        assert n_unit is not None
        res = n_val / d_val
        return OperationOutput(ok=True, value=res, unit=reg.lookup(n_unit).name, details={"computed_exact": str(res)})
    if ddim is not None:
        from .quantities import dim_signature, div_signatures, resolve_signature_unit
        n_sig = dim_signature(n_unit, reg)
        d_sig = dim_signature(d_unit, reg)
        q_sig = div_signatures(n_sig, d_sig)
        resolved = resolve_signature_unit(
            q_sig, reg, preferred=parameters.get("target_unit"), allow_dynamic=False
        )
        if resolved is None:
            return OperationOutput(ok=False, error_code="UNDECLARED_COMPOUND_UNIT", error_kind="formal_error",
                                   details={"dimensions": [ndim, ddim]})
        out_unit, scale_fac = resolved
        res = rational((n_val / d_val) * scale_fac)
        return OperationOutput(ok=True, value=res, unit=out_unit, details={"computed_exact": str(res)})
    res = n_val / d_val
    return OperationOutput(ok=True, value=res, unit=None, details={"computed_exact": str(res)})


def _exec_pct(
    premises: Sequence[ClaimNode],
    parameters: Mapping[str, Any],
    profile: DomainProfile,
) -> OperationOutput:
    if len(premises) != 2:
        return OperationOutput(ok=False, error_code="PERCENTAGE_REQUIRES_BASE_AND_RATE", error_kind="formal_error")
    reg = profile.effective_unit_registry()
    (base_v, base_u), (rate_v, rate_u) = _extract_quantity_pair(premises[0]), _extract_quantity_pair(premises[1])
    if base_v is None or rate_v is None:
        return OperationOutput(ok=False, error_code="NON_NUMERIC_ARITHMETIC_OPERAND", error_kind="formal_error")
    try:
        conv_base, base_dim, base_unit = _convert_to_base_decimal(base_v, base_u, reg)
        if rate_u:
            factor = reg.rate_factor_to_unitless(rate_u)
            if factor is None:
                return OperationOutput(ok=False, error_code="PERCENTAGE_RATE_INVALID_UNIT", error_kind="formal_error")
            rate_factor = rate_v * rational(factor)
        else:
            rate_factor = rate_v if parameters.get("rate_is_fraction") else rate_v / rational(100)
    except UnmappedProposal as exc:
        return OperationOutput(ok=False, error_code=f"UNKNOWN_UNIT:{exc.detail}", error_kind="formal_error")
    res = conv_base * rate_factor
    return OperationOutput(ok=True, value=res, unit=base_unit, details={"computed_exact": str(res)})


def _exec_comparison(
    op: str,
    premises: Sequence[ClaimNode],
    parameters: Mapping[str, Any],
    profile: DomainProfile,
) -> OperationOutput:
    if not premises:
        return OperationOutput(ok=False, error_code="MISSING_COMPARISON_PREMISES", error_kind="missing_input")
    reg = profile.effective_unit_registry()
    l_val, l_unit = _extract_quantity_pair(premises[0])
    if len(premises) >= 2:
        r_val, r_unit = _extract_quantity_pair(premises[1])
    elif "threshold" in parameters:
        r_val, r_unit = _to_fraction(parameters["threshold"]), parameters.get("threshold_unit") or l_unit
    else:
        return OperationOutput(ok=False, error_code="MISSING_COMPARISON_RHS", error_kind="missing_input")
    if l_val is None or r_val is None:
        return OperationOutput(ok=False, error_code="NON_NUMERIC_COMPARISON_OPERANDS", error_kind="formal_error")
    try:
        lb, ldim, _ = _convert_to_base_decimal(l_val, l_unit, reg)
        rb, rdim, _ = _convert_to_base_decimal(r_val, r_unit, reg)
    except UnmappedProposal as exc:
        return OperationOutput(ok=False, error_code=f"UNKNOWN_COMPARISON_UNIT:{exc.detail}", error_kind="formal_error")
    if ldim is not None and rdim is not None and ldim != rdim:
        return OperationOutput(ok=False, error_code="COMPARISON_UNIT_DIMENSION_MISMATCH", error_kind="formal_error")
    equal = value_key(lb) == value_key(rb)
    holds = {
        "eq": equal,
        "ne": not equal,
        "lt": lb < rb,
        "le": lb <= rb,
        "gt": lb > rb,
        "ge": lb >= rb,
    }[op]
    return OperationOutput(
        ok=True,
        value=holds,
        unit=None,
        details={"lhs_base": str(lb), "rhs_base": str(rb), "op": op, "holds": holds},
    )


_TEMPERATURE_AFFINE_PRESETS: dict[tuple[str, str], tuple[Fraction, Fraction, str]] = {
    ("temperature_f", "temperature_c"): (Fraction(5, 9), Fraction(-160, 9), "degF_to_degC"),
    ("temperature_c", "temperature_f"): (Fraction(9, 5), Fraction(32), "degC_to_degF"),
    ("temperature_k", "temperature_c"): (Fraction(1), Fraction(-27315, 100), "degK_to_degC"),
    ("temperature_c", "temperature_k"): (Fraction(1), Fraction(27315, 100), "degC_to_degK"),
    ("temperature_k", "temperature_f"): (Fraction(9, 5), Fraction(-45967, 100), "degK_to_degF"),
    ("temperature_f", "temperature_k"): (Fraction(5, 9), Fraction(45967, 180), "degF_to_degK"),
}


def _parse_finite_rational(raw_val: Any, *, field_name: str, allow_zero: bool = True) -> Fraction:
    if isinstance(raw_val, bool) or raw_val is None:
        raise ValueError(f"Invalid parametric conversion {field_name}: {raw_val!r}")
    if isinstance(raw_val, (int, Decimal, Fraction)):
        rat = rational(raw_val)
    elif isinstance(raw_val, float):
        if raw_val != raw_val or abs(raw_val) == float("inf"):
            raise ValueError(f"Non-finite parametric conversion {field_name}")
        rat = rational(str(raw_val))
    elif isinstance(raw_val, str):
        tok = raw_val.strip()
        if not tok:
            raise ValueError(f"Empty parametric conversion {field_name}")
        if tok.count("/") == 1:
            num_s, den_s = (part.strip() for part in tok.split("/", 1))
            den_r = rational(den_s)
            if den_r == 0:
                raise ValueError(f"Zero denominator in parametric conversion {field_name}")
            rat = rational(rational(num_s) / den_r)
        else:
            rat = rational(tok)
    else:
        raise ValueError(f"Unsupported parametric conversion {field_name} type")
    if not allow_zero and rat == 0:
        raise ValueError("Parametric conversion scale must be non-zero")
    return rat


def resolve_affine_conversion(
    src_u: Unit,
    tgt_u: Unit,
    parameters: Mapping[str, Any],
    registry: UnitRegistry,
) -> dict[str, Any] | None:
    """Resolve a cross-dimension affine/proportional conversion specification `y = scale * x + offset`."""
    if src_u.dimension == tgt_u.dimension:
        return None
    preset = _TEMPERATURE_AFFINE_PRESETS.get((src_u.dimension, tgt_u.dimension))
    if preset is not None:
        s, b, mode = preset
        return {
            "scale": s,
            "offset": b,
            "mode": mode,
            "assumption": None,
            "requires_rule_source": False,
            "details": {"affine_conversion": mode},
        }
    if {src_u.dimension, tgt_u.dimension} == {"molar_conc_meq_l", "amount_conc_mmol_l"}:
        valence = parameters.get("valence")
        if type(valence) is not int or not (1 <= valence <= 4):
            return None
        src_fac = rational(registry.exact_factor(src_u)) if hasattr(registry, "exact_factor") else rational(src_u.factor)
        tgt_fac = rational(registry.exact_factor(tgt_u)) if hasattr(registry, "exact_factor") else rational(tgt_u.factor)
        if src_u.dimension == "molar_conc_meq_l":
            factor = rational(src_fac / (tgt_fac * rational(valence)))
        else:
            factor = rational((src_fac * rational(valence)) / tgt_fac)
        return {
            "scale": factor,
            "offset": Fraction(0),
            "mode": "electrolyte_valence",
            "assumption": f"electrolyte_valence:{valence}",
            "requires_rule_source": False,
            "details": {"valence": valence, "conversion_factor": str(factor)},
        }
    has_scale = parameters.get("scale") is not None
    has_offset = parameters.get("offset") is not None
    if not has_scale and not has_offset:
        return None
    scale_rat = _parse_finite_rational(parameters["scale"], field_name="scale", allow_zero=False) if has_scale else Fraction(1)
    offset_rat = _parse_finite_rational(parameters["offset"], field_name="offset", allow_zero=True) if has_offset else Fraction(0)
    return {
        "scale": scale_rat,
        "offset": offset_rat,
        "mode": "parametric_affine",
        "assumption": None,
        "requires_rule_source": True,
        "details": {
            "affine_conversion": "parametric_affine",
            "parametric_scale": str(scale_rat),
            "parametric_offset": str(offset_rat),
        },
    }


def _exec_unit_conversion(
    premises: Sequence[ClaimNode],
    parameters: Mapping[str, Any],
    profile: DomainProfile,
) -> OperationOutput:
    if len(premises) != 1:
        return OperationOutput(ok=False, error_code="UNIT_CONVERSION_REQUIRES_ONE_PREMISE", error_kind="formal_error")
    target_unit = parameters.get("target_unit")
    if not target_unit:
        return OperationOutput(ok=False, error_code="MISSING_TARGET_UNIT", error_kind="formal_error")
    reg = profile.effective_unit_registry()
    val, src_unit = _extract_quantity_pair(premises[0])
    if val is None or not src_unit:
        return OperationOutput(ok=False, error_code="UNIT_CONVERSION_MISSING_SOURCE_QUANTITY", error_kind="formal_error")
    try:
        src_u = reg.lookup(src_unit)
        tgt_u = reg.lookup(str(target_unit))
    except UnmappedProposal as exc:
        return OperationOutput(ok=False, error_code=f"UNKNOWN_UNIT:{exc.detail}", error_kind="formal_error")
    if src_u.dimension != tgt_u.dimension:
        try:
            spec = resolve_affine_conversion(src_u, tgt_u, parameters, reg)
        except (ValueError, TypeError, ArithmeticError, InvalidOperation) as exc:
            return OperationOutput(
                ok=False,
                error_code="INVALID_PARAMETRIC_CONVERSION",
                error_kind="formal_error",
                details={"reason": str(exc)},
            )
        if spec is None:
            details: dict[str, Any] = {"source_dimension": src_u.dimension, "target_dimension": tgt_u.dimension}
            if {src_u.dimension, tgt_u.dimension} == {"molar_conc_meq_l", "amount_conc_mmol_l"}:
                details["hint"] = (
                    "Supply integer parameters.valence (1 for monovalent ions like Na+/K+/Cl-/HCO3-, "
                    "2 for divalent ions like Ca2+/Mg2+)"
                )
            return OperationOutput(
                ok=False,
                error_code="UNIT_DIMENSION_MISMATCH",
                error_kind="formal_error",
                details=details,
            )
        converted = rational(val) * spec["scale"] + spec["offset"]
        return OperationOutput(
            ok=True,
            value=converted,
            unit=tgt_u.name,
            details={
                "source_value": str(val),
                "source_unit": src_u.name,
                "target_unit": tgt_u.name,
                **spec["details"],
            },
        )
    src_fac = rational(reg.exact_factor(src_u)) if hasattr(reg, "exact_factor") else rational(src_u.factor)
    tgt_fac = rational(reg.exact_factor(tgt_u)) if hasattr(reg, "exact_factor") else rational(tgt_u.factor)
    converted = (rational(val) * src_fac) / tgt_fac
    return OperationOutput(
        ok=True,
        value=converted,
        unit=tgt_u.name,
        details={"source_value": str(val), "source_unit": src_u.name, "target_unit": tgt_u.name},
    )


def _exec_identity(
    premises: Sequence[ClaimNode],
    parameters: Mapping[str, Any],
    profile: DomainProfile,
) -> OperationOutput:
    if len(premises) != 1:
        return OperationOutput(ok=False, error_code="IDENTITY_REQUIRES_ONE_PREMISE", error_kind="missing_input")
    p = premises[0]
    return OperationOutput(
        ok=True,
        value=node_value(p),
        unit=p.unit,
        details={"source_claim_id": p.claim_id},
    )


def _exec_is_present(
    premises: Sequence[ClaimNode],
    parameters: Mapping[str, Any],
    profile: DomainProfile,
) -> OperationOutput:
    if len(premises) < 1:
        return OperationOutput(ok=False, error_code="MISSING_PRESENCE_PREMISE", error_kind="missing_input")
    if len(premises) > 1:
        return OperationOutput(ok=False, error_code="TOO_MANY_PREMISES_FOR_IS_PRESENT", error_kind="formal_error")
    p = premises[0]
    present = p.value is not None and (not isinstance(p.value, str) or p.value.strip() != "")
    return OperationOutput(
        ok=True,
        value=bool(present),
        unit=None,
        details={"source_claim_id": p.claim_id, "present": bool(present)},
    )


def _exec_rule_application(
    premises: Sequence[ClaimNode],
    parameters: Mapping[str, Any],
    profile: DomainProfile,
) -> OperationOutput:
    rule_id = parameters.get("rule_id")
    if not rule_id:
        return OperationOutput(ok=False, error_code="MISSING_RULE_ID", error_kind="undeclared_rule")
    rule = profile.declared_rules.get(str(rule_id))
    if rule is None:
        return OperationOutput(
            ok=False,
            error_code=f"UNDECLARED_RULE:{rule_id}",
            error_kind="undeclared_rule",
            details={"rule_id": str(rule_id)},
        )
    req_ver = parameters.get("rule_version")
    if req_ver is not None and str(req_ver) != rule.version:
        return OperationOutput(
            ok=False,
            error_code=f"RULE_VERSION_MISMATCH:{rule_id}@{req_ver}",
            error_kind="undeclared_rule",
        )
    val = rule.conclusion_template.get("value")
    unit = rule.conclusion_template.get("unit")
    return OperationOutput(
        ok=True,
        value=val,
        unit=unit,
        details={"rule_id": rule.rule_id, "rule_version": rule.version, "rule_kind": rule.kind},
    )


def _count_lines_structural(diff: Mapping[str, Any], parameters: Mapping[str, Any], claim_id: str) -> OperationOutput:
    """Structural count over a diff premise: rows come from the full-patch structure, so headers,
    hunk headers and the 'No newline' marker are classified, never excluded by prefix."""
    scope = parameters.get("scope") or "range"
    if scope not in ("range", "file"):
        return OperationOutput(ok=False, error_code="COUNT_LINES_INVALID_SCOPE", error_kind="formal_error")
    contains = parameters.get("contains")
    files = diff.get("files") or {}
    path = parameters.get("file")
    if path is None:
        if len(diff.get("range_files") or []) != 1:
            return OperationOutput(ok=False, error_code="COUNT_LINES_RANGE_SPANS_FILES", error_kind="formal_error")
        path = diff["range_files"][0]
    if path not in files:
        return OperationOutput(ok=False, error_code="COUNT_LINES_FILE_NOT_IN_PREMISE", error_kind="formal_error")
    fdat = files[path]
    lo, hi = diff["range"]
    side = parameters.get("line_prefix")
    side_inferred = False
    if side in (None, ""):
        # Determined by structure only when the cited range holds a single kind of body line.
        kinds = {r[1] for r in fdat["rows"] if lo <= r[0] <= hi}
        if len(kinds) != 1:
            return OperationOutput(ok=False, error_code="COUNT_LINES_DIFF_REQUIRES_SIDE", error_kind="formal_error")
        side = {"a": "+", "r": "-", "c": " "}[kinds.pop()]
        side_inferred = True
    if side not in ("+", "-", " "):
        return OperationOutput(ok=False, error_code="COUNT_LINES_INVALID_PREFIX", error_kind="formal_error")
    kind = {"+": "a", "-": "r", " ": "c"}[side]
    universe = [r for r in fdat["rows"] if r[1] == kind and (contains is None or contains in r[3])]
    sel = universe if scope == "file" else [r for r in universe if lo <= r[0] <= hi]
    unterminated = sum(1 for r in sel if r[2])
    convention = parameters.get("line_convention") or None
    count_git, count_wc = len(sel), len(sel) - unterminated
    value = count_wc if convention == "wc" else count_git
    return OperationOutput(
        ok=True, value=value, unit="count",
        details={"source_claim_id": claim_id, "structural": True, "document_id": diff.get("document_id"),
                 "file": path, "line_prefix": side, "side_inferred": side_inferred, "scope": scope, "contains": contains,
                 "definition": parameters.get("definition"),
                 "criterion": "declared_definition" if parameters.get("definition") else ("filter" if contains is not None else "structural_lines"),
                 "counted_lines": value, "line_convention": convention,
                 "count_git": count_git, "count_wc": count_wc, "unterminated_lines": unterminated,
                 "convention_sensitive": bool(unterminated) and not convention,
                 "range_covers_file": len(sel) == len(universe), "file_total_observed": len(universe),
                 "truncated": bool(fdat.get("truncation")), "truncation": list(fdat.get("truncation") or []),
                 "file_status": fdat.get("status")},
    )


def _exec_count_lines(
    premises: Sequence[ClaimNode],
    parameters: Mapping[str, Any],
    profile: DomainProfile,
) -> OperationOutput:
    """Count lines of ONE premise (reproducible count by Deltoryx).

    Diff premise (metadata['diff'] present): structural count over the full-patch structure of the
    premise's file. parameters: line_prefix ('+', '-', ' ', required) selects the side; scope
    'range' (cited lines, default) or 'file' (every body line of that side in the file); contains
    (literal) filters lines; line_convention None|'git'|'wc' for lines without trailing newline.

    Plain-text premise: counts the lines of the verified literal quote, optionally filtered by
    line_prefix / contains. No line is excluded by prefix.
    """
    if len(premises) != 1:
        return OperationOutput(ok=False, error_code="COUNT_LINES_REQUIRES_ONE_PREMISE", error_kind="missing_input")
    convention = parameters.get("line_convention")
    if convention not in (None, "", "git", "wc"):
        return OperationOutput(ok=False, error_code="COUNT_LINES_INVALID_CONVENTION", error_kind="formal_error")
    contains = parameters.get("contains")
    if contains is not None and (not isinstance(contains, str) or not contains):
        return OperationOutput(ok=False, error_code="COUNT_LINES_INVALID_CONTAINS", error_kind="formal_error")
    diff = (premises[0].metadata or {}).get("diff")
    if diff:
        return _count_lines_structural(diff, parameters, premises[0].claim_id)
    text = premises[0].text or ""
    prefix = parameters.get("line_prefix")
    if prefix not in (None, "", "+", "-", " "):
        return OperationOutput(ok=False, error_code="COUNT_LINES_INVALID_PREFIX", error_kind="formal_error")
    n = 0
    for line in text.splitlines():
        if prefix and not line.startswith(prefix):
            continue
        if contains is not None and contains not in line:
            continue
        n += 1
    return OperationOutput(
        ok=True, value=n, unit="count",
        details={"source_claim_id": premises[0].claim_id, "structural": False, "line_prefix": prefix,
                 "contains": contains, "definition": parameters.get("definition"),
                 "criterion": "declared_definition" if parameters.get("definition") else ("filter" if contains is not None else "structural_lines"),
                 "counted_lines": n, "line_convention": convention or None,
                 "count_git": n, "count_wc": n, "unterminated_lines": 0, "convention_sensitive": False,
                 "range_covers_file": None, "truncated": False},
    )


def build_default_operation_catalog() -> OperationCatalog:
    """Build the default controlled operation catalog aligned with v4 verifier families."""
    return OperationCatalog(
        [
            OperationSpec(
                name="weekday_shift",
                version="1.0.0",
                family="temporal",
                description=(
                    "Shift a canonical weekday anchor by a signed integer day offset (negative for before/earlier, "
                    "positive for after/later), wrapping across week boundaries modulo 7."
                ),
                inputs=(
                    {"role": "anchor_weekday", "type": "weekday", "required": True},
                    {"role": "offset_days", "type": "integer_quantity", "dimensions": ["duration_calendar_days"], "required": True},
                ),
                output_type="weekday",
                aliases=("day_of_week_shift",),
                executor=_exec_weekday_shift,
            ),
            OperationSpec(
                name="date_offset",
                version="1.0.0",
                family="temporal",
                description="Shift an ISO YYYY-MM-DD anchor date by a signed integer number of calendar days or weeks.",
                inputs=(
                    {"role": "anchor_date", "type": "date", "required": True},
                    {"role": "offset_days", "type": "integer_quantity", "dimensions": ["duration_calendar_days"], "required": True},
                ),
                output_type="date",
                aliases=("calendar_date_shift",),
                executor=_exec_date_offset,
            ),
            OperationSpec(
                name="temporal_age",
                version="1.0.0",
                family="temporal",
                description="Compute completed years between a birth/start date premise and an explicit reference date premise.",
                inputs=(
                    {"role": "birth_date", "type": "date", "required": True},
                    {"role": "reference_date", "type": "date", "required": True},
                ),
                output_type="quantity",
                aliases=("age",),
                executor=_exec_temporal_age,
            ),
            OperationSpec(
                name="temporal_duration",
                version="1.0.0",
                family="temporal",
                description="Compute exact duration (days, months, or years) between two explicit date premises.",
                inputs=(
                    {"role": "start_date", "type": "date", "required": True},
                    {"role": "end_date", "type": "date", "required": True},
                ),
                output_type="quantity",
                aliases=("duration",),
                executor=_exec_temporal_duration,
            ),
            OperationSpec(
                name="sub",
                version="1.0.0",
                family="arithmetic",
                description="Subtract premise[1..] from premise[0] using exact rational arithmetic and compatible UnitRegistry dimensions.",
                inputs=(
                    {"role": "minuend", "type": "number_or_quantity", "required": True},
                    {"role": "subtrahend", "type": "number_or_quantity", "required": True},
                ),
                output_type="number_or_quantity",
                aliases=("subtract", "diff"),
                executor=lambda prems, params, prof: _exec_additive("sub", prems, params, prof),
            ),
            OperationSpec(
                name="add",
                version="1.0.0",
                family="arithmetic",
                description="Add two or more numeric or unit-compatible premises using exact rational arithmetic.",
                inputs=(
                    {"role": "term_0", "type": "number_or_quantity", "required": True},
                    {"role": "term_1", "type": "number_or_quantity", "required": True},
                ),
                output_type="number_or_quantity",
                aliases=("sum",),
                executor=lambda prems, params, prof: _exec_additive("add", prems, params, prof),
            ),
            OperationSpec(
                name="mul",
                version="1.0.0",
                family="arithmetic",
                description="Multiply two or more numeric/rate premises using exact rational arithmetic.",
                inputs=(
                    {"role": "factor_0", "type": "number_or_quantity", "required": True},
                    {"role": "factor_1", "type": "number_or_quantity", "required": True},
                ),
                output_type="number_or_quantity",
                aliases=("multiply", "prod"),
                executor=_exec_mul,
            ),
            OperationSpec(
                name="div",
                version="1.0.0",
                family="arithmetic",
                description="Divide premise[0] by non-zero premise[1] using exact rational arithmetic.",
                inputs=(
                    {"role": "numerator", "type": "number_or_quantity", "required": True},
                    {"role": "denominator", "type": "number_or_quantity", "required": True},
                ),
                output_type="number_or_quantity",
                aliases=("divide", "ratio"),
                executor=_exec_div,
            ),
            OperationSpec(
                name="pct",
                version="1.0.0",
                family="arithmetic",
                description="Apply percentage/rate premise[1] to base quantity premise[0].",
                inputs=(
                    {"role": "base", "type": "number_or_quantity", "required": True},
                    {"role": "rate", "type": "rate_or_number", "required": True},
                ),
                output_type="number_or_quantity",
                aliases=("percentage_of",),
                executor=_exec_pct,
            ),
            OperationSpec(
                name="eq",
                version="1.0.0",
                family="comparison",
                description="Check unit-aligned equality between two premises (or premise and threshold).",
                inputs=(
                    {"role": "lhs", "type": "number_or_quantity", "required": True},
                    {"role": "rhs", "type": "number_or_quantity", "required": True},
                ),
                output_type="boolean",
                executor=lambda prems, params, prof: _exec_comparison("eq", prems, params, prof),
            ),
            OperationSpec(
                name="ne",
                version="1.0.0",
                family="comparison",
                description="Check unit-aligned inequality between two premises (or premise and threshold).",
                inputs=(
                    {"role": "lhs", "type": "number_or_quantity", "required": True},
                    {"role": "rhs", "type": "number_or_quantity", "required": True},
                ),
                output_type="boolean",
                executor=lambda prems, params, prof: _exec_comparison("ne", prems, params, prof),
            ),
            OperationSpec(
                name="lt",
                version="1.0.0",
                family="comparison",
                description="Check unit-aligned strict less-than between premise[0] and premise[1] (or threshold).",
                inputs=(
                    {"role": "lhs", "type": "number_or_quantity", "required": True},
                    {"role": "rhs", "type": "number_or_quantity", "required": True},
                ),
                output_type="boolean",
                executor=lambda prems, params, prof: _exec_comparison("lt", prems, params, prof),
            ),
            OperationSpec(
                name="le",
                version="1.0.0",
                family="comparison",
                description="Check unit-aligned less-than-or-equal between premise[0] and premise[1] (or threshold).",
                inputs=(
                    {"role": "lhs", "type": "number_or_quantity", "required": True},
                    {"role": "rhs", "type": "number_or_quantity", "required": True},
                ),
                output_type="boolean",
                executor=lambda prems, params, prof: _exec_comparison("le", prems, params, prof),
            ),
            OperationSpec(
                name="gt",
                version="1.0.0",
                family="comparison",
                description="Check unit-aligned strict greater-than between premise[0] and premise[1] (or threshold).",
                inputs=(
                    {"role": "lhs", "type": "number_or_quantity", "required": True},
                    {"role": "rhs", "type": "number_or_quantity", "required": True},
                ),
                output_type="boolean",
                executor=lambda prems, params, prof: _exec_comparison("gt", prems, params, prof),
            ),
            OperationSpec(
                name="ge",
                version="1.0.0",
                family="comparison",
                description="Check unit-aligned greater-than-or-equal between premise[0] and premise[1] (or threshold).",
                inputs=(
                    {"role": "lhs", "type": "number_or_quantity", "required": True},
                    {"role": "rhs", "type": "number_or_quantity", "required": True},
                ),
                output_type="boolean",
                executor=lambda prems, params, prof: _exec_comparison("ge", prems, params, prof),
            ),
            OperationSpec(
                name="unit_conversion",
                version="1.0.0",
                family="quantities",
                description="Convert a single premise quantity into parameters['target_unit'] within the same UnitRegistry dimension (or degF <-> degC, or between mEq/L and mmol/L/umol/L when an integer parameters['valence'] in 1..4 is declared for semantic audit).",
                inputs=({"role": "quantity", "type": "quantity", "required": True},),
                output_type="quantity",
                executor=_exec_unit_conversion,
            ),
            OperationSpec(
                name="count_lines",
                version="1.0.0",
                family="arithmetic",
                description="Count lines of one premise. Over a diff premise the count is structural (full-patch hunks): parameters.line_prefix ('+', '-', ' ') selects the side (required), parameters.scope 'range' (cited lines) or 'file' (whole file in the patch), parameters.contains filters lines containing a literal, parameters.definition names a declared count definition, parameters.line_convention ('git' counts a final line without newline, 'wc' does not). A filter chosen by the planner is an interpretation: the count is reproduced but does not by itself establish what is being counted.",
                inputs=({"role": "quoted_block"},),
                output_type="quantity",
                executor=_exec_count_lines,
            ),
            OperationSpec(
                name="identity",
                version="1.0.0",
                family="explicit_logic",
                description="Restate a single grounded premise value unchanged.",
                inputs=({"role": "premise", "type": "any", "required": True},),
                output_type="any",
                executor=_exec_identity,
            ),
            OperationSpec(
                name="is_present",
                version="1.0.0",
                family="explicit_logic",
                description="Return true when a source-grounded premise provides a non-empty value (use to refute false missing-evidence claims at grade A instead of interpreted booleans).",
                inputs=({"role": "grounded_premise", "type": "any", "required": True},),
                output_type="boolean",
                aliases=("exists", "has_value"),
                executor=_exec_is_present,
            ),
            OperationSpec(
                name="rule_application",
                version="1.0.0",
                family="explicit_logic",
                description="Apply a declared versioned rule registered in DomainProfile.declared_rules.",
                inputs=({"role": "premises", "type": "any", "required": True},),
                output_type="any",
                executor=_exec_rule_application,
            ),
        ],
        catalog_id="deltoryx_v4_core",
        version="1.0.0",
    )


DEFAULT_OPERATION_CATALOG = build_default_operation_catalog()
