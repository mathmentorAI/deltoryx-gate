"""Application-declared domain vocabulary: the shared contract between reader and engine.

Free-form keys and ad-hoc unit strings make comparisons depend on a model
reproducing hidden labels verbatim. v4 requires every admitted proposition to
conform to a versioned vocabulary declared by the application. Normalization is
deterministic and limited to declared labels: no similarity matching, no
natural-language parsing and no unit conversion that the registry does not
explicitly define.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation, localcontext
from fractions import Fraction
import re
from typing import Any, Mapping, Sequence

from .normalizers import (
    NORMALIZER_VERSION,
    NormalizationTrace,
    normalize_date_token,
    normalize_percentage,
    normalize_separator_number,
    normalize_time_interval,
    normalize_value_with_provenance,
)
from ..semantic.models import KINDS, canonical, digest, instant, require_string

VALUE_TYPES = frozenset({'quantity', 'number', 'bound', 'boolean', 'enum', 'set', 'list', 'string', 'entity', 'date', 'record'})
BOUND_OPERATORS = frozenset({'lt', 'le', 'gt', 'ge'})
CONDITION_OPERATORS = frozenset({'eq', 'ne', 'lt', 'le', 'gt', 'ge'})
CONDITION_STATUSES = frozenset({'unconditional', 'conditional', 'unknown_condition', 'unrepresentable_condition'})


class UnmappedProposal(ValueError):
    """A proposal cannot be represented in the declared vocabulary."""

    def __init__(self, reason: str, path: str = '', detail: Any = None):
        self.reason, self.path, self.detail = reason, path, detail
        super().__init__(f'{reason} at {path or "/"}' + ('' if detail is None else f': {detail}'))

    def as_dict(self):
        return {'reason': self.reason, 'path': self.path, 'detail': self.detail}


def label_key(text: str) -> str:
    """Canonical key for a declared label: case, spacing, '_' and '-' are not meaningful."""
    return re.sub(r'[\s_\-]+', ' ', text.strip().casefold())


def decimal_text(value: Any, path: str) -> str:
    if type(value) is bool or type(value) not in (int, float, str, Decimal):
        raise UnmappedProposal('number_required', path, value)
    try:
        number = Decimal(str(value))
    except InvalidOperation:
        norm = normalize_separator_number(value) if isinstance(value, str) else None
        if norm is None:
            raise UnmappedProposal('number_required', path, value) from None
        return norm
    if not number.is_finite():
        raise UnmappedProposal('finite_number_required', path, value)
    normalized = number.normalize()
    if normalized == normalized.to_integral_value():
        normalized = normalized.quantize(Decimal(1))
    return format(normalized, 'f')


# ------------------------------------------------------------------- dates
# A date value keeps the precision its source states. Comparing values of different precision, or a local
# time with an instant, is not a contradiction unless no reading of the coarser value can match the finer one.
_LOCAL_SLACK = (timedelta(hours=14), timedelta(hours=12))  # UTC offsets range from -12:00 to +14:00


def normalize_date(value: Any) -> str:
    """Canonical ISO text: YYYY, YYYY-MM, YYYY-MM-DD, YYYY-MM-DDTHH:MM:SS (local) or ...Z (instant)."""
    if not isinstance(value, str):
        raise ValueError('date text required')
    text = value.strip()
    if re.fullmatch(r'\d{4}', text):
        return text
    if re.fullmatch(r'\d{4}-\d{2}', text):
        date(int(text[:4]), int(text[5:7]), 1)
        return text
    if re.fullmatch(r'\d{4}-\d{2}-\d{2}', text):
        return date.fromisoformat(text).isoformat()
    if not re.fullmatch(r'\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:?\d{2})?', text):
        raise ValueError('not an ISO 8601 date')
    moment = datetime.fromisoformat(text.replace('Z', '+00:00').replace(' ', 'T', 1))
    if moment.tzinfo is None:  # local time without offset: kept as stated, never shifted
        return moment.replace(microsecond=0).isoformat()
    return moment.astimezone(timezone.utc).replace(microsecond=0).strftime('%Y-%m-%dT%H:%M:%SZ')


def date_precision(text: str) -> str:
    if len(text) == 4:
        return 'year'
    if len(text) == 7:
        return 'month'
    if len(text) == 10:
        return 'day'
    return 'instant' if text.endswith('Z') else 'local_time'


def _date_span(text: str):
    """(earliest, latest) naive-UTC instants the value can denote, allowing any UTC offset for local values."""
    precision = date_precision(text)
    if precision == 'instant':
        moment = datetime.strptime(text, '%Y-%m-%dT%H:%M:%SZ')
        return moment, moment
    if precision == 'local_time':
        moment = datetime.fromisoformat(text)
        return moment - _LOCAL_SLACK[0], moment + _LOCAL_SLACK[1]
    year = int(text[:4])
    if precision == 'year':
        start, end = datetime(year, 1, 1), datetime(year + 1, 1, 1)
    elif precision == 'month':
        month = int(text[5:7])
        start = datetime(year, month, 1)
        end = datetime(year + (month == 12), month % 12 + 1, 1)
    else:
        start = datetime.fromisoformat(text)
        end = start + timedelta(days=1)
    return start - _LOCAL_SLACK[0], end + _LOCAL_SLACK[1]


def date_relation(a: str, b: str) -> str:
    """'equal' | 'compatible' (one refines the other) | 'unknown' (time zone undecidable) | 'incompatible'."""
    if a == b:
        return 'equal'
    pa, pb = date_precision(a), date_precision(b)
    calendar = {'year', 'month', 'day', 'local_time'}
    if pa in calendar and pb in calendar:
        if pa == pb:
            return 'incompatible'
        coarse, fine = (a, b) if len(a) < len(b) else (b, a)
        return 'compatible' if fine.startswith(coarse) else 'incompatible'
    if pa == pb == 'instant':
        return 'incompatible'
    local, moment = (a, b) if pb == 'instant' else (b, a)
    start, end = _date_span(local)
    instant_value = datetime.strptime(moment, '%Y-%m-%dT%H:%M:%SZ')
    if not start <= instant_value <= end:
        return 'incompatible'
    if date_precision(local) != 'local_time' and moment.startswith(local):
        return 'compatible'  # the instant falls inside the stated calendar period in UTC as well
    return 'unknown'


def _text_relation(a: str, b: str) -> str:
    ta, tb = normalize_time_interval(a), normalize_time_interval(b)
    if ta is not None and tb is not None:
        return 'equal' if ta == tb else 'incompatible'
    ka, kb = label_key(a), label_key(b)
    if ka == kb:
        return 'equal'
    short, long_ = (ka, kb) if len(ka) <= len(kb) else (kb, ka)
    if short and re.search(r'(?<!\w)' + re.escape(short) + r'(?!\w)', long_):
        return 'compatible'  # one names the other more fully ('Ridgeline' / 'Ridgeline Capital Advisors LLC')
    return 'incompatible'


def value_relation(spec: 'FieldSpec', a: Any, b: Any) -> str:
    """Relation between two canonical values of one schema; used only where single values would conflict.

    'equal', 'compatible' (one value states the other less precisely or less fully), 'unknown' (cannot be
    decided without information the values do not carry) or 'incompatible'."""
    if canonical(a) == canonical(b):
        return 'equal'
    if spec.type == 'date' and isinstance(a, str) and isinstance(b, str):
        return date_relation(a, b)
    if spec.type in {'string', 'entity'} and isinstance(a, str) and isinstance(b, str):
        return _text_relation(a, b)
    if spec.type == 'set' and isinstance(a, list) and isinstance(b, list):
        return 'compatible' if set(a) <= set(b) or set(b) <= set(a) else 'incompatible'
    if spec.type == 'list' and isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return 'incompatible'
        if not a:
            return 'equal'
        if spec.element is not None:
            relations = [value_relation(spec.element, ai, bi) for ai, bi in zip(a, b)]
        else:
            relations = ['equal' if canonical(ai) == canonical(bi) else 'incompatible' for ai, bi in zip(a, b)]
        for verdict in ('incompatible', 'unknown', 'compatible'):
            if verdict in relations:
                return verdict
        return 'equal'
    if spec.type == 'record' and isinstance(a, dict) and isinstance(b, dict):
        relations = []
        for name, child in spec.fields:
            if name in a and name in b:
                relations.append(value_relation(child, a[name], b[name]))
        for verdict in ('incompatible', 'unknown', 'compatible'):
            if verdict in relations:
                return verdict
        return 'equal' if relations else 'unknown'
    return 'incompatible'


@dataclass(frozen=True)
class Unit:
    """A declared unit. value_in_base = value * factor within one dimension."""
    name: str
    dimension: str
    factor: str = '1'
    aliases: tuple[str, ...] = ()

    def __post_init__(self):
        require_string(self.name, 'unit name')
        require_string(self.dimension, 'unit dimension')
        if Decimal(self.factor) <= 0:
            raise ValueError('Unit factors must be positive')


_NON_COMPOSITIONAL_DIMENSIONS = frozenset({
    'ratio', 'multiplier', 'score_points', 'count',
    'ratio_difference', 'annual_rate', 'annual_rate_difference',
})
_SI_PREFIX_EXPONENTS: tuple[tuple[str, int], ...] = (
    ('mc', -6),
    ('p', -12),
    ('n', -9),
    ('u', -6),
    ('µ', -6),
    ('μ', -6),
    ('m', -3),
    ('c', -2),
    ('d', -1),
    ('k', 3),
    ('M', 6),
    ('G', 9),
)
_SI_STEM_CANON: dict[str, str] = {
    'g': 'g',
    'm': 'm',
    'L': 'L',
    'l': 'L',
    's': 's',
}
_SI_WORD_PREFIXES: tuple[tuple[str, int], ...] = (
    ('femto', -15),
    ('pico', -12),
    ('nano', -9),
    ('micro', -6),
    ('milli', -3),
    ('centi', -2),
    ('deci', -1),
    ('kilo', 3),
)
_SI_WORD_STEM_CANON: dict[str, str] = {
    'gram': 'g', 'grams': 'g',
    'liter': 'L', 'liters': 'L', 'litre': 'L', 'litres': 'L',
    'meter': 'm', 'meters': 'm', 'metre': 'm', 'metres': 'm',
    'second': 's', 'seconds': 's',
}
_OPAQUE_STOPWORDS = frozenset({
    'a', 'an', 'and', 'are', 'as', 'at', 'by', 'con', 'de', 'el', 'en',
    'for', 'in', 'is', 'la', 'las', 'los', 'no', 'o', 'of', 'on', 'or',
    'para', 'per', 'por', 'sin', 'the', 'to', 'un', 'una', 'was', 'were',
    'with', 'y', 'yes', 'not',
})
_COMP_ALLOWED_CHARS_RE = re.compile(r'^[A-Za-z0-9µμ°%$€£\^*/·⋅×²³⁴⁻¹⁻²⁻³()\s._-]+$')
_COMP_ATOM_RE = re.compile(
    r'^([A-Za-zµμ°%$€£][A-Za-z0-9µμ°._-]*?)(?:\^(-?[1-6])|(?<=[A-Za-zµμ])([2-6]))?$'
)
_COMP_TEN_POW_RE = re.compile(r'^(?:[x×]\s*)?10\^(-?\d{1,2})$')
_OPAQUE_LABEL_RE = re.compile(r'^[A-Za-zµμ°][A-Za-z0-9µμ°/%^._-]{0,23}$')


def _decimal_factor_str(frac: Fraction) -> str:
    """Format a Fraction as a Decimal-compatible string without losing exact powers of 10."""
    if frac == 0:
        return '0'
    sign = '-' if frac < 0 else ''
    frac = abs(frac)
    if frac.denominator == 1:
        return sign + str(frac.numerator)
    d = frac.denominator
    twos = 0
    fives = 0
    while d % 2 == 0:
        d //= 2
        twos += 1
    while d % 5 == 0:
        d //= 5
        fives += 1
    if d == 1:
        scale_exp = max(twos, fives)
        dec = (Decimal(frac.numerator) * (Decimal(10) ** scale_exp) / Decimal(frac.denominator)).scaleb(-scale_exp)
        norm = dec.normalize()
        if norm == norm.to_integral_value():
            norm = norm.quantize(Decimal(1))
        return sign + format(norm, 'f')
    with localcontext() as ctx:
        ctx.prec = 28
        dec = Decimal(frac.numerator) / Decimal(frac.denominator)
    return sign + format(dec.normalize(), 'f')


class UnitRegistry:
    def __init__(
        self,
        units=(),
        *,
        compositional: bool = False,
        source_texts: Sequence[str] = (),
        exact_factors: Mapping[str, Fraction] | None = None,
    ):
        self._units: dict[str, Unit] = {}
        self._labels: dict[str, str] = {}
        self._base: dict[str, str] = {}
        self._compositional = bool(compositional)
        self._source_texts: tuple[str, ...] = tuple(
            t for t in source_texts if isinstance(t, str) and t
        )
        self._dynamic_units: dict[str, Unit] = {}
        self._dynamic_bases: dict[str, str] = {}
        self._exact_factors: dict[str, Fraction] = {}
        self._predeclared_sigs: dict[str, tuple[tuple[tuple[str, int], ...], Fraction]] | None = None
        self._sig_to_units: dict[tuple[tuple[str, int], ...], list[tuple[Unit, Fraction]]] | None = None
        self._sig_to_unique_dim: dict[tuple[tuple[str, int], ...], str | None] | None = None
        self._sig_fac_to_unit: dict[tuple[tuple[tuple[str, int], ...], Fraction], Unit | None] | None = None
        for unit in units:
            self.add(unit)
        if exact_factors:
            for uname, fac in exact_factors.items():
                if uname in self._units:
                    self._exact_factors[uname] = Fraction(fac)
            self._predeclared_sigs = None

    @property
    def compositional(self) -> bool:
        return self._compositional

    def add(self, unit: Unit):
        if unit.name in self._units:
            raise ValueError(f'Duplicate unit {unit.name}')
        for label in (unit.name, *unit.aliases):
            key = label_key(label)
            if key in self._labels and self._labels[key] != unit.name:
                raise ValueError(f'Ambiguous unit label {label!r}')
            self._labels[key] = unit.name
        self._units[unit.name] = unit
        self._exact_factors[unit.name] = Fraction(Decimal(unit.factor))
        if Decimal(unit.factor) == 1:
            if unit.dimension in self._base and self._base[unit.dimension] != unit.name:
                raise ValueError(f'Two base units for dimension {unit.dimension}')
            self._base[unit.dimension] = unit.name
        self._predeclared_sigs = None

    def extend(
        self,
        units,
        *,
        compositional: bool | None = None,
        override_units: Sequence[Unit] = (),
        exact_factors: Mapping[str, Fraction] | None = None,
    ):
        comp = self._compositional if compositional is None else bool(compositional)
        overridden_names = {u.name for u in override_units}
        base_units = [u for u in self._units.values() if u.name not in overridden_names]
        base_units.extend(override_units)
        inherited_exact = {
            k: v for k, v in self._exact_factors.items()
            if k in self._units and k not in overridden_names
        }
        if exact_factors:
            inherited_exact.update({k: Fraction(v) for k, v in exact_factors.items()})
        registry = UnitRegistry(
            base_units,
            compositional=comp,
            source_texts=self._source_texts,
            exact_factors=inherited_exact,
        )
        for unit in units:
            registry.add(unit)
        if exact_factors:
            for uname, fac in exact_factors.items():
                if uname in registry._units:
                    registry._exact_factors[uname] = Fraction(fac)
            registry._predeclared_sigs = None
        return registry

    def with_aliases(self, aliases: Mapping[str, tuple[str, ...]]) -> 'UnitRegistry':
        """Return a NEW registry whose units carry extra labels. Names, dimensions and
        factors are unchanged, and the receiver (and its fingerprint) is not modified."""
        unknown = sorted(set(aliases) - set(self._units))
        if unknown:
            raise ValueError(f'Aliases given for undeclared units: {unknown}')
        units = []
        for name, unit in self._units.items():
            extra = tuple(a for a in aliases.get(name, ()) if a not in unit.aliases)
            units.append(replace(unit, aliases=unit.aliases + extra) if extra else unit)
        static_exact = {k: v for k, v in self._exact_factors.items() if k in self._units}
        return UnitRegistry(
            units,
            compositional=self._compositional,
            source_texts=self._source_texts,
            exact_factors=static_exact,
        )

    def with_source_units(self, source_texts: Sequence[str]) -> 'UnitRegistry':
        """Return a registry view sharing static units while anchoring opaque case units in source_texts."""
        static_exact = {k: v for k, v in self._exact_factors.items() if k in self._units}
        return UnitRegistry(
            self._units.values(),
            compositional=self._compositional,
            source_texts=source_texts,
            exact_factors=static_exact,
        )

    def exact_factor(self, unit_or_name: Unit | str) -> Fraction:
        name = unit_or_name.name if isinstance(unit_or_name, Unit) else str(unit_or_name)
        if name in self._exact_factors:
            return self._exact_factors[name]
        u = unit_or_name if isinstance(unit_or_name, Unit) else self.lookup(name)
        return Fraction(Decimal(u.factor))

    def _split_top_level(self, text: str, sep: str) -> list[str]:
        parts: list[str] = []
        depth = 0
        start = 0
        for idx, ch in enumerate(text):
            if ch == '(':
                depth += 1
            elif ch == ')':
                depth -= 1
                if depth < 0:
                    return []
            elif ch == sep and depth == 0:
                parts.append(text[start:idx])
                start = idx + 1
        if depth != 0:
            return []
        parts.append(text[start:])
        return parts

    def _resolve_atom_base(self, atom: str) -> tuple[str, Fraction] | None:
        key = label_key(atom)
        if key in self._labels:
            u = self._units[self._labels[key]]
            if u.dimension in _NON_COMPOSITIONAL_DIMENSIONS:
                return None
            if '/' in u.name or '*' in u.name:
                return None
            return u.name, self.exact_factor(u)
        # Try case-sensitive SI prefix + core SI stem ('g', 'm', 'L'/'l', 's')
        for pref, exp in _SI_PREFIX_EXPONENTS:
            if atom.startswith(pref) and len(atom) > len(pref):
                stem_raw = atom[len(pref):]
                stem_canon = _SI_STEM_CANON.get(stem_raw)
                if stem_canon and label_key(stem_canon) in self._labels:
                    stem_u = self._units[self._labels[label_key(stem_canon)]]
                    if '/' not in stem_u.name and '*' not in stem_u.name:
                        return stem_u.name, (Fraction(10) ** exp) * self.exact_factor(stem_u)
        if self._compositional:
            atom_low = atom.casefold()
            for pref, exp in _SI_WORD_PREFIXES:
                if atom_low.startswith(pref) and len(atom_low) > len(pref):
                    stem_canon = _SI_WORD_STEM_CANON.get(atom_low[len(pref):])
                    if stem_canon and label_key(stem_canon) in self._labels:
                        stem_u = self._units[self._labels[label_key(stem_canon)]]
                        if '/' not in stem_u.name and '*' not in stem_u.name:
                            return stem_u.name, (Fraction(10) ** exp) * self.exact_factor(stem_u)
        return None

    def _expand_predeclared_expr(self, name: str) -> tuple[tuple[tuple[str, int], ...], Fraction, bool] | None:
        """Expand a predeclared unit into atomic dimensions and factor; flag dimension cancellations."""
        u = self._units[name]
        if u.dimension in _NON_COMPOSITIONAL_DIMENSIONS:
            return None
        if '/' not in u.name and '*' not in u.name:
            return ((u.dimension, 1),), self.exact_factor(u), False
        powers: Counter[str] = Counter()
        factor = Fraction(1)
        seen_dims: dict[str, int] = {}
        for i, part in enumerate(u.name.split('/')):
            sign = 1 if i == 0 else -1
            for raw_term in part.split('*'):
                term = raw_term.strip()
                if i == 0 and term == '1':
                    continue
                m = _COMP_ATOM_RE.fullmatch(term)
                if not m:
                    return None
                base_res = self._resolve_atom_base(m.group(1))
                if base_res is None:
                    return None
                comp_name, comp_fac = base_res
                comp_u = self._units[comp_name]
                exp_val = sign * int(m.group(2) or m.group(3) or 1)
                if comp_u.dimension in seen_dims and seen_dims[comp_u.dimension] * exp_val < 0:
                    seen_dims[comp_u.dimension] = 0
                elif comp_u.dimension not in seen_dims:
                    seen_dims[comp_u.dimension] = exp_val
                powers[comp_u.dimension] += exp_val
                factor *= comp_fac ** exp_val
        cancelled = any(v == 0 for v in seen_dims.values())
        sig = tuple(sorted((d, e) for d, e in powers.items() if e))
        return sig, factor, cancelled

    def _ensure_sig_index(self) -> None:
        if self._predeclared_sigs is not None:
            return
        pre_sigs: dict[str, tuple[tuple[tuple[str, int], ...], Fraction]] = {}
        sig_to_units: dict[tuple[tuple[str, int], ...], list[tuple[Unit, Fraction]]] = {}
        sig_to_dim: dict[tuple[tuple[str, int], ...], str | None] = {}
        sig_fac_to_unit: dict[tuple[tuple[tuple[str, int], ...], Fraction], Unit | None] = {}
        for unit in self._units.values():
            expanded = self._expand_predeclared_expr(unit.name)
            if expanded is None:
                continue
            sig, fac, cancelled = expanded
            if not sig:
                continue
            pre_sigs[unit.name] = (sig, fac)
            sig_to_units.setdefault(sig, []).append((unit, fac))
            if not cancelled:
                prev_dim = sig_to_dim.get(sig, unit.dimension)
                sig_to_dim[sig] = unit.dimension if prev_dim == unit.dimension else None
                key = (sig, fac)
                sig_fac_to_unit[key] = None if key in sig_fac_to_unit else unit
        self._predeclared_sigs = pre_sigs
        self._sig_to_units = sig_to_units
        self._sig_to_unique_dim = sig_to_dim
        self._sig_fac_to_unit = sig_fac_to_unit

    def _parse_expr_factors(self, raw_expr: str) -> tuple[Counter[str], Fraction, list[str], bool] | None:
        text = raw_expr.strip()
        for src, dst in (('²', '^2'), ('³', '^3'), ('⁴', '^4'), ('⁻¹', '^-1'), ('⁻²', '^-2'), ('⁻³', '^-3'), ('·', '*'), ('⋅', '*')):
            text = text.replace(src, dst)
        text = re.sub(r'\s+per\s+', '/', text, flags=re.IGNORECASE)
        slash_parts = self._split_top_level(text, '/')
        if not slash_parts or len(slash_parts) > 4:
            return None
        powers: Counter[str] = Counter()
        total_factor = Fraction(1)
        canon_parts: list[str] = []
        has_power_or_slash = len(slash_parts) > 1 or '*' in text or '^' in text

        def _consume(segment: str, sign: int, seg_idx: int) -> list[str] | None:
            nonlocal total_factor, has_power_or_slash
            s = segment.strip()
            if seg_idx == 0 and s in ('', '1'):
                return ['1']
            if s.startswith('(') and s.endswith(')'):
                s = s[1:-1].strip()
                has_power_or_slash = True
            if not s:
                return None
            star_parts = self._split_top_level(s, '*')
            if not star_parts:
                return None
            out_terms: list[str] = []
            for raw_t in star_parts:
                t = raw_t.strip()
                if not t:
                    return None
                if t.startswith('(') and t.endswith(')'):
                    t = t[1:-1].strip()
                m_pow10 = _COMP_TEN_POW_RE.fullmatch(t)
                if m_pow10:
                    exp10 = int(m_pow10.group(1))
                    if abs(exp10) > 12:
                        return None
                    total_factor *= (Fraction(10) ** exp10) ** sign
                    out_terms.append(f'10^{exp10}')
                    has_power_or_slash = True
                    continue
                m_atom = _COMP_ATOM_RE.fullmatch(t)
                if not m_atom:
                    return None
                atom_tok = m_atom.group(1)
                exp_str = m_atom.group(2) or m_atom.group(3)
                local_exp = int(exp_str) if exp_str else 1
                if abs(local_exp) > 6:
                    return None
                if exp_str:
                    has_power_or_slash = True
                atom_key = label_key(atom_tok)
                self._ensure_sig_index()
                assert self._predeclared_sigs is not None
                if atom_key in self._labels and self._labels[atom_key] in self._predeclared_sigs:
                    pname = self._labels[atom_key]
                    p_sig, p_fac = self._predeclared_sigs[pname]
                    eff_exp = sign * local_exp
                    for dim_k, dim_e in p_sig:
                        powers[dim_k] += dim_e * eff_exp
                    total_factor *= p_fac ** eff_exp
                    out_terms.append(pname if local_exp == 1 else f'{pname}^{local_exp}')
                    continue
                base_res = self._resolve_atom_base(atom_tok)
                if (
                    base_res is None
                    and sign == -1
                    and len(slash_parts) >= 2
                    and self._compositional
                    and self._source_texts
                    and atom_tok.isalpha()
                    and len(atom_tok) >= 2
                ):
                    opaque_den = self._lookup_source_opaque_unit(atom_tok)
                    if opaque_den is not None:
                        self._dynamic_units.setdefault(label_key(opaque_den.name), opaque_den)
                        self._exact_factors.setdefault(opaque_den.name, Fraction(1))
                        powers[opaque_den.dimension] += sign * local_exp
                        out_terms.append(opaque_den.name if local_exp == 1 else f'{opaque_den.name}^{local_exp}')
                        continue
                if base_res is None:
                    return None
                comp_name, comp_fac = base_res
                comp_u = self._units[comp_name]
                eff_exp = sign * local_exp
                powers[comp_u.dimension] += eff_exp
                total_factor *= comp_fac ** eff_exp
                # Keep explicit SI-prefixed spelling (e.g. 'cm', 'ng', 'km') intact.
                canon_atom = comp_name if comp_fac == Fraction(Decimal(comp_u.factor)) else atom_tok
                out_terms.append(canon_atom if local_exp == 1 else f'{canon_atom}^{local_exp}')
            return out_terms

        for idx, seg in enumerate(slash_parts):
            seg_terms = _consume(seg, 1 if idx == 0 else -1, idx)
            if seg_terms is None:
                return None
            joined = '*'.join(seg_terms) if len(seg_terms) == 1 else ('(' + '*'.join(seg_terms) + ')' if idx > 0 else '*'.join(seg_terms))
            canon_parts.append(joined)
        return powers, total_factor, canon_parts, has_power_or_slash

    def _parse_compositional_unit(self, label: str) -> tuple[Unit, Fraction, tuple[tuple[str, int], ...]] | None:
        if not self._compositional or not isinstance(label, str):
            return None
        clean = label.strip()
        if not clean or len(clean) > 64 or not _COMP_ALLOWED_CHARS_RE.fullmatch(clean):
            return None
        parsed = self._parse_expr_factors(clean)
        if parsed is None:
            return None
        powers, total_factor, canon_parts, _ = parsed
        sig = tuple(sorted((d, e) for d, e in powers.items() if e))
        if not sig:
            return None
        self._ensure_sig_index()
        assert self._sig_fac_to_unit is not None and self._sig_to_unique_dim is not None and self._sig_to_units is not None
        exact_pre = self._sig_fac_to_unit.get((sig, total_factor))
        if exact_pre is not None:
            return exact_pre, self.exact_factor(exact_pre), sig

        canon_name = '/'.join(canon_parts)
        existing_dim = self._sig_to_unique_dim.get(sig)
        if existing_dim is not None:
            base_name = self._base.get(existing_dim)
            if base_name and base_name in self._predeclared_sigs:
                _, base_atomic_fac = self._predeclared_sigs[base_name]
                rel_factor = total_factor / base_atomic_fac
                u = Unit(canon_name, existing_dim, _decimal_factor_str(rel_factor))
                return u, rel_factor, sig

        comp_dim = 'dim:' + '*'.join(f'{d}^{e}' if e != 1 else d for d, e in sig)
        base_num = '*'.join(
            self.base(d) if e == 1 else f'{self.base(d)}^{e}'
            for d, e in sig if e > 0 and d in self._base
        ) or '1'
        base_den_terms = [
            self.base(d) if e == -1 else f'{self.base(d)}^{-e}'
            for d, e in sig if e < 0 and d in self._base
        ]
        if base_den_terms:
            den_str = base_den_terms[0] if len(base_den_terms) == 1 else '(' + '*'.join(base_den_terms) + ')'
            base_name = f'{base_num}/{den_str}'
        else:
            base_name = base_num
        self._dynamic_bases.setdefault(comp_dim, base_name)
        u = Unit(canon_name, comp_dim, _decimal_factor_str(total_factor))
        return u, total_factor, sig

    def _lookup_source_opaque_unit(self, label: str) -> Unit | None:
        if not self._compositional or not self._source_texts or not isinstance(label, str):
            return None
        clean = label.strip()
        if not clean or not _OPAQUE_LABEL_RE.fullmatch(clean):
            return None
        canon = clean.replace('µ', 'u').replace('μ', 'u')
        if canon.casefold() in _OPAQUE_STOPWORDS:
            return None
        norm_sources = [s.replace('µ', 'u').replace('μ', 'u') for s in self._source_texts]
        esc = re.escape(canon)
        num_bound_pat = re.compile(
            r'(?<![0-9.])[-+]?\d+(?:,\d{3})*(?:\.\d+)?\s*' + esc + r'(?![A-Za-z0-9_])'
        )
        decl_pat = re.compile(
            r'(?:\b(?:in|units?\s+(?:of|is|are))\s+' + esc + r'(?![A-Za-z0-9_])|\(\s*' + esc + r'\s*\))'
        )
        if any(num_bound_pat.search(norm_src) or decl_pat.search(norm_src) for norm_src in norm_sources):
            dim = f'opaque:{label_key(canon)}'
            if (
                canon.isalpha()
                and len(canon) >= 4
                and canon.endswith('s')
                and not canon.endswith(('ss', 'us', 'is'))
            ):
                stem = canon[:-1]
                stem_esc = re.escape(stem)
                if any(
                    re.search(r'(?:\bper\s+' + stem_esc + r'|/\s*' + stem_esc + r')(?![A-Za-z0-9_])', ns, re.IGNORECASE)
                    for ns in norm_sources
                ):
                    dim = f'opaque:{label_key(stem)}'
            self._dynamic_bases.setdefault(dim, canon)
            return Unit(clean, dim, '1')
        # Minimal regular singular/plural + explicit 'per <unit>' / '/<unit>' anchoring for source nouns
        if canon.isalpha() and len(canon) >= 2 and not canon.endswith(('ss', 'us', 'is')):
            stem = canon[:-1] if (len(canon) >= 4 and canon.endswith('s')) else canon
            stem_esc = re.escape(stem)
            plural_num_pat = re.compile(
                r'(?<![0-9.])[-+]?\d+(?:,\d{3})*(?:\.\d+)?\s*' + stem_esc + r's?(?![A-Za-z0-9_])',
                re.IGNORECASE,
            )
            per_pat = re.compile(
                r'(?:\bper\s+' + stem_esc + r's?|/\s*' + stem_esc + r's?)(?![A-Za-z0-9_])',
                re.IGNORECASE,
            )
            if any(plural_num_pat.search(ns) or per_pat.search(ns) for ns in norm_sources):
                # Avoid matching when the exact surface word is only a common non-unit token unless
                # paired with a number or 'per' rate phrase AND it doesn't collide with an existing registered unit.
                if label_key(stem) in self._labels:
                    return None
                dim = f'opaque:{label_key(stem)}'
                self._dynamic_bases.setdefault(dim, stem)
                return Unit(clean, dim, '1')
        return None

    def resolve_optional(self, label: str | None) -> Unit | None:
        if not isinstance(label, str) or not label.strip():
            return None
        try:
            return self.lookup(label)
        except UnmappedProposal:
            return None

    def dimensional_signature(self, label: str | None) -> tuple[tuple[tuple[str, int], ...], Fraction]:
        """Return canonical atomic (sig, atomic_factor) for product_scale / resolve_exact_product_unit."""
        if not label:
            return (), Fraction(1)
        u = self.lookup(label)
        if u.dimension == 'ratio':
            return (), self.exact_factor(u) / Fraction(100)
        if u.dimension in ('multiplier', 'score_points', 'count'):
            return (), self.exact_factor(u)
        self._ensure_sig_index()
        assert self._predeclared_sigs is not None
        if u.name in self._predeclared_sigs:
            return self._predeclared_sigs[u.name]
        parsed = self._parse_compositional_unit(label)
        if parsed is not None:
            _, _, sig = parsed
            raw_parsed = self._parse_expr_factors(label)
            if raw_parsed is not None:
                return sig, raw_parsed[1]
        return ((u.dimension, 1),), self.exact_factor(u)

    def lookup(self, label: str | None, path: str = 'unit') -> Unit:
        if not isinstance(label, str) or not label.strip():
            raise UnmappedProposal('unit_required', path, label)
        key = label_key(label)
        name = self._labels.get(key)
        if name is not None:
            return self._units[name]
        if key in self._dynamic_units:
            return self._dynamic_units[key]
        if self._compositional:
            parsed = self._parse_compositional_unit(label)
            if parsed is not None:
                unit, exact_fac, _ = parsed
                self._dynamic_units[key] = unit
                self._dynamic_units.setdefault(label_key(unit.name), unit)
                self._exact_factors.setdefault(unit.name, exact_fac)
                return unit
            opaque = self._lookup_source_opaque_unit(label)
            if opaque is not None:
                self._dynamic_units[key] = opaque
                self._exact_factors.setdefault(opaque.name, Fraction(1))
                return opaque
        raise UnmappedProposal('unknown_unit', path, label)

    def base(self, dimension: str) -> str:
        if dimension in self._base:
            return self._base[dimension]
        if dimension in self._dynamic_bases:
            return self._dynamic_bases[dimension]
        raise ValueError(f'Dimension {dimension} has no declared base unit')

    def to_base(self, value: Any, label: str, path: str) -> tuple[str, str]:
        unit = self.lookup(label, path)
        fac = self.exact_factor(unit)
        if fac == Fraction(Decimal(unit.factor)):
            number = Decimal(decimal_text(value, path)) * Decimal(unit.factor)
            return decimal_text(number, path), self.base(unit.dimension)
        exact = Fraction(Decimal(decimal_text(value, path))) * fac
        return _decimal_factor_str(exact), self.base(unit.dimension)

    def dimension_of(self, unit_name: str) -> str:
        if unit_name in self._units:
            return self._units[unit_name].dimension
        return self.lookup(unit_name).dimension

    @staticmethod
    def is_rate_or_ratio_dimension(dimension: str | None) -> bool:
        return dimension in {
            'ratio',
            'ratio_difference',
            'annual_rate',
            'annual_rate_difference',
        }

    def rate_factor_to_unitless(self, label: str | None, path: str = 'unit') -> Decimal | None:
        """Convert a rate/ratio/spread unit into a unitless multiplicative factor (e.g. 25 bps -> 0.0025)."""
        if not label:
            return None
        unit = self.lookup(label, path)
        if not self.is_rate_or_ratio_dimension(unit.dimension):
            return None
        return Decimal(unit.factor) / Decimal(100)

    def describe(self):
        return [asdict(u) for u in sorted(self._units.values(), key=lambda u: u.name)]


# Conversions are declared only where they are exact. Calendar days, business days and
# months are different dimensions: converting between them requires a calendar policy.
STANDARD_UNITS = UnitRegistry([
    Unit('percent', 'ratio', '1', ('%', 'pct', 'per cent')),
    Unit('fraction', 'ratio', '100', ()),
    Unit('percentage_point', 'ratio_difference', '1', ('pp', 'percentage points', 'percentage point')),
    Unit('basis_point', 'ratio_difference', '0.01', ('bp', 'bps', 'basis points')),
    Unit('percent_per_annum', 'annual_rate', '1', ('% per annum', '% p.a.', 'percent per annum', 'percent per year', 'percent annually')),
    Unit('percentage_points_per_annum', 'annual_rate_difference', '1', ('percentage points per annum', 'pp per annum')),
    Unit('basis_points_per_annum', 'annual_rate_difference', '0.01', ('bps per annum', 'bp/yr', 'bps/yr', 'basis points per annum')),
    Unit('multiple', 'multiplier', '1', ('times', 'x', 'multiplier')),
    Unit('calendar_days', 'duration_calendar_days', '1', ('days', 'day', 'calendar day')),
    Unit('weeks', 'duration_calendar_days', '7', ('week',)),
    Unit('business_days', 'duration_business_days', '1', ('business day', 'working days', 'working day')),
    Unit('months', 'duration_months', '1', ('month',)),
    Unit('years', 'duration_months', '12', ('year',)),
    Unit('hours', 'duration_hours', '1', ('hour',)),
    Unit('hours_per_week', 'hours_per_week', '1', ('hours/week', 'hours a week')),
    Unit('hours_per_day', 'hours_per_day', '1', ('hours/day', 'hours a day')),
    Unit('count', 'count', '1', ('items', 'number')),
    Unit('USD', 'currency:USD', '1', ('US dollars', 'dollars', '$')),
    Unit('EUR', 'currency:EUR', '1', ('euros', 'euro', '€')),
    Unit('GBP', 'currency:GBP', '1', ('pounds sterling', '£')),
    Unit('USD_per_year', 'currency_rate:USD/year', '1', ('USD per year', 'USD annually', 'USD per annum')),
    Unit('USD_per_month', 'currency_rate:USD/year', '12', ('USD per month', 'USD monthly')),
    Unit('EUR_per_year', 'currency_rate:EUR/year', '1', ('EUR per year', 'EUR per annum')),
    Unit('EUR_per_month', 'currency_rate:EUR/year', '12', ('EUR per month',)),
])


# Spanish-language unit labels, kept OUT of STANDARD_UNITS on purpose: STANDARD_UNITS is
# fingerprinted by frozen vocabularies and preregistrations (e.g. PR-MCI phase 3), so any
# new label there is a compatibility break. This profile only adds labels; unit names,
# dimensions and conversion factors are identical to STANDARD_UNITS.
SPANISH_UNIT_ALIASES: dict[str, tuple[str, ...]] = {
    'percent': ('por ciento', 'porcentaje'),
    'calendar_days': ('día', 'días', 'dia', 'dias', 'día natural', 'días naturales'),
    'weeks': ('semana', 'semanas'),
    'business_days': ('día hábil', 'días hábiles', 'dia habil', 'dias habiles', 'día laborable', 'días laborables'),
    'months': ('mes', 'meses'),
    'years': ('año', 'años', 'ano', 'anos'),
    'hours': ('hora', 'horas'),
    'USD': ('dólares', 'dolares', 'dólar', 'dolar'),
    'GBP': ('libras', 'libra'),
}
SPANISH_UNITS = STANDARD_UNITS.with_aliases(SPANISH_UNIT_ALIASES)

# Opt-in physical/SI + clinical measurement unit profile. Extends STANDARD_UNITS without
# mutating STANDARD_UNITS or changing its fingerprint.
PHYSICAL_UNITS = STANDARD_UNITS.extend([
    # Mass (base: g)
    Unit('g', 'mass_g', '1', ('gram', 'grams')),
    Unit('mg', 'mass_g', '0.001', ('milligram', 'milligrams')),
    Unit('mcg', 'mass_g', '0.000001', ('ug', 'µg', 'microgram', 'micrograms')),
    Unit('kg', 'mass_g', '1000', ('kilogram', 'kilograms', 'kgs')),
    Unit('lb', 'mass_g', '453.59237', ('lbs', 'pound', 'pounds')),
    Unit('oz', 'mass_g', '28.349523125', ('ounce', 'ounces')),
    # Length (base: m)
    Unit('m', 'length_m', '1', ('meter', 'meters', 'metre', 'metres')),
    Unit('cm', 'length_m', '0.01', ('centimeter', 'centimeters')),
    Unit('mm', 'length_m', '0.001', ('millimeter', 'millimeters')),
    Unit('in', 'length_m', '0.0254', ('inch', 'inches')),
    Unit('ft', 'length_m', '0.3048', ('foot', 'feet')),
    # Volume (base: L)
    Unit('L', 'volume_l', '1', ('liter', 'liters', 'litre', 'litres')),
    Unit('dL', 'volume_l', '0.1', ('deciliter', 'deciliters')),
    Unit('mL', 'volume_l', '0.001', ('milliliter', 'milliliters')),
    Unit('uL', 'volume_l', '0.000001', ('µL', 'μL', 'mcL', 'mm3', 'mm^3', 'mm³', 'cubic mm')),
    # Pressure & clinical laboratory/physical rates
    Unit('mmHg', 'pressure_mmhg', '1', ('mm hg',)),
    # A mapping between equivalents and amount needs a substance-specific rule.
    Unit('mEq/L', 'molar_conc_meq_l', '1', ('milliequivalent/L', 'milliequivalents/L', 'milliequivalent per liter', 'milliequivalents per liter', 'milliequivalents/liter')),
    Unit('mmol/L', 'amount_conc_mmol_l', '1', ('mM/L', 'millimole/L', 'millimoles/L', 'millimole per liter', 'millimoles per liter', 'millimoles/liter')),
    Unit('umol/L', 'amount_conc_mmol_l', '0.001', ('µmol/L', 'μmol/L', 'mcmol/L', 'micromole/L', 'micromoles/L', 'micromole per liter', 'micromoles per liter', 'micromoles/liter')),
    Unit('mg/dL', 'mass_conc_mg_dl', '1', ('mg/100mL', 'mg/100 mL')),
    Unit('g/dL', 'mass_conc_mg_dl', '1000', ()),
    Unit('g/L', 'mass_conc_mg_dl', '100', ()),
    Unit('mg/L', 'mass_conc_mg_dl', '0.1', ()),
    # Exact SI count density (base: 1/L)
    Unit('1/L', 'count_per_volume', '1', ('/L', 'cells/L')),
    Unit('1/uL', 'count_per_volume', '1000000', (
        '/uL', '/µL', '/μL', '/mm3', '/mm^3', '/mm³',
        '1/mm3', '1/mm^3', '1/mm³', 'cells/uL', 'cells/mm3', 'cells/mm³',
        'per mm3', 'per uL', 'per µL', 'per μL',
        'per microliter', 'per microlitre', 'cells per microliter', 'cells per microlitre',
        'per mcL', '/mcL', '1/mcL', 'cells/mcL',
        'per cubic millimeter', 'per cubic mm', 'cells per cubic millimeter',
        'cells per cubic mm', 'per cu mm', 'per cmm', '/cubic mm', '/cubic millimeter',
    )),
    Unit('10^3/uL', 'count_per_volume', '1000000000', (
        'x10^3/uL', 'x10^3/µL', 'x10^3/μL',
        'x 10^3/uL', 'x 10^3/µL', 'x 10^3/μL',
        '×10^3/uL', '×10^3/µL', '×10^3/μL',
        '× 10^3/uL', '× 10^3/µL', '× 10^3/μL',
        '10^3/µL', '10^3/μL', '10^3/mm3', 'x10^3/mm3',
        '10^9/L', 'x10^9/L', '×10^9/L',
        'K/uL', 'K/µL', 'K/μL', '10^3/mcl',
    )),
    Unit('10^4/uL', 'count_per_volume', '10000000000', (
        'x10^4/uL', 'x10^4/µL', 'x10^4/μL',
        'x 10^4/uL', 'x 10^4/µL', 'x 10^4/μL',
        '×10^4/uL', '×10^4/µL', '×10^4/μL',
        '× 10^4/uL', '× 10^4/µL', '× 10^4/μL',
        '10^4/µL', '10^4/μL',
    )),
    # Temperature (separate dimensions so offset conversion stays explicit; no bare 'C'/'F'/'K' aliases)
    Unit('degC', 'temperature_c', '1', ('°C', '℃', 'celsius', 'degrees C', 'degrees Celsius', 'deg C')),
    Unit('degF', 'temperature_f', '1', ('°F', '℉', 'fahrenheit', 'degrees F', 'degrees Fahrenheit', 'deg F')),
    Unit('degK', 'temperature_k', '1', ('kelvin', '°K', 'deg K')),
    Unit('kg/m2', 'bmi', '1', ('kg/m²', 'kg/m^2', 'kg per m2', 'kg per m^2')),
    Unit('mL/min', 'flow_rate_ml_min', '1', ()),
    Unit('mL/min/1.73m2', 'indexed_flow_rate_ml_min_bsa', '1', ('mL/min/1.73 m2', 'mL/min/1.73 m^2')),
    Unit('mL/hr', 'flow_rate_ml_min', _decimal_factor_str(Fraction(1, 60)), ('mL/h',)),
    Unit('mL/day', 'flow_rate_ml_day', '1', ('mL/24h', 'mL/24hr')),
    Unit('mOsm/kg', 'osmolality', '1', ('mOsm/L',)),
    Unit('1/min', 'frequency_per_min', '1', (
        '/min', 'per min', 'per minute',
        'bpm', 'beats/min', 'beats per minute',
        'breaths/min', 'breaths per minute', 'breaths/minute', 'resp/min', 'rpm',
    )),
    Unit('mcg/kg/min', 'weight_infusion_rate', '1', ('µg/kg/min', 'μg/kg/min', 'ug/kg/min')),
    Unit('mg/kg/min', 'weight_infusion_rate', '1000', ()),
    Unit('pH', 'acidity_ph', '1', ()),
    Unit('seconds', 'duration_seconds', '1', ('s', 'sec', 'second')),
    Unit('minutes', 'duration_seconds', '60', ('min', 'minute')),
    Unit('ms', 'duration_seconds', '0.001', ('msec', 'millisecond', 'milliseconds')),
    Unit('points', 'score_points', '1', ('point', 'pts', 'score', 'criteria', 'criterion')),
    Unit('1/day', 'frequency_per_day', '1', (
        '/day', 'per day', 'times a day', 'time a day',
        'times per day', 'time per day', 'doses/day', 'dose/day',
        'doses per day', 'dose per day', 'x/day',
    )),
    Unit('mg/day', 'mass_rate_mg_day', '1', ('mg per day', 'mg/d')),
    Unit('mcg/day', 'mass_rate_mg_day', '0.001', ('ug/day', 'µg/day', 'μg/day', 'mcg per day', 'µg per day')),
    Unit('g/day', 'mass_rate_mg_day', '1000', ('g per day',)),
    Unit('U/L', 'enzyme_activity_u_l', '1', ('IU/L', 'units/L', 'U/l', 'IU/l')),
    Unit('uIU/mL', 'enzyme_activity_u_l', '0.001', (
        'µIU/mL', 'μIU/mL', 'mcIU/mL',
        'uU/mL', 'µU/mL', 'μU/mL',
        'mIU/L', 'mU/L',
        'milli-international units/L', 'milli-international units/liter',
        'milli international units/L', 'milli international units/liter',
        'milli-international units per liter', 'milli international units per liter',
        'micro-international units/mL', 'micro international units/mL',
        'micro-international units per milliliter', 'micro international units per milliliter',
    )),
    Unit('MME/day', 'mme_rate', '1', ('MME',)),
], compositional=True, override_units=(
    Unit('percent', 'ratio', '1', ('%', 'pct', 'per cent', 'percentage')),
    Unit('hours', 'duration_seconds', '3600', ('hour', 'hr', 'hrs')),
), exact_factors={
    'mL/hr': Fraction(1, 60),
})

# Named, explicit unit profiles. Callers select one by name; nothing mutates STANDARD_UNITS.
SPANISH_PHYSICAL_UNITS = PHYSICAL_UNITS.with_aliases(SPANISH_UNIT_ALIASES)

UNIT_PROFILES: dict[str, UnitRegistry] = {
    'standard': STANDARD_UNITS,
    'es': SPANISH_PHYSICAL_UNITS,
    'physical': PHYSICAL_UNITS,
}


@dataclass(frozen=True)
class FieldSpec:
    """Typed value schema. Quantities carry a unit restricted to declared dimensions."""
    type: str
    dimensions: tuple[str, ...] = ()
    enum: tuple[str, ...] = ()
    fields: tuple[tuple[str, 'FieldSpec'], ...] = ()
    required: tuple[str, ...] | None = None
    element: 'FieldSpec | None' = None
    min_items: int = 0
    description: str = ''

    def __post_init__(self):
        if self.type not in VALUE_TYPES:
            raise ValueError(f'Unknown value type {self.type}')
        if self.type in {'quantity', 'bound'} and not self.dimensions:
            raise ValueError('Quantities and bounds need declared dimensions')
        if self.type in {'enum', 'set'} and not self.enum:
            raise ValueError('Enum and set values need declared members')
        if self.type == 'record' and not self.fields:
            raise ValueError('Records need declared fields')
        if self.type == 'list':
            if not isinstance(self.element, FieldSpec):
                raise ValueError('List values need an element FieldSpec')
            if self.min_items < 0:
                raise ValueError('List min_items cannot be negative')
        elif self.element is not None or self.min_items:
            raise ValueError('element and min_items apply only to list values')

    @classmethod
    def record(cls, description='', required=None, **fields):
        return cls('record', fields=tuple(sorted(fields.items())), required=None if required is None else tuple(sorted(required)), description=description)

    @classmethod
    def list(cls, element: 'FieldSpec', *, min_items: int = 1, description: str = ''):
        """Construct an ordered list FieldSpec with typed elements."""
        return cls('list', element=element, min_items=min_items, description=description)

    SHAPES = {
        'quantity': 'number in "value" with the unit name in "unit"; inside records or conditions use {"value": number, "unit": unit_name}',
        'bound': '{"operator": "lt"|"le"|"gt"|"ge", "value": number, "unit": unit_name}',
        'number': 'a JSON number, no unit',
        'boolean': 'true or false',
        'enum': 'exactly one of the listed enum members (string)',
        'set': 'JSON array of listed enum members',
        'list': 'ordered JSON array whose elements each conform to "element"',
        'string': 'text, compared verbatim after whitespace normalization',
        'entity': 'the name of an entity (string)',
        'date': 'ISO 8601 string at the precision the text states: YYYY, YYYY-MM, YYYY-MM-DD, or a date-time '
                'such as 2023-03-08T02:14:00; add the offset (2023-03-08T02:14:00-07:00) only when the text states '
                'the time zone. Never invent a day or month the text does not give.',
        'record': 'JSON object with exactly the listed fields',
    }

    def describe(self):
        out = {'type': self.type, 'json_shape': self.SHAPES[self.type]}
        if self.dimensions:
            out['dimensions'] = list(self.dimensions)
        if self.enum:
            out['enum'] = list(self.enum)
        if self.fields:
            out['fields'] = {k: v.describe() for k, v in self.fields}
            out['required'] = list(self.required) if self.required is not None else [k for k, _ in self.fields]
        if self.element is not None:
            out['element'] = self.element.describe()
        if self.min_items:
            out['min_items'] = self.min_items
        if self.description:
            out['description'] = self.description
        return out


@dataclass(frozen=True)
class PredicateSpec:
    name: str
    value: FieldSpec
    cardinality: str = 'single'
    conditions: tuple[tuple[str, FieldSpec], ...] = ()
    assertion_kinds: tuple[str, ...] = tuple(sorted(KINDS))
    description: str = ''
    aliases: tuple[str, ...] = ()
    required: bool = False

    def __post_init__(self):
        require_string(self.name, 'predicate name')
        if self.cardinality not in {'single', 'multi'}:
            raise ValueError('cardinality must be single or multi')
        if not set(self.assertion_kinds) <= KINDS:
            raise ValueError('Unknown assertion kind in predicate spec')
        for name, spec in self.conditions:
            require_string(name, 'condition field')
            if spec.type in {'record', 'set', 'string', 'bound'}:
                raise ValueError('Condition values must be boolean, number, quantity, enum or entity')

    def describe(self):
        out = {'name': self.name, 'value': self.value.describe(), 'cardinality': self.cardinality,
               'conditions': {k: v.describe() for k, v in self.conditions},
               'assertion_kinds': list(self.assertion_kinds), 'description': self.description}
        if self.aliases:
            out['aliases'] = list(self.aliases)
        if self.required:
            out['required'] = True
        return out


@dataclass(frozen=True)
class Vocabulary:
    """Versioned application contract for admitted propositions."""
    name: str
    version: str
    predicates: tuple[PredicateSpec, ...]
    units: UnitRegistry = field(default=STANDARD_UNITS, compare=False)
    entities: tuple[tuple[str, tuple[str, ...]], ...] = ()
    closed_entities: bool = False
    scope_keys: tuple[str, ...] = ('event_id',)
    require_explicit_condition_status: bool = False
    register_status_terms: tuple[str, ...] = ()

    def __post_init__(self):
        require_string(self.name, 'vocabulary name')
        require_string(self.version, 'vocabulary version')
        names = [p.name for p in self.predicates]
        if len(names) != len(set(names)):
            raise ValueError('Duplicate predicate')
        labels = {}
        for canonical_name, aliases in self.entities:
            for label in (canonical_name, *aliases):
                key = label_key(label)
                if labels.get(key, canonical_name) != canonical_name:
                    raise ValueError(f'Entity alias {label!r} maps to two entities')
                labels[key] = canonical_name
        object.__setattr__(self, '_entity_labels', labels)
        object.__setattr__(self, '_predicates', {p.name: p for p in self.predicates})
        # Validate declared dimensions exist with a base unit.
        for predicate in self.predicates:
            for spec in self._specs(predicate.value):
                for dimension in spec.dimensions:
                    self.units.base(dimension)

    def _specs(self, spec):
        yield spec
        for _, child in spec.fields:
            yield from self._specs(child)
        if spec.element is not None:
            yield from self._specs(spec.element)

    @property
    def fingerprint(self) -> str:
        return digest(self.describe())

    def describe(self):
        return {'name': self.name, 'version': self.version,
                'predicates': [p.describe() for p in self.predicates],
                'units': self.units.describe(),
                'entities': {k: list(v) for k, v in self.entities}, 'closed_entities': self.closed_entities,
                'scope_keys': list(self.scope_keys), 'assertion_kinds': sorted(KINDS),
                'register_status_terms': list(self.register_status_terms)}

    def predicate(self, name: str) -> PredicateSpec:
        if not isinstance(name, str) or name not in self._predicates:
            raise UnmappedProposal('unknown_predicate', 'predicate', name)
        return self._predicates[name]

    def entity(self, label: Any) -> str:
        if not isinstance(label, str) or not label.strip():
            raise UnmappedProposal('entity_required', 'entity', label)
        canonical_name = self._entity_labels.get(label_key(label))
        if canonical_name is not None:
            return canonical_name
        if self.closed_entities:
            raise UnmappedProposal('unknown_entity', 'entity', label)
        return ' '.join(label.split())

    # ----------------------------------------------------------------- values
    def value(self, spec: FieldSpec, value: Any, unit: str | None, path: str):
        """Return (canonical_value, canonical_unit_or_None)."""
        t = spec.type
        if t == 'quantity':
            if type(value) is dict:
                if set(value) != {'value', 'unit'}:
                    raise UnmappedProposal('quantity_shape', path, sorted(value))
                value, unit = value['value'], value['unit']
            amount, base = self.units.to_base(value, unit, path + '/unit')
            if self.units.dimension_of(base) not in spec.dimensions:
                raise UnmappedProposal('unit_dimension_mismatch', path,
                                       {'unit': unit, 'allowed': list(spec.dimensions)})
            return {'value': amount, 'unit': base}, base
        if t == 'bound':
            if type(value) is not dict or not {'operator', 'value'} <= set(value) <= {'operator', 'value', 'unit'}:
                raise UnmappedProposal('bound_shape', path, value)
            if value['operator'] not in BOUND_OPERATORS:
                raise UnmappedProposal('bound_operator', path, value['operator'])
            inner_unit = value.get('unit', unit)
            amount, base = self.units.to_base(value['value'], inner_unit, path + '/unit')
            if self.units.dimension_of(base) not in spec.dimensions:
                raise UnmappedProposal('unit_dimension_mismatch', path,
                                       {'unit': inner_unit, 'allowed': list(spec.dimensions)})
            return {'operator': value['operator'], 'value': amount, 'unit': base}, base
        if unit is not None and path == 'value':
            raise UnmappedProposal('unit_not_applicable', 'unit', unit)
        if t == 'number':
            return decimal_text(value, path), None
        if t == 'boolean':
            if type(value) is not bool:
                raise UnmappedProposal('boolean_required', path, value)
            return value, None
        if t == 'enum':
            return self._member(spec, value, path), None
        if t == 'set':
            if type(value) not in (list, tuple) or not value:
                raise UnmappedProposal('set_required', path, value)
            members = sorted({self._member(spec, v, path) for v in value})
            return members, None
        if t == 'list':
            min_req = max(1, spec.min_items)
            if type(value) not in (list, tuple) or len(value) < min_req:
                raise UnmappedProposal('list_required', path, value)
            items = []
            for idx, elem in enumerate(value):
                norm_elem, _ = self.value(spec.element, elem, None, f'{path}[{idx}]')
                items.append(norm_elem)
            return items, None
        if t == 'string':
            if not isinstance(value, str) or not value.strip():
                raise UnmappedProposal('string_required', path, value)
            return ' '.join(value.split()), None
        if t == 'entity':
            return self.entity(value), None
        if t == 'date':
            try:
                return normalize_date(value), None
            except ValueError:
                raise UnmappedProposal('iso_date_required', path, value) from None
        # record
        if type(value) is not dict:
            raise UnmappedProposal('record_required', path, value)
        declared = dict(spec.fields)
        extra = set(value) - set(declared)
        if extra:
            raise UnmappedProposal('undeclared_field', path, sorted(extra))
        required = set(spec.required) if spec.required is not None else set(declared)
        missing = required - set(value)
        if missing:
            raise UnmappedProposal('missing_field', path, sorted(missing))
        out = {}
        for key in sorted(value):
            out[key], _ = self.value(declared[key], value[key], None, f'{path}/{key}')
        return out, None

    def _member(self, spec, value, path):
        if not isinstance(value, str):
            raise UnmappedProposal('enum_member_required', path, value)
        for member in spec.enum:
            if label_key(member) == label_key(value):
                return member
        raise UnmappedProposal('unknown_enum_member', path, value)

    def conditions(self, predicate: PredicateSpec, conditions: Any):
        if conditions in (None, ()):
            return ()
        if type(conditions) not in (list, tuple):
            raise UnmappedProposal('conditions_list_required', 'conditions', conditions)
        declared = dict(predicate.conditions)
        out = []
        for i, condition in enumerate(conditions):
            path = f'conditions[{i}]'
            if type(condition) is not dict or set(condition) != {'field', 'operator', 'value'}:
                raise UnmappedProposal('condition_shape', path, condition)
            name = condition['field']
            if name not in declared:
                raise UnmappedProposal('undeclared_condition', path, name)
            if condition['operator'] not in CONDITION_OPERATORS:
                raise UnmappedProposal('condition_operator', path, condition['operator'])
            spec = declared[name]
            if spec.type in {'quantity', 'bound'}:
                raw = condition['value']
                if type(raw) is not dict or set(raw) != {'value', 'unit'}:
                    raise UnmappedProposal('quantity_shape', path, raw)
                amount, base = self.units.to_base(raw['value'], raw['unit'], path + '/unit')
                if self.units.dimension_of(base) not in spec.dimensions:
                    raise UnmappedProposal('unit_dimension_mismatch', path, raw)
                canonical_value = {'value': amount, 'unit': base}
            else:
                if condition['operator'] in {'lt', 'le', 'gt', 'ge'} and spec.type not in {'number', 'date'}:
                    raise UnmappedProposal('ordering_requires_number_or_date', path, name)
                canonical_value, _ = self.value(spec, condition['value'], None, path + '/value')
            out.append({'field': name, 'operator': condition['operator'], 'value': canonical_value})
        out.sort(key=canonical)
        if len({canonical(c) for c in out}) != len(out):
            raise UnmappedProposal('duplicate_condition', 'conditions')
        return tuple(out)

    def scope(self, scope: Any):
        if scope in (None, {}):
            return {}
        if type(scope) is not dict:
            raise UnmappedProposal('scope_object_required', 'scope', scope)
        extra = set(scope) - set(self.scope_keys)
        if extra:
            raise UnmappedProposal('undeclared_scope_key', 'scope', sorted(extra))
        for key, value in scope.items():
            if not isinstance(value, str) or not value.strip():
                raise UnmappedProposal('scope_value_must_be_identifier', f'scope/{key}', value)
        return {k: scope[k].strip() for k in sorted(scope)}

    def proposition(self, proposal: Mapping[str, Any]):
        """Normalize a proposal to the canonical proposition, or raise UnmappedProposal."""
        allowed = {'entity', 'predicate', 'value', 'unit', 'polarity', 'assertion_kind', 'conditions',
                   'condition_status', 'scope', 'valid_from', 'valid_until'}
        extra = set(proposal) - allowed
        if extra:
            raise UnmappedProposal('undeclared_proposal_field', '', sorted(extra))
        predicate = self.predicate(proposal.get('predicate'))
        kind = proposal.get('assertion_kind', 'unknown')
        if kind not in KINDS:
            raise UnmappedProposal('unknown_assertion_kind', 'assertion_kind', kind)
        if kind not in predicate.assertion_kinds:
            raise UnmappedProposal('assertion_kind_not_declared_for_predicate', 'assertion_kind', kind)
        polarity = proposal.get('polarity', 'affirmed')
        if polarity not in {'affirmed', 'negated'}:
            raise UnmappedProposal('unknown_polarity', 'polarity', polarity)
        if 'value' not in proposal:
            raise UnmappedProposal('value_required', 'value')
        value, unit = self.value(predicate.value, proposal['value'], proposal.get('unit'), 'value')
        norm_conditions = list(self.conditions(predicate, proposal.get('conditions')))
        cond_status = proposal.get('condition_status')
        if self.require_explicit_condition_status or cond_status is not None:
            if cond_status not in CONDITION_STATUSES:
                raise UnmappedProposal('condition_status_required' if cond_status is None else 'unknown_condition_status',
                                       'condition_status', cond_status)
            if cond_status == 'conditional' and not norm_conditions:
                raise UnmappedProposal('conditional_requires_conditions', 'conditions', cond_status)
            if cond_status == 'unconditional' and norm_conditions:
                raise UnmappedProposal('unconditional_forbids_conditions', 'conditions', norm_conditions)
        valid_from, valid_until = proposal.get('valid_from'), proposal.get('valid_until')
        try:
            start, end = instant(valid_from), instant(valid_until)
        except (ValueError, TypeError, AttributeError):
            raise UnmappedProposal('invalid_validity_instant', 'valid_from/valid_until') from None
        if start and end and start > end:
            raise UnmappedProposal('inverted_validity_interval', 'valid_from/valid_until')
        out = {'entity': self.entity(proposal.get('entity')), 'predicate': predicate.name,
               'value': value, 'unit': unit, 'polarity': polarity, 'assertion_kind': kind,
               'conditions': norm_conditions,
               'scope': self.scope(proposal.get('scope')),
               'valid_from': valid_from, 'valid_until': valid_until}
        if self.require_explicit_condition_status or cond_status is not None:
            out['condition_status'] = cond_status
        return out

    def normalize_runtime_value(self, spec: FieldSpec, raw: Any, path: str = 'context'):
        """Normalize a runtime value against a declared FieldSpec (requiring explicit units for quantities)."""
        canon, _ = self.value(spec, raw, None, path)
        return canon

    def evaluate_condition(
        self,
        predicate: PredicateSpec,
        condition: Mapping[str, Any],
        context: Mapping[str, Any] | None,
    ) -> str:
        """Evaluate a canonical condition against runtime context: 'true' | 'false' | 'pending' | 'invalid'."""
        name = condition['field']
        if context is None or name not in context or context[name] is None:
            return 'pending'
        declared = dict(predicate.conditions)
        if name not in declared:
            return 'invalid'
        spec = declared[name]
        op = condition['operator']
        expected = condition['value']
        try:
            actual = self.normalize_runtime_value(spec, context[name], f'context/{name}')
        except UnmappedProposal:
            return 'invalid'

        if spec.type == 'quantity':
            if actual['unit'] != expected['unit']:
                return 'invalid'
            lhs, rhs = Decimal(actual['value']), Decimal(expected['value'])
            return 'true' if {'eq': lhs == rhs, 'ne': lhs != rhs, 'lt': lhs < rhs,
                              'le': lhs <= rhs, 'gt': lhs > rhs, 'ge': lhs >= rhs}[op] else 'false'

        if spec.type == 'number':
            lhs, rhs = Decimal(actual), Decimal(expected)
            return 'true' if {'eq': lhs == rhs, 'ne': lhs != rhs, 'lt': lhs < rhs,
                              'le': lhs <= rhs, 'gt': lhs > rhs, 'ge': lhs >= rhs}[op] else 'false'

        if spec.type == 'date':
            if op in {'eq', 'ne'}:
                rel = value_relation(spec, actual, expected)
                if rel == 'equal':
                    return 'true' if op == 'eq' else 'false'
                if rel == 'incompatible':
                    return 'false' if op == 'eq' else 'true'
                return 'pending'
            if date_precision(actual) == date_precision(expected):
                res = {'lt': actual < expected, 'le': actual <= expected,
                       'gt': actual > expected, 'ge': actual >= expected}[op]
                return 'true' if res else 'false'
            a0, a1 = _date_span(actual)
            b0, b1 = _date_span(expected)
            decided = {
                'lt': True if a1 < b0 else (False if a0 >= b1 else None),
                'le': True if a1 <= b0 else (False if a0 > b1 else None),
                'gt': True if a0 > b1 else (False if a1 <= b0 else None),
                'ge': True if a0 >= b1 else (False if a1 < b0 else None),
            }[op]
            if decided is None:
                return 'pending'
            return 'true' if decided else 'false'

        if op not in {'eq', 'ne'}:
            return 'invalid'
        eq = canonical(actual) == canonical(expected)
        return 'true' if (eq if op == 'eq' else not eq) else 'false'

    def normalize_bound_limits(
        self,
        predicate_name: str,
        bound_entry: Any,
        *,
        explicit_unit: str | None = None,
        path: str = 'numeric_bounds',
    ) -> tuple[Decimal | None, Decimal | None, str | None]:
        """Validate and unit-normalize numeric bounds against the declared predicate FieldSpec."""
        pred_spec = self.predicate(predicate_name)
        bound_path = f'{path}/{predicate_name}'
        if isinstance(bound_entry, Mapping):
            raw_lo = bound_entry.get('min')
            raw_hi = bound_entry.get('max')
            entry_unit = bound_entry.get('unit')
        elif isinstance(bound_entry, (tuple, list)) and len(bound_entry) == 3:
            raw_lo, raw_hi, entry_unit = bound_entry
        elif isinstance(bound_entry, (tuple, list)) and len(bound_entry) == 2:
            raw_lo, raw_hi = bound_entry
            entry_unit = None
        else:
            raise ValueError(f"Invalid numeric_bounds entry for '{predicate_name}': {bound_entry!r}")

        if explicit_unit is not None and entry_unit is not None and label_key(explicit_unit) != label_key(entry_unit):
            raise UnmappedProposal(
                'unit_dimension_mismatch',
                f'{bound_path}/unit',
                {'key_unit': explicit_unit, 'entry_unit': entry_unit},
            )
        effective_unit = entry_unit if entry_unit is not None else explicit_unit

        lo = Decimal(decimal_text(raw_lo, f'{bound_path}/min')) if raw_lo is not None else None
        hi = Decimal(decimal_text(raw_hi, f'{bound_path}/max')) if raw_hi is not None else None

        val_spec = pred_spec.value
        if val_spec.type in {'quantity', 'bound'}:
            unit_obj = self.units.lookup(effective_unit, f'{bound_path}/unit')
            if unit_obj.dimension not in val_spec.dimensions:
                raise UnmappedProposal(
                    'unit_dimension_mismatch',
                    f'{bound_path}/unit',
                    {'unit': effective_unit, 'allowed': list(val_spec.dimensions)},
                )
            base_unit = self.units.base(unit_obj.dimension)
            if lo is not None:
                amt_lo, base_unit = self.units.to_base(lo, effective_unit, f'{bound_path}/min')
                lo = Decimal(amt_lo)
            if hi is not None:
                amt_hi, base_unit = self.units.to_base(hi, effective_unit, f'{bound_path}/max')
                hi = Decimal(amt_hi)
            target_unit: str | None = base_unit
        elif val_spec.type == 'number':
            if effective_unit is not None:
                raise UnmappedProposal('unit_not_applicable', f'{bound_path}/unit', effective_unit)
            target_unit = None
        else:
            raise UnmappedProposal('numeric_bounds_unsupported_type', bound_path, val_spec.type)

        if lo is not None and hi is not None and lo > hi:
            raise ValueError(f"numeric_bounds[{predicate_name}] lower bound {lo} exceeds upper bound {hi}")
        return lo, hi, target_unit
