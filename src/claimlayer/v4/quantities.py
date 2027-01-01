"""Registry-scoped exact comparisons and evidence for measurement availability."""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
from decimal import InvalidOperation
from fractions import Fraction

from .precision import display, rational


_UNITLESS_DIMS = ('multiplier', 'score_points', 'count')
_SCALED_UNITLESS_DIMS = ('ratio', 'multiplier', 'score_points', 'count')


@dataclass(frozen=True)
class DimSignature:
    """Canonical dimensional signature with exact rational scale factor to atomic base units.

    `exponents` is a sorted tuple of `(dimension, exponent)` pairs with non-zero exponents.
    Empty `exponents` denotes a dimensionless quantity (e.g. scalar, count, multiplier, or ratio).
    """

    exponents: tuple[tuple[str, int], ...]
    factor: Fraction
    unit_hint: str | None = None

    @property
    def is_dimensionless(self) -> bool:
        return not self.exponents

    @property
    def is_linear(self) -> bool:
        return len(self.exponents) == 1 and self.exponents[0][1] == 1


def _reg_factor(unit, registry):
    if hasattr(registry, 'exact_factor'):
        return rational(registry.exact_factor(unit))
    return rational(unit.factor)


def scale(source, target, registry):
    """No conversion by spelling similarity, floating tolerance or magnitude alone."""
    a, b = registry.lookup(source), registry.lookup(target)
    if a.dimension != b.dimension:
        raise ValueError('Incompatible measurement dimensions')
    return rational(_reg_factor(a, registry) / _reg_factor(b, registry))


def is_dimensionless_unit(unit_name, registry):
    """True when unit_name is None or resolves to the dimensionless dimensions 'score_points' or 'count'."""
    if unit_name is None:
        return True
    if registry is None:
        return False
    try:
        return registry.lookup(unit_name).dimension in ('score_points', 'count')
    except ValueError:
        return False


def additive_scales(units, registry, preferred=None):
    """Exact common scale for a mixed sum or difference. Never assume a unit."""
    if units and '__compound__' not in units and all(is_dimensionless_unit(u, registry) for u in units):
        if preferred is not None and not is_dimensionless_unit(preferred, registry):
            raise ValueError('Incompatible measurement dimensions')
        target = (
            registry.lookup(preferred).name
            if preferred is not None
            else next((registry.lookup(u).name for u in units if u is not None), None)
        )
        t_factor = _reg_factor(registry.lookup(target), registry) if target else rational(1)
        factors = [
            rational((_reg_factor(registry.lookup(u), registry) if u else rational(1)) / t_factor)
            for u in units
        ]
        return target, factors
    if not units or not all(units) or '__compound__' in units:
        raise ValueError('Missing or compound additive unit')
    target = registry.lookup(preferred or units[0]).name
    return target, [scale(u,target,registry) for u in units]


def difference_scales(op, units, registry, preferred=None):
    """Units of a sum or difference between a level and a change of that level, such as percent and points.

    A level minus a level is a change, if the declared unit is one. A level plus or minus a change is a level.
    The registry names the dimension of a change after the dimension of its level. Returns None for other units.
    """
    found = [registry.resolve_optional(u) if isinstance(u, str) else None for u in units]
    target = registry.resolve_optional(preferred) if isinstance(preferred, str) else None
    if len(found) != 2 or None in found:
        return None
    first, second = (u.dimension for u in found)
    if op == 'sub' and first == second and target is not None and target.dimension == first + '_difference':
        pass
    elif second == first + '_difference' or (op == 'add' and first == second + '_difference'):
        level = found[0] if second == first + '_difference' else found[1]
        if target is None:
            target = level
        elif target.dimension != level.dimension:
            return None
    else:
        return None
    return target.name, [rational(_reg_factor(u, registry) / _reg_factor(target, registry)) for u in found]


def exact_quantity(item):
    if item.get('exact_ratio'):
        return rational(Fraction(item['exact_ratio']))
    return rational(item['value'])


def quantity_key(item, registry):
    """Exact reading in the registry's base dimension, with no display tolerance."""
    value = exact_quantity(item)
    if item.get('unit') is None:
        return None, value
    unit = registry.lookup(item['unit'])
    fac = _reg_factor(unit, registry)
    if unit.dimension in ('score_points', 'count'):
        return None, rational(value * fac)
    if unit.dimension == 'ratio':
        return None, rational(value * fac / rational(100))
    return unit.dimension, rational(value * fac)


def equal_quantities(left, right, registry):
    try:
        return quantity_key(left,registry) == quantity_key(right,registry)
    except (ValueError, KeyError, InvalidOperation, OverflowError, ZeroDivisionError):
        return False


def measurement_witness(record, requested, registry):
    """Called after the positive literal and its proposition have been checked."""
    source = record.get('unit')
    evidence = dict(source_id=record['claim_id'], source_value=record['value'],
                    source_unit=source, requested_unit=requested)
    if requested is None:
        return dict(evidence, status='present')
    if record.get('unit_provenance') not in ('explicit','shared'):
        raise ValueError('Requested measurement requires a source-bound unit')
    multiplier = scale(source, requested, registry)
    try:
        converted = rational(rational(record['value']) * multiplier)
    except (InvalidOperation, ValueError) as exc:
        raise ValueError('Expected a numeric source measurement') from exc
    return dict(evidence, status='present_equivalent' if multiplier == 1 else 'present_convertible',
                factor=str(multiplier), exact_ratio=str(converted), value=display(converted),
                unit=registry.lookup(requested).name)


def cited_ratio(text, registry, *, standalone=False):
    """One explicit equality. Meaning and applicability require semantic review."""
    from .premise_grounding import _quantity_spans
    from decimal import localcontext
    with localcontext() as ctx:
        ctx.prec = 4096
        pairs = sorted(_quantity_spans(text,registry),key=lambda p:p[2])
    if len(pairs)!=2 or text.count('=')!=1 or text[pairs[0][2][1]:pairs[1][2][0]].strip()!='=':
        raise ValueError('Cite a single explicit quantity equality')
    before = text[:pairs[0][2][0]].strip()
    if standalone and (before not in ('','-','•','*') or text[pairs[1][2][1]:].strip() not in ('','.')):
        raise ValueError('A qualified rule remains an evidence obligation')
    if (before.endswith(('+','*','/')) or before.endswith('-') and before!='-'
            or any(ch in text[pairs[1][2][1]:] for ch in '+-*/0123456789')):
        raise ValueError('Expected an isolated equality, without offsets')
    result = [(rational(n)/rational(factor),u) for n,_,_,u,factor in pairs]
    if min(n for n,_ in result)<=0 or result[0][1]==result[1][1]:
        raise ValueError('Expected positive scales in distinct units')
    return result


def cited_ratios(text, registry, *, standalone=False):
    """Parse one or more pure registry-backed scale equalities separated by newlines or semicolons.

    Every non-empty segment in *text* must be a valid standalone scale equality matching
    *registry*; any unrelated prose or condition rejects the entire passage.
    """
    import re
    entries = []
    for seg_match in re.finditer(r'[^\n;]+', text):
        raw_seg = seg_match.group()
        stripped = raw_seg.strip()
        if not stripped:
            continue
        lead = len(raw_seg) - len(raw_seg.lstrip())
        seg_start = seg_match.start() + lead
        seg_end = seg_start + len(stripped)
        a, b = cited_ratio(stripped, registry, standalone=standalone)
        if b[0] / a[0] != scale(a[1], b[1], registry):
            raise ValueError('Cited factor contradicts the unit registry')
        entries.append((a, b, (seg_start, seg_end), stripped))
    if not entries:
        raise ValueError('Cite at least one explicit quantity equality')
    return entries


def contextual_witness(record, requested, rule, registry):
    if (not requested or record.get('unit_provenance') not in ('explicit','shared')
            or rule['kind']!='quote' or rule['conditions'] or rule['scope'] or rule['polarity']!=1):
        raise ValueError('A source scale needs an explicit measurement and cited rule')
    source = registry.lookup(record['unit'])
    target = registry.lookup(requested)
    a,b = cited_ratio(rule['evidence']['quote'],registry)
    if a[1]!=source.name:
        a,b = b,a
    if (a[1],b[1])!=(source.name,target.name):
        raise ValueError('The cited equality must bind the exact source and requested units')
    ratio = rational(b[0]/a[0])
    if source.dimension==target.dimension:
        if ratio!=scale(source.name,target.name,registry):
            raise ValueError('Cited factor contradicts the unit registry')
        return measurement_witness(record,requested,registry)
    converted = rational(rational(record['value'])*ratio)
    return dict(status='present_convertible',basis='source_equality',rule_id=rule['claim_id'],
                source_id=record['claim_id'],source_value=record['value'],source_unit=source.name,
                requested_unit=requested,unit=target.name,exact_ratio=str(converted),
                factor=str(ratio),value=display(converted),conditional_on='reviewed_rule_scope')


def product_signature(label, registry):
    """Expand registered product labels only when each component is itself registered."""
    import re
    from collections import Counter
    if not label:
        return (), rational(1)
    if getattr(registry, 'compositional', False):
        try:
            sig, fac = registry.dimensional_signature(label)
            return sig, rational(fac)
        except ValueError as exc:
            raise LookupError('Unregistered component') from exc
    unit = registry.lookup(label)
    if unit.dimension == 'ratio':
        return (), rational(unit.factor) / rational(100)
    if unit.dimension in ('multiplier', 'score_points', 'count'):
        return (), rational(unit.factor)
    name = unit.name
    if '/' not in name and '*' not in name:
        return ((unit.dimension,1),), rational(unit.factor)
    powers, factor = Counter(), rational(1)
    for i, part in enumerate(name.split('/')):
        for term in part.split('*'):
            if i == 0 and term == '1':
                continue
            match = re.fullmatch(r'([A-Za-z]+)(?:\^?([2-8]))?',term)
            if not match:
                raise LookupError('Opaque component')
            try:
                component = registry.lookup(match[1])
            except ValueError as exc:
                raise LookupError('Unregistered component') from exc
            exponent = (1 if i==0 else -1)*int(match[2] or 1)
            powers[component.dimension] += exponent
            factor = rational(factor*rational(component.factor)**exponent)
    return tuple(sorted((k,v) for k,v in powers.items() if v)),factor


_EXACT_PRODUCT_INDEX_CACHE: dict[int, dict[tuple[tuple[tuple[str, int], ...], Fraction], str | None]] = {}


def _exact_product_index(registry) -> dict[tuple[tuple[tuple[str, int], ...], Fraction], str | None]:
    cache_key = id(registry)
    cached = _EXACT_PRODUCT_INDEX_CACHE.get(cache_key)
    if cached is not None:
        return cached
    index: dict[tuple[tuple[tuple[str, int], ...], Fraction], str | None] = {}
    for unit in registry._units.values():
        try:
            sig, factor = product_signature(unit.name, registry)
        except (LookupError, ValueError, InvalidOperation):
            continue
        if not sig:
            continue
        key = (sig, factor)
        index[key] = None if key in index else unit.name
    _EXACT_PRODUCT_INDEX_CACHE[cache_key] = index
    return index


def dim_signature(unit_name: str | DimSignature | None, registry) -> DimSignature:
    """Return the canonical `DimSignature` for a unit name, existing signature, or None."""
    if isinstance(unit_name, DimSignature):
        return unit_name
    if not unit_name:
        return DimSignature((), rational(1), None)
    if registry is None:
        raise ValueError(f'Cannot resolve unit {unit_name!r} without a unit registry')
    if unit_name == '__compound__':
        raise ValueError('Unresolved compound unit')
    u = registry.lookup(unit_name)
    if u.dimension == 'ratio':
        return DimSignature((), rational(_reg_factor(u, registry) / rational(100)), None)
    if u.dimension in _UNITLESS_DIMS:
        return DimSignature((), _reg_factor(u, registry), u.name)
    sig, fac = product_signature(u.name, registry)
    return DimSignature(sig, fac, u.name)


def mul_signatures(sigs) -> DimSignature:
    """Multiply canonical `DimSignature` objects, summing exponents and multiplying exact factors."""
    powers: Counter[str] = Counter()
    factor = rational(1)
    non_dim_hints: list[str] = []
    dimless_hints: list[str] = []
    for s in sigs:
        powers.update(dict(s.exponents))
        factor = rational(factor * s.factor)
        if s.exponents:
            if s.unit_hint:
                non_dim_hints.append(s.unit_hint)
        elif s.unit_hint:
            dimless_hints.append(s.unit_hint)
    exps = tuple(sorted((k, v) for k, v in powers.items() if v))
    hint = None
    if exps and len(non_dim_hints) == 1:
        hint = non_dim_hints[0]
    elif not exps and not non_dim_hints and len(dimless_hints) == 1:
        hint = dimless_hints[0]
    return DimSignature(exps, factor, hint)


def div_signatures(num: DimSignature, den: DimSignature) -> DimSignature:
    """Divide two canonical `DimSignature` objects, subtracting exponents and dividing exact factors."""
    powers: Counter[str] = Counter(dict(num.exponents))
    powers.subtract(dict(den.exponents))
    factor = rational(num.factor / den.factor)
    exps = tuple(sorted((k, v) for k, v in powers.items() if v))
    hint = num.unit_hint if (den.is_dimensionless and exps) else None
    return DimSignature(exps, factor, hint)


def _format_canonical_sig_expr(exps: tuple[tuple[str, int], ...], registry) -> str | None:
    try:
        num_terms = [
            registry.base(d) if e == 1 else f'{registry.base(d)}^{e}'
            for d, e in exps if e > 0
        ]
        den_terms = [
            registry.base(d) if e == -1 else f'{registry.base(d)}^{-e}'
            for d, e in exps if e < 0
        ]
    except ValueError:
        return None
    num_str = '*'.join(num_terms) if num_terms else '1'
    if not den_terms:
        return num_str if num_terms else None
    den_str = den_terms[0] if len(den_terms) == 1 else '(' + '*'.join(den_terms) + ')'
    return f'{num_str}/{den_str}'


def resolve_signature_unit(
    sig: DimSignature,
    registry,
    *,
    preferred: str | None = None,
    allow_dynamic: bool = True,
) -> tuple[str | None, Fraction] | None:
    """Resolve a `DimSignature` to `(unit_name_or_None, scale_factor)` if uniquely representable.

    Returns `None` when the compound signature has no declared or (when `allow_dynamic=True`)
    compositional unit representation, allowing callers to retain `sig` for further cancellation.
    """
    if registry is None:
        return (None, sig.factor) if sig.is_dimensionless else None
    if sig.is_dimensionless:
        if preferred is not None and preferred != 'inherit':
            try:
                pref_u = registry.lookup(preferred)
            except (ValueError, LookupError):
                pref_u = None
            if pref_u is not None and (is_dimensionless_unit(pref_u.name, registry) or pref_u.dimension == 'ratio'):
                pref_sig = dim_signature(pref_u.name, registry)
                return pref_u.name, rational(sig.factor / pref_sig.factor)
        return None, sig.factor
    if preferred is not None and preferred != 'inherit':
        try:
            pref_u = registry.lookup(preferred)
            pref_sig = dim_signature(pref_u.name, registry)
        except (ValueError, LookupError, InvalidOperation):
            pref_u = None
            pref_sig = None
        if pref_u is not None and pref_sig is not None and pref_sig.exponents == sig.exponents:
            return pref_u.name, rational(sig.factor / pref_sig.factor)
    matched = _exact_product_index(registry).get((sig.exponents, sig.factor))
    if matched is not None:
        return matched, rational(1)
    if sig.is_linear:
        dim = sig.exponents[0][0]
        if sig.unit_hint:
            try:
                h_u = registry.lookup(sig.unit_hint)
            except (ValueError, LookupError):
                h_u = None
            if h_u is not None and h_u.dimension == dim:
                return h_u.name, rational(sig.factor / _reg_factor(h_u, registry))
        try:
            b_name = registry.base(dim)
            b_u = registry.lookup(b_name)
        except (ValueError, LookupError):
            b_u = None
        if b_u is not None:
            return b_u.name, rational(sig.factor / _reg_factor(b_u, registry))
    if allow_dynamic and getattr(registry, 'compositional', False):
        expr = _format_canonical_sig_expr(sig.exponents, registry)
        if expr is not None:
            u_comp = registry.resolve_optional(expr)
            if u_comp is not None:
                comp_sig = dim_signature(u_comp.name, registry)
                if comp_sig.exponents == sig.exponents:
                    return u_comp.name, rational(sig.factor / comp_sig.factor)
    return None


def resolve_exact_product_unit(unit_names, registry) -> str | None:
    """Resolve an unscaled product of concrete registered units (including dimensionless units) to a unique match."""
    if registry is None or len(unit_names) < 2:
        return None
    sigs: list[DimSignature] = []
    for name in unit_names:
        if not name or name == '__compound__':
            return None
        try:
            u_obj = registry.lookup(name)
            if u_obj.dimension == 'ratio':
                return None
            sigs.append(dim_signature(u_obj.name, registry))
        except (LookupError, ValueError, InvalidOperation):
            return None
    combined = mul_signatures(sigs)
    if combined.is_dimensionless:
        return combined.unit_hint if combined.unit_hint and combined.factor == dim_signature(combined.unit_hint, registry).factor else None
    matched = _exact_product_index(registry).get((combined.exponents, combined.factor))
    if matched is not None:
        return matched
    if combined.is_linear and combined.unit_hint:
        try:
            h_u = registry.lookup(combined.unit_hint)
            if h_u.dimension == combined.exponents[0][0] and combined.factor == _reg_factor(h_u, registry):
                return h_u.name
        except (LookupError, ValueError, InvalidOperation):
            pass
    if getattr(registry, 'compositional', False):
        non_dim_names = [n for n in unit_names if not is_dimensionless_unit(n, registry)]
        if len(non_dim_names) >= 2:
            expr = '*'.join(f'({n})' if ('/' in n or '*' in n) else n for n in non_dim_names)
            u_comp = registry.resolve_optional(expr)
            if u_comp is not None:
                if u_comp.dimension.startswith('dim:') and _reg_factor(u_comp, registry) == 1:
                    return registry.base(u_comp.dimension)
                return u_comp.name
    return None


def resolve_exact_quotient_unit(num_unit: str | None, den_unit: str | None, registry) -> str | None:
    """Resolve a quotient of two concrete units in a compositional registry."""
    if (registry is None or not getattr(registry, 'compositional', False)
            or not num_unit or not den_unit or '__compound__' in (num_unit, den_unit)):
        return None
    u0 = registry.resolve_optional(num_unit)
    u1 = registry.resolve_optional(den_unit)
    if u0 is None or u1 is None:
        return None
    non_comp = ('ratio', 'multiplier', 'score_points', 'count')
    if u0.dimension in non_comp or u1.dimension in non_comp or u0.dimension == u1.dimension:
        return None
    num_expr = f'({u0.name})' if '/' in u0.name else u0.name
    den_expr = f'({u1.name})' if ('/' in u1.name or '*' in u1.name) else u1.name
    u_comp = registry.resolve_optional(f'{num_expr}/{den_expr}')
    return u_comp.name if u_comp is not None else None


def carried_scale(carried, target, registry):
    """Exact scale from the unit an evaluated value already carries to the target unit.

    Evaluation may rescale intermediate products. The carried unit records that,
    whereas the operands' original units do not, so they cannot supply this scale.
    """
    have, want = dim_signature(carried, registry), dim_signature(target, registry)
    if have.exponents != want.exponents:
        raise ValueError('Incompatible product dimensions')
    return rational(have.factor / want.factor)


def product_scale(expr, units, target, registry):
    """Exact residual scale after the expression executor's same-dimension divisions."""
    from collections import Counter
    def visit(node):
        if 'input' in node or 'const' in node:
            u = units[node['input']] if 'input' in node else node.get('unit')
            powers, factor = product_signature(u,registry)
            return Counter(dict(powers)),factor,u
        op = node.get('op')
        if op not in ('mul','div','neg','add','sub'):
            raise LookupError('Outside multiplicative fragment')
        parts = [visit(x) for x in node['args']]
        if op=='neg':
            return parts[0]
        if op in ('add', 'sub'):
            dims = {tuple(sorted((k, v) for k, v in p[0].items() if v)) for p in parts}
            if len(dims) != 1:
                raise LookupError('Incompatible additive dimensions in product')
            factors = {p[1] for p in parts}
            if len(factors) == 1:
                return parts[0]
            part_units = [p[2] for p in parts]
            if all(u and u != '__compound__' for u in part_units):
                target_u, _ = additive_scales(part_units, registry)
                p_sig, p_fac = product_signature(target_u, registry)
                return Counter(dict(p_sig)), p_fac, target_u
            raise LookupError('Unaligned compound additive factors')
        if op=='div':
            a,b = (p[2] for p in parts)
            if a and b and '__compound__' not in (a,b) and registry.lookup(a).dimension==registry.lookup(b).dimension:
                return Counter(),rational(1),None
        powers, factor = Counter(),rational(1)
        for i,(dims,mult,_) in enumerate(parts):
            if op=='div' and i:
                powers.subtract(dims)
                factor = rational(factor/mult)
            else:
                powers.update(dims)
                factor = rational(factor*mult)
        typed = [p[2] for p in parts if p[2]]
        if op == 'mul' and len(typed) > 1 and '__compound__' not in typed:
            exact_u = resolve_exact_product_unit(typed, registry)
            return powers, factor, (exact_u if exact_u is not None else '__compound__')
        scalar = len(typed)<=1 and (op=='mul' or not parts[1][2])
        return powers,factor,(typed[0] if typed else None) if scalar else '__compound__'
    want, base = product_signature(target,registry)
    actual, factor, _ = visit(expr)
    if actual != Counter(dict(want)):
        raise ValueError('Incompatible product dimensions')
    return rational(factor/base)
