"""Bounded symbolic certificates for independently executed answer graphs.

Sparse Laurent polynomials use exact coefficients. Divisors must be nonzero
monomials. The domain survives cancellation. Opaque operations are compared
structurally and never simplified by sampling their observed outputs.
"""
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from functools import reduce

from ..semantic.models import canonical, digest
from .precision import rational, resolution
from .branch_proof import NEGATED, _unit_scale_factor, branch_dependencies, reduce_implied_guards, specialize
from .proof_search import expression_dependencies
from .semantic_identity import guard_signature
from .operations import resolve_affine_conversion
from .quantities import (
    DimSignature,
    additive_scales,
    cited_ratio,
    cited_ratios,
    dim_signature,
    div_signatures,
    is_dimensionless_unit,
    mul_signatures,
    carried_scale,
    product_scale,
    quantity_key,
    resolve_exact_product_unit,
    resolve_exact_quotient_unit,
    resolve_signature_unit,
    scale,
)


def constant(n):
    n = rational(n)
    return {(): n} if n else {}


def variable(key):
    return {((key,1),): rational(1)}


@dataclass(frozen=True)
class RationalPoly:
    """Normalized multivariate rational expression `num / den` with `len(den) >= 2` and monic `den`."""
    num: dict
    den: dict


def _mono_inv(poly):
    (key, n), = poly.items()
    return {tuple((k, -p) for k, p in key): rational(1) / n}


def _poly_combine(a, b, product=False):
    if len(a) * len(b) > 4096:
        raise ValueError('Symbolic expansion limit')
    out = {} if product else dict(a)
    for x, u in (a.items() if product else [((), 1)]):
        for y, v in b.items():
            powers = Counter(dict(x))
            powers.update(dict(y))
            key = tuple(sorted((k, n) for k, n in powers.items() if n))
            if len(key) > 64 or any(abs(n) > 128 for _, n in key):
                raise ValueError('Symbolic degree limit')
            value = rational(out.get(key, 0) + u * v)
            if value:
                out[key] = value
            else:
                out.pop(key, None)
            if len(out) > 128:
                raise ValueError('Symbolic term limit')
    return out


def _poly_scale_ratio(a, b):
    """Return constant `c` if polynomial `a == c * b`, else None."""
    if len(a) != len(b) or not a or set(a) != set(b):
        return None
    ratio = None
    for k in a:
        r = rational(a[k] / b[k])
        if ratio is None:
            ratio = r
        elif r != ratio:
            return None
    return ratio


def _monic_poly(poly):
    """Scale a non-empty polynomial so its highest-sorted term has coefficient 1."""
    lead = sorted(poly.items())[-1][1]
    return {k: rational(v / lead) for k, v in poly.items()}


def _reduce_rational(num, den):
    """Reduce `num / den` to canonical plain `dict` (if monomial den or constant ratio) or `RationalPoly`."""
    if not den:
        raise ValueError('Zero polynomial divisor')
    if not num:
        return {}
    if len(den) == 1:
        return _poly_combine(num, _mono_inv(den), product=True)

    # Clear negative exponents & cancel common variable powers across num and den
    all_vars = {k for term in (*num.keys(), *den.keys()) for k, _ in term}
    if all_vars:
        shifts = {}
        num_dicts = [dict(k) for k in num]
        den_dicts = [dict(k) for k in den]
        for v in all_vars:
            min_p = min(d.get(v, 0) for d in (*num_dicts, *den_dicts))
            if min_p:
                shifts[v] = min_p
        if shifts:
            def _shift(pdict):
                shifted = {}
                for k, c in pdict.items():
                    d = dict(k)
                    for v, s in shifts.items():
                        np = d.get(v, 0) - s
                        if np:
                            d[v] = np
                        else:
                            d.pop(v, None)
                    if any(abs(e) > 128 for e in d.values()):
                        raise ValueError('Symbolic degree limit')
                    shifted[tuple(sorted(d.items()))] = c
                return shifted
            num = _shift(num)
            den = _shift(den)

    if len(den) == 1:
        return _poly_combine(num, _mono_inv(den), product=True)

    lead = sorted(den.items())[-1][1]
    num = {k: rational(v / lead) for k, v in num.items()}
    den = {k: rational(v / lead) for k, v in den.items()}

    ratio = _poly_scale_ratio(num, den)
    if ratio is not None:
        return constant(ratio)
    return RationalPoly(num=num, den=den)


def combine(a, b, product=False):
    if not isinstance(a, RationalPoly) and not isinstance(b, RationalPoly):
        return _poly_combine(a, b, product=product)
    na, da = (a.num, a.den) if isinstance(a, RationalPoly) else (a, {(): rational(1)})
    nb, db = (b.num, b.den) if isinstance(b, RationalPoly) else (b, {(): rational(1)})
    if product:
        if not na or not nb:
            return {}
        r1 = _poly_scale_ratio(na, db)
        if r1 is not None:
            return _reduce_rational(_poly_combine(constant(r1), nb, product=True), da)
        r2 = _poly_scale_ratio(nb, da)
        if r2 is not None:
            return _reduce_rational(_poly_combine(na, constant(r2), product=True), db)
        return _reduce_rational(
            _poly_combine(na, nb, product=True),
            _poly_combine(da, db, product=True),
        )
    if not na:
        return b
    if not nb:
        return a
    if da == db:
        return _reduce_rational(_poly_combine(na, nb), da)
    return _reduce_rational(
        _poly_combine(_poly_combine(na, db, product=True), _poly_combine(nb, da, product=True)),
        _poly_combine(da, db, product=True),
    )


def times(a, b):
    return combine(a, b, True)


def inverse(poly, domain):
    if isinstance(poly, RationalPoly):
        if not poly.num:
            raise ValueError('Zero polynomial divisor')
        if len(poly.num) == 1:
            (key, _), = poly.num.items()
            domain.update(k for k, _ in key)
        else:
            domain.add(digest(['nonzero_poly', terms(_monic_poly(poly.num))]))
        return _reduce_rational(poly.den, poly.num)
    if not poly:
        raise ValueError('Zero polynomial divisor')
    if len(poly) == 1:
        (key, _), = poly.items()
        domain.update(k for k, _ in key)
        return _mono_inv(poly)
    domain.add(digest(['nonzero_poly', terms(_monic_poly(poly))]))
    return _reduce_rational({(): rational(1)}, poly)


def terms(poly):
    if isinstance(poly, RationalPoly):
        return ['rational', terms(poly.num), terms(poly.den)]
    return [[[list(pair) for pair in key], str(n)] for key, n in sorted(poly.items())]


def normalize(node, env, registry, domain, output_unit=None):
    if 'input' in node:
        return env[node['input']]
    if 'const' in node:
        u = node.get('unit')
        return constant(node['const']), registry.lookup(u).name if u else None
    op = node['op']
    pairs = [normalize(x,env,registry,domain) for x in node['args']]
    polys, units = zip(*pairs)
    if op in ('add','sub','neg'):
        if op != 'neg' and any(isinstance(u, DimSignature) for u in units):
            sigs = [dim_signature(u, registry) for u in units]
            if len({s.exponents for s in sigs}) != 1:
                raise ValueError('Incompatible compound additive dimensions')
            base_sig = sigs[0]
            resolved_base = resolve_signature_unit(
                base_sig, registry, preferred=output_unit,
                allow_dynamic=getattr(registry, 'compositional', False),
            )
            if resolved_base is not None:
                target_u, _ = resolved_base
                target_sig = dim_signature(target_u, registry) if target_u is not None else DimSignature((), rational(1))
                polys = [times(poly, constant(rational(s.factor / target_sig.factor))) for poly, s in zip(polys, sigs, strict=True)]
                units = (target_u,)
            else:
                raise ValueError('Unresolved additive units')
        elif len(set(units))!=1 or (op!='neg' and output_unit and output_unit!=units[0]):
            if any(isinstance(u, DimSignature) for u in units):
                return times(constant(-1), polys[-1]), units[0]
            target, factors = additive_scales(units,registry,output_unit)
            polys = [times(poly,constant(f)) for poly,f in zip(polys,factors,strict=True)]
            units = (target,)
        if '__compound__' in units:
            raise ValueError('Unresolved additive units')
        if op=='add':
            return reduce(combine,polys),units[0]
        neg = times(constant(-1),polys[-1])
        return (neg if op=='neg' else combine(polys[0],neg)),units[0]
    if op=='round':
        if len(pairs)==2 and (units[1] or 'const' not in node['args'][1]):
            raise ValueError('Rounding precision must be constant')
        places = node['args'][1]['const'] if len(pairs)==2 else 0
        return variable(digest(['round_half_up',terms(polys[0]),'__compound__' if isinstance(units[0], DimSignature) else units[0],places])),units[0]
    if op=='mul':
        typed = [u for u in units if u]
        if not typed:
            return reduce(times,polys), None
        if len(typed) == 1 and not isinstance(typed[0], DimSignature):
            return reduce(times,polys), typed[0]
        if '__compound__' not in typed and registry is not None:
            sigs = [dim_signature(u, registry) for u in units]
            combined = mul_signatures(sigs)
            if combined.is_dimensionless:
                return times(reduce(times, polys), constant(combined.factor)), None
            resolved_u = resolve_signature_unit(
                combined, registry,
                allow_dynamic=getattr(registry, 'compositional', False),
            )
            if resolved_u is not None:
                out_u, scale_fac = resolved_u
                return times(reduce(times, polys), constant(scale_fac)), out_u
            return reduce(times, polys), combined
        return reduce(times,polys), '__compound__'
    if op=='div':
        a,b = units
        value = times(polys[0],inverse(polys[1],domain))
        if not b:
            return value,a
        if '__compound__' in units:
            return value,'__compound__'
        if registry is not None:
            if a and b and not isinstance(a, DimSignature) and not isinstance(b, DimSignature):
                dim_a = registry.lookup(a).dimension
                dim_b = registry.lookup(b).dimension
                if dim_a == dim_b:
                    return times(value,constant(scale(a,b,registry))),None
            q_sig = div_signatures(dim_signature(a, registry), dim_signature(b, registry))
            if q_sig.is_dimensionless:
                return times(value, constant(q_sig.factor)), None
            resolved_u = resolve_signature_unit(
                q_sig, registry,
                allow_dynamic=getattr(registry, 'compositional', False),
            )
            if resolved_u is not None:
                out_u, scale_fac = resolved_u
                return times(value, constant(scale_fac)), out_u
            return value, q_sig
        return value,'__compound__'
    if op in ('sqrt','ln','log10','exp','pow'):
        if any(
            u is not None
            and not (isinstance(u, DimSignature) and u.is_dimensionless)
            and (isinstance(u, DimSignature) or not is_dimensionless_unit(u, registry))
            for u in units
        ):
            raise ValueError('Dimensional operand in nonlinear primitive')
        if op=='sqrt':
            return variable(digest(['pow',terms(polys[0]),terms(constant(Fraction(1,2)))])),None
        if op=='pow':
            exp_poly = polys[1]
            if not exp_poly:
                if isinstance(polys[0], dict):
                    domain.update(k for key in polys[0] for k, _ in key)
                elif isinstance(polys[0], RationalPoly):
                    domain.add(digest(['nonzero_poly', terms(_monic_poly(polys[0].num))]))
                return constant(1),None
            if isinstance(exp_poly, dict) and len(exp_poly)==1 and () in exp_poly:
                exp_val = exp_poly[()]
                if exp_val == 1:
                    return polys[0],None
                if exp_val.denominator == 1 and 2 <= int(exp_val) <= 8:
                    k = int(exp_val)
                    if isinstance(polys[0], RationalPoly) and k <= 6 and len(polys[0].num) <= 3 and len(polys[0].den) <= 3:
                        return reduce(times, [polys[0]] * k),None
                    if isinstance(polys[0], dict) and (len(polys[0]) == 1 or (len(polys[0]) <= 3 and k <= 6)):
                        return reduce(times, [polys[0]] * k),None
            return variable(digest(['pow',terms(polys[0]),terms(exp_poly)])),None
        return variable(digest([op,terms(polys[0])])),None
    raise ValueError('Non-polynomial primitive')


def _norm_unit(u, registry):
    if isinstance(u, DimSignature):
        return None if u.is_dimensionless else '__compound__'
    if u is None or is_dimensionless_unit(u, registry):
        return None
    return registry.lookup(u).name if registry else u


def atom(f, registry=None):
    # A proof variable binds a scoped property to evidence. Provenance is
    # checked separately from the property's unit-neutral semantic identity.
    ref = f['evidence']
    unit = f['unit']
    if registry and unit:
        dim = registry.lookup(unit).dimension
        dimension = None if dim in ('score_points', 'ratio', 'count') else dim
    else:
        dimension = unit
    return digest([f['semantic_id'] or f['predicate'], f['entity'], f['polarity'],
                   f['kind'], dimension, f['revision_mode'], f['scope'], f['conditions'],
                   ref['document_id'],ref['revision']])


def fixed_scales(goal,facts,registry):
    """Only explicit definitions corroborated by the registry can be constants."""
    result = {}
    for pid in goal['proof']['operand_leaves']:
        f = facts[pid]
        if (pid in goal['proof']['applicability_leaves'] or f['kind']!='literal'
                or not f['value_fixed_by_source'] or f['unit_provenance']!='explicit'
                or f['scope'] or f['conditions'] or f['polarity']!=1):
            continue
        try:
            a,b = cited_ratio(f['evidence']['quote'],registry,standalone=True)
            if b[0]/a[0]!=scale(a[1],b[1],registry):
                continue
            if (rational(f['value']),f['unit']) in (a,b):
                result[pid] = dict(source=a[1],target=b[1],factor=str(b[0]/a[0]),
                                   citation=digest(f['evidence']))
        except (ValueError,ArithmeticError):
            continue
    return result


def scale_step(step, factors, facts, rules, registry):
    # A numeric equality in an observation alone never makes it replaceable.
    operands = step['premises']
    fixed = [p for p in operands if p in factors]
    if len(operands)!=2 or len(fixed)!=1 or step['operation'] not in rules or step['applicability']:
        return False
    pid = fixed[0]
    other = next(p for p in operands if p!=pid)
    if other not in facts:
        return False
    source = facts[other]['unit']
    target = step['recomputed_unit']
    if not source or not target or {source,target}!={factors[pid]['source'],factors[pid]['target']}:
        return False
    spec = rules[step['operation']]
    env = {name:(constant(facts[p]['value']) if p==pid else variable('x'),facts[p]['unit'])
           for name,p in zip(spec['inputs'],operands,strict=True)}
    domain = set()
    value,unit = normalize(spec['expression'],env,registry,domain)
    return not domain and unit==target and value==times(variable('x'),constant(scale(source,target,registry)))


def route_expression(node, bindings):
    if 'input' in node:
        return {'argument':bindings[node['input']]}
    if 'const' in node:
        return node
    return {'op':node['op'],'args':[route_expression(arg,bindings) for arg in node['args']]}


def guard_key(identity, guard, registry=None):
    return digest([identity,guard_signature(guard,registry)])


def registry_citation(rule,uses,registry):
    """Discharge only pure-scale passages whose equalities match every executed conversion."""
    if not uses or any(s['operation']!='unit_conversion' or s['applicability'] for s in uses):
        return None
    try:
        entries = cited_ratios(rule['evidence']['quote'],registry,standalone=True)
        if len(entries) == 1:
            a, b, _, _ = entries[0]
            ratio = scale(a[1],b[1],registry)
            if b[0]/a[0]!=ratio or any({s['details']['source_unit'],s['details']['target_unit']}!=
                                        {a[1],b[1]} for s in uses):
                return None
            return dict(source=a[1],target=b[1],factor=str(ratio),citation=digest(rule['evidence']))
        by_pair = {}
        for a, b, span, seg_text in entries:
            by_pair.setdefault(frozenset((a[1], b[1])), (a, b, span, seg_text))
        matched = []
        seen_spans = set()
        ev = rule['evidence']
        for use in uses:
            src = use['details']['source_unit']
            tgt = use['details']['target_unit']
            hit = by_pair.get(frozenset((src, tgt)))
            if hit is None:
                return None
            _, _, (rs, re_), seg_text = hit
            if (rs, re_) in seen_spans:
                continue
            seen_spans.add((rs, re_))
            a, b, _, _ = hit
            ratio = scale(a[1], b[1], registry)
            sub_ev = dict(
                document_id=ev['document_id'],
                revision=ev['revision'],
                start=ev['start'] + rs,
                end=ev['start'] + re_,
                quote=seg_text,
            )
            matched.append(dict(
                source=a[1],
                target=b[1],
                factor=str(ratio),
                citation=digest(sub_ev),
                evidence=sub_ev,
            ))
        if not matched:
            return None
        return dict(passage_citation=digest(ev), conversions=matched)
    except (ValueError,ArithmeticError,KeyError):
        return None


def signature(goal, facts, plan, registry):
    rules = {op['name']:op for op in plan['proposed_operations']}
    path = next(p for p in plan['goals'] if p['goal_id']==goal['goal_id'])
    meta = {s['step_id']:s for s in path['steps']}
    candidates = fixed_scales(goal,facts,registry)
    fixed = {pid:c for pid,c in candidates.items() if all(
        scale_step(s,candidates,facts,rules,registry)
        for s in goal['verified_steps'] if pid in s['premises'])}
    for pid in goal['proof']['rule_leaves']:
        uses = [s for s in goal['verified_steps'] if pid in s['rule_sources']]
        registered = registry_citation(facts[pid],uses,registry)
        if registered:
            fixed[pid] = registered
    env, bound_specs, domain, steps = {}, {}, set(), []
    symbols, pid_to_symbol, var_dims = set(), {}, {}
    producers, domains, executed_deps, domain_deps = {}, {}, {}, {}
    step_guards, step_branches, step_assumptions = {}, {}, {}
    step_rules, step_app_leaves, step_opaque = {}, {}, {}
    observations = {}
    for pid in goal['proof']['operand_leaves']:
        f = facts[pid]
        if pid in fixed:
            env[pid] = constant(f['value']), f['unit']
        else:
            key = atom(f,registry)
            if key in symbols:
                raise ValueError('Nonunique operand identity')
            symbols.add(key)
            pid_to_symbol[pid] = key
            # Symbols denote base quantities. Recover the local scale for each expression.
            unit = f['unit']
            if unit:
                u_obj = registry.lookup(unit)
                raw_fac = rational(registry.exact_factor(u_obj)) if hasattr(registry, 'exact_factor') else rational(u_obj.factor)
                factor = (
                    raw_fac / rational(100)
                    if u_obj.dimension == 'ratio'
                    else raw_fac
                )
                raw_dim = u_obj.dimension
                var_dims[key] = None if raw_dim in ('score_points', 'ratio', 'count') else raw_dim
            else:
                factor = 1
                var_dims[key] = None
            env[pid] = times(variable(key),constant(rational(1)/factor)),unit
            observations[key] = f['value']
    routes = {key:digest([terms(poly),unit]) for key,(poly,unit) in env.items()}
    for st in goal['verified_steps']:
        op = st['operation']
        raw = meta[st['step_id']]
        cid = st['conclusion_id']
        executed_deps[cid] = set(st['premises'])
        domain_deps[cid] = set(st['premises'])
        local_domain = domains[cid] = set()
        step_guards[cid] = []
        step_branches[cid] = []
        step_assumptions[cid] = list(raw.get('assumptions',[]))
        step_rules[cid] = list(st['rule_sources'])
        step_app_leaves[cid] = [g['fact_id'] for g in st['applicability']]
        for guard in st['applicability']:
            # Each guard was checked on the executed path. Conjunction is idempotent.
            fact = facts[guard['fact_id']]
            fact_atom = atom(fact, registry)
            if guard.get('operator') in NEGATED and type(guard.get('value')) in (int, float):
                dim, base_val = quantity_key(guard, registry)
                if fact.get('unit'):
                    raw_dim = registry.lookup(fact['unit']).dimension
                    fact_dim = None if raw_dim in ('score_points', 'ratio', 'count') else raw_dim
                else:
                    fact_dim = None
                if fact_dim == dim:
                    gkey = digest(['bound_condition', fact_atom, guard['operator'], str(base_val), dim])
                    bound_specs[gkey] = {
                        'operand_key': fact_atom,
                        'operator': guard['operator'],
                        'threshold': str(base_val),
                        'raw_threshold': str(guard['value']),
                        'unit_factor': str(_unit_scale_factor(guard.get('unit'), registry)),
                        'dimension': dim,
                        'guard_key': gkey,
                    }
                    step_guards[cid].append((guard['fact_id'], gkey))
                    continue
            gkey = guard_key(fact_atom, guard, registry)
            if guard.get('operator') in ('eq', 'ne'):
                bound_specs[gkey] = {
                    'operand_key': fact_atom,
                    'operator': guard['operator'],
                    'value_key': digest(guard_signature({'operator': 'eq', 'value': guard['value'], 'unit': guard.get('unit')}, registry)),
                    'guard_key': gkey,
                }
            step_guards[cid].append((guard['fact_id'], gkey))
        args = [env[p] for p in st['premises']]
        unit = st['recomputed_unit']
        sources = [routes[p] for p in st['premises']]
        if op in rules:
            spec = rules[op]
            if spec.get('input_units') or st['details'].get('unit_interpreted'):
                raise ValueError('Unresolved unit interpretation')
            expr = spec['expression']
            refs = dict(zip(spec['inputs'],st['premises'],strict=True))
            inputs = dict(zip(spec['inputs'],args,strict=True))
            bindings = {k:[terms(p),u] for k,(p,u) in inputs.items()}
            selected, checks = specialize(expr,st,refs,bindings,producers,facts,registry,var_dims=var_dims)
            step_branches[cid] = list(checks)
            for check in checks:
                if 'guard_keys' in check:
                    for gkey in check['guard_keys']:
                        step_guards[cid].append(('dynamic', gkey))
                    for gkey, norm_bound in (check.get('normalized_bounds') or {}).items():
                        bound_specs[gkey] = norm_bound
                elif 'guard_key' in check:
                    step_guards[cid].append(('dynamic',check['guard_key']))
                    if 'normalized_bound' in check:
                        bound_specs[check['guard_key']] = check['normalized_bound']
            if checks:
                executed_deps[cid], domain_deps[cid] = branch_dependencies(expr,st,refs,checks)
            preferred = None if expr.get('op')=='if' else unit
            value, inferred = normalize(selected,inputs,registry,local_domain,preferred)
            can_product_scale = (
                inferred == '__compound__'
                or isinstance(inferred, DimSignature)
                or (
                    unit is not None
                    and inferred is None
                    and registry.lookup(unit).dimension == 'ratio'
                    and expr.get('op') in ('mul', 'div')
                )
                or (
                    unit is not None
                    and inferred is not None
                    and _norm_unit(inferred, registry) != _norm_unit(unit, registry)
                    and not is_dimensionless_unit(unit, registry)
                    and expr.get('op') in ('mul', 'div')
                )
            )
            if can_product_scale and st['details'].get('product_factor'):
                bindings = {k:u for k,(_,u) in zip(spec['inputs'],args,strict=True)}
                factor = (product_scale(expr,bindings,unit,registry) if inferred=='__compound__'
                          else carried_scale(inferred,unit,registry))
                if str(factor)!=st['details']['product_factor']:
                    raise ValueError('Product scale mismatch')
                value, inferred = times(value,constant(factor)),unit
            if _norm_unit(inferred, registry) != _norm_unit(unit, registry):
                raise ValueError('Unresolved result dimension')
            steps.append(digest([route_expression(expr,dict(zip(spec['inputs'],sources))),unit]))
        elif op=='unit_conversion' and len(args)==1:
            src_u = registry.lookup(args[0][1])
            tgt_u = registry.lookup(unit)
            if src_u.dimension != tgt_u.dimension:
                raw_params = dict(raw.get('parameters') or {})
                details = st.get('details') or {}
                eff_params = dict(raw_params)
                if 'valence' not in eff_params and details.get('valence') is not None:
                    eff_params['valence'] = details['valence']
                if details.get('affine_conversion') == 'parametric_affine':
                    if 'scale' not in eff_params and details.get('parametric_scale') is not None:
                        eff_params['scale'] = details['parametric_scale']
                    if 'offset' not in eff_params and details.get('parametric_offset') is not None:
                        eff_params['offset'] = details['parametric_offset']
                spec = resolve_affine_conversion(src_u, tgt_u, eff_params, registry)
                if spec is None:
                    raise ValueError('Incompatible conversion dimensions')
                if spec['mode'] == 'electrolyte_valence':
                    valence = spec['details']['valence']
                    if details.get('conversion_factor') is not None and details.get('conversion_factor') != str(spec['scale']):
                        raise ValueError('Electrolyte conversion factor mismatch')
                    value = times(args[0][0], constant(spec['scale']))
                    step_assumptions[cid].append(spec['assumption'])
                    steps.append(digest([op, sources, args[0][1], unit, 'valence', valence]))
                elif spec['mode'] == 'parametric_affine':
                    if not st.get('rule_sources'):
                        raise ValueError('Parametric unit conversion requires cited rule_sources')
                    if details.get('parametric_scale') is not None and details.get('parametric_scale') != str(spec['scale']):
                        raise ValueError('Parametric conversion scale mismatch')
                    if details.get('parametric_offset') is not None and details.get('parametric_offset') != str(spec['offset']):
                        raise ValueError('Parametric conversion offset mismatch')
                    scaled = times(args[0][0], constant(spec['scale']))
                    value = combine(scaled, constant(spec['offset'])) if spec['offset'] else scaled
                    steps.append(digest([op, sources, args[0][1], unit, 'parametric', str(spec['scale']), str(spec['offset']), list(st['rule_sources'])]))
                else:
                    if details.get('affine_conversion') is not None and details.get('affine_conversion') != spec['mode']:
                        raise ValueError('Temperature affine conversion mode mismatch')
                    scaled = times(args[0][0], constant(spec['scale']))
                    value = combine(scaled, constant(spec['offset'])) if spec['offset'] else scaled
                    steps.append(digest([op, sources, args[0][1], unit, spec['mode']]))
            else:
                value = times(args[0][0],constant(scale(args[0][1],unit,registry)))
                steps.append(digest([op,sources,args[0][1],unit]))
        else:
            normalized_builtin = False
            builtin_op_map = {
                'add': 'add', 'sum': 'add',
                'sub': 'sub', 'subtract': 'sub', 'diff': 'sub',
                'mul': 'mul', 'multiply': 'mul', 'prod': 'mul',
                'div': 'div', 'divide': 'div', 'ratio': 'div',
            }
            details = st.get('details') or {}
            if not raw.get('parameters') and not details.get('unit_interpreted'):
                if op == 'identity' and len(args) == 1:
                    cand_value, inferred = args[0]
                    try:
                        if _norm_unit(inferred, registry) == _norm_unit(unit, registry):
                            value = cand_value
                            steps.append(digest(['identity', sources, unit]))
                            normalized_builtin = True
                    except (ValueError, KeyError, ArithmeticError):
                        pass
                elif op in builtin_op_map:
                    canon_op = builtin_op_map[op]
                    valid_arity = (
                        len(args) >= 2 if canon_op in ('add', 'mul') else len(args) == 2
                    )
                    if valid_arity:
                        try:
                            synth_expr = {'op': canon_op, 'args': [{'input': f'_a{i}'} for i in range(len(args))]}
                            synth_inputs = {f'_a{i}': arg for i, arg in enumerate(args)}
                            cand_domain = set()
                            cand_value, inferred = normalize(synth_expr, synth_inputs, registry, cand_domain, unit)
                            can_product_scale = (
                                canon_op in ('mul', 'div')
                                and (
                                    inferred == '__compound__'
                                    or isinstance(inferred, DimSignature)
                                    or (
                                        unit is not None
                                        and inferred is None
                                        and registry.lookup(unit).dimension == 'ratio'
                                    )
                                    or (
                                        unit is not None
                                        and inferred is not None
                                        and _norm_unit(inferred, registry) != _norm_unit(unit, registry)
                                        and not is_dimensionless_unit(unit, registry)
                                    )
                                )
                            )
                            if can_product_scale and details.get('product_factor'):
                                unit_bindings = {f'_a{i}': u for i, (_, u) in enumerate(args)}
                                factor = (product_scale(synth_expr, unit_bindings, unit, registry)
                                          if inferred == '__compound__' else carried_scale(inferred, unit, registry))
                                if str(factor) != details['product_factor']:
                                    raise ValueError('Product scale mismatch')
                                cand_value, inferred = times(cand_value, constant(factor)), unit
                            if _norm_unit(inferred, registry) == _norm_unit(unit, registry):
                                value = cand_value
                                local_domain.update(cand_domain)
                                steps.append(digest([canon_op, sources, unit]))
                                normalized_builtin = True
                        except (ValueError, KeyError, ArithmeticError):
                            pass
            if not normalized_builtin:
                # Congruence only, including date_offset and other non-arithmetic nodes.
                opaque_params = raw.get('parameters')
                if op in ('temporal_duration', 'duration') and isinstance(opaque_params, dict):
                    opaque_params = {
                        k: v for k, v in opaque_params.items()
                        if k not in ('unit', 'duration_unit', 'target_unit')
                    } or None
                opaque = digest([op,st['operation_version'],opaque_params,raw.get('rule_id'),
                                 raw.get('rule_version'),unit,
                                 [[terms(poly),u] for poly,u in args]])
                value = variable(opaque)
                # Preserve the domain of catalog nodes even if algebra cancels them.
                symbols.add(opaque)
                step_opaque[cid] = opaque
                steps.append(digest([opaque,sources]))
        producers[cid] = st,raw.get('selector_source')
        env[st['conclusion_id']] = value,unit
        routes[st['conclusion_id']] = steps[-1]
    value,unit = env[goal['proof']['root']]
    executed_nodes = {goal['proof']['root']}
    for cid in reversed(list(executed_deps)):
        if cid in executed_nodes:
            executed_nodes.update(executed_deps[cid])
    domain_nodes = {goal['proof']['root']}
    for cid in reversed(list(domain_deps)):
        if cid in domain_nodes:
            domain_nodes.update(domain_deps[cid])
            domain.update(domains[cid])
    active_cids = [st['conclusion_id'] for st in goal['verified_steps'] if st['conclusion_id'] in executed_nodes]
    active_guards = [g for cid in active_cids for g in step_guards[cid]]
    active_branches = [b for cid in active_cids for b in step_branches[cid]]
    active_assumptions = list(plan.get('assumptions',[])) + [a for cid in active_cids for a in step_assumptions[cid]]
    active_operand_leaves = sorted(pid for pid in goal['proof']['operand_leaves'] if pid in executed_nodes)
    active_rule_leaves = sorted({pid for cid in active_cids for pid in step_rules[cid]})
    active_app_leaves = sorted({pid for cid in active_cids for pid in step_app_leaves[cid]})
    active_symbols = (
        {pid_to_symbol[pid] for pid in active_operand_leaves if pid in pid_to_symbol}
        | {atom(facts[pid], registry) for pid in active_app_leaves if pid in facts and pid not in fixed}
        | {step_opaque[cid] for cid in active_cids if cid in step_opaque}
    )
    active_fixed = {pid: fixed[pid] for pid in fixed if pid in active_operand_leaves or pid in active_rule_leaves}
    conditional = set().union(*(v for k,v in domains.items() if k in executed_nodes and k not in domain_nodes)) - domain
    if conditional and not any('corroboration' in c for c in active_branches):
        raise ValueError('Unbound selector domain')
    local_nonzero = {}
    for key in sorted(conditional):
        if key not in observations:
            continue
        observed = rational(observations[key])
        if not observed:
            raise ValueError('Undefined selector')
        local_nonzero[key] = str(observed)
    operand_observations = {}
    for pid in sorted(set(active_operand_leaves) | set(active_app_leaves)):
        if pid in fixed:
            continue
        f = facts.get(pid)
        if not f or f.get('kind') == 'quote':
            continue
        op_sym = pid_to_symbol.get(pid) or atom(f, registry)
        f_val = f.get('value')
        obs_entry = {}
        if f_val is not None:
            obs_entry['value_key'] = digest(guard_signature({'operator': 'eq', 'value': f_val, 'unit': f.get('unit')}, registry))
        if not isinstance(f_val, bool) and isinstance(f_val, (int, float)):
            _, base_val = quantity_key(f, registry)
            f_factor = _unit_scale_factor(f.get('unit'), registry)
            q = resolution(f['evidence']['quote'], f_val)
            obs_entry['base_value'] = str(base_val)
            obs_entry['base_quantum'] = str(rational(q * f_factor)) if q is not None else None
        if obs_entry:
            operand_observations[op_sym] = obs_entry
    reduced_guards = reduce_implied_guards(active_guards, bound_specs)
    form = dict(version='exact-expression-3', terms=terms(value), unit=_norm_unit(unit, registry),
                nonzero=sorted(domain), inputs=sorted(active_symbols),
                guards=reduced_guards,
                assumptions=sorted(map(canonical,active_assumptions)))
    return dict(form=form, fingerprint=digest(form), route=routes[goal['proof']['root']], registered_scales=active_fixed,
                decisions=active_branches, selector_nonzero=local_nonzero,
                bound_specs={k: bound_specs[k] for k in reduced_guards if k in bound_specs},
                operand_observations=operand_observations,
                active_leaves=dict(operand_leaves=active_operand_leaves, rule_leaves=active_rule_leaves,
                                   applicability_leaves=active_app_leaves))


def certify(vp,plan,registry):
    facts = {f['claim_id']:f for f in vp['evidence_checks']}
    for g in vp['goals']:
        if g['derivation_status']!='valid':
            continue
        try:
            g['operation_certificate'] = signature(g,facts,plan,registry)
        except (LookupError,ValueError,ArithmeticError,TypeError,StopIteration,RecursionError):
            g['operation_certificate'] = dict(status='outside_supported_fragment')


def equivalent(old,new):
    return bool(old.get('form') and old['form']==new.get('form')
                and old.get('fingerprint')==new.get('fingerprint')==digest(old['form']))


def _holds_bound(val, op, threshold):
    if op == 'lt':
        return val < threshold
    if op == 'le':
        return val <= threshold
    if op == 'gt':
        return val > threshold
    if op == 'ge':
        return val >= threshold
    return False


def _match_lattice_pair(s1, s2, obs1, obs2):
    if not isinstance(s1, dict) or not isinstance(s2, dict):
        return False
    op_key = s1.get('operand_key')
    if not op_key or op_key != s2.get('operand_key') or s1.get('dimension') != s2.get('dimension'):
        return False
    op1, op2 = s1.get('operator'), s2.get('operator')
    if {op1, op2} == {'le', 'lt'}:
        upper = True
        closed_spec, strict_spec = (s1, s2) if op1 == 'le' else (s2, s1)
    elif {op1, op2} == {'ge', 'gt'}:
        upper = False
        closed_spec, strict_spec = (s1, s2) if op1 == 'ge' else (s2, s1)
    else:
        return False
    try:
        t_closed = rational(Fraction(closed_spec['threshold']))
        t_strict = rational(Fraction(strict_spec['threshold']))
        raw_str = closed_spec.get('raw_threshold')
        factor_str = closed_spec.get('unit_factor')
        if raw_str is None or factor_str is None:
            return False
        exp = Decimal(str(raw_str)).as_tuple().exponent
        if not isinstance(exp, int):
            return False
        q_closed = rational((Fraction(10) ** exp) * rational(Fraction(factor_str)))
    except (KeyError, ValueError, TypeError, ArithmeticError, InvalidOperation):
        return False
    if q_closed <= 0:
        return False
    if upper and not (t_strict > t_closed):
        return False
    if not upper and not (t_closed > t_strict):
        return False
    if abs(t_strict - t_closed) != q_closed or (t_strict / q_closed).denominator != 1:
        return False
    for obs_map in (obs1, obs2):
        entry = (obs_map or {}).get(op_key)
        if not isinstance(entry, dict):
            continue
        bq = entry.get('base_quantum')
        if bq is not None:
            try:
                if rational(Fraction(bq)) < q_closed:
                    return False
            except (ValueError, TypeError, ArithmeticError):
                return False
        bv = entry.get('base_value')
        if bv is not None:
            try:
                v = rational(Fraction(bv))
            except (ValueError, TypeError, ArithmeticError):
                return False
            if not (_holds_bound(v, op1, rational(Fraction(s1['threshold'])))
                    and _holds_bound(v, op2, rational(Fraction(s2['threshold'])))):
                return False
    return True


def _match_eq_ne_guard_pair(s1, s2, obs1, obs2):
    if not isinstance(s1, dict) or not isinstance(s2, dict):
        return False
    op_key = s1.get('operand_key')
    if not op_key or op_key != s2.get('operand_key'):
        return False
    op1, op2 = s1.get('operator'), s2.get('operator')
    if {op1, op2} != {'eq', 'ne'}:
        return False
    eq_spec, ne_spec = (s1, s2) if op1 == 'eq' else (s2, s1)
    vk_eq = eq_spec.get('value_key')
    vk_ne = ne_spec.get('value_key')
    if not vk_eq or not vk_ne or vk_eq == vk_ne:
        return False
    e1 = (obs1 or {}).get(op_key)
    e2 = (obs2 or {}).get(op_key)
    if not isinstance(e1, dict) or not isinstance(e2, dict):
        return False
    return e1.get('value_key') == vk_eq and e2.get('value_key') == vk_eq


def lattice_equivalent(old, new):
    """Prove exact equivalence when two valid proofs differ only by discrete-lattice or {eq, ne} entailed bounds."""
    if not (old.get('form') and new.get('form') and equivalent(old, old) and equivalent(new, new)):
        return False
    of, nf = old['form'], new['form']
    if set(of) != set(nf):
        return False
    if any(of[k] != nf[k] for k in of if k != 'guards'):
        return False
    og, ng = of['guards'], nf['guards']
    if len(set(og)) != len(og) or len(set(ng)) != len(ng):
        return False
    only1 = sorted(set(og) - set(ng))
    only2 = sorted(set(ng) - set(og))
    if not only1 or len(only1) != len(only2) or len(only1) > 16:
        return False
    bs1 = old.get('bound_specs') or {}
    bs2 = new.get('bound_specs') or {}
    obs1 = old.get('operand_observations') or {}
    obs2 = new.get('operand_observations') or {}
    adj = [
        [
            j for j, k2 in enumerate(only2)
            if _match_lattice_pair(bs1.get(k1), bs2.get(k2), obs1, obs2)
            or _match_eq_ne_guard_pair(bs1.get(k1), bs2.get(k2), obs1, obs2)
        ]
        for k1 in only1
    ]
    if any(not opts for opts in adj):
        return False
    used = set()

    def backtrack(idx):
        if idx == len(only1):
            return True
        for j in adj[idx]:
            if j not in used:
                used.add(j)
                if backtrack(idx + 1):
                    return True
                used.remove(j)
        return False

    return backtrack(0)
