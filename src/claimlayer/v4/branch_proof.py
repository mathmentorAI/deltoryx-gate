"""Path certificates for the closed expression interpreter. No model-supplied verdicts."""
from __future__ import annotations

from fractions import Fraction
from typing import Any

from ..semantic.models import canonical, digest
from .precision import interval, rational, resolution
from .quantities import quantity_key
from .semantic_identity import guard_signature

NEGATED = {'lt':'ge','le':'gt','gt':'le','ge':'lt'}
FLIP = {'lt':'gt','le':'ge','gt':'lt','ge':'le'}
EQ_NEGATED = {'eq':'ne','ne':'eq'}
_TEMPERATURE_DIMENSIONS = frozenset({'temperature_c', 'temperature_f', 'temperature_k'})


def implies(operator, bound, required, threshold):
    """Does a one-sided inequality entail the executed comparison?"""
    if operator not in NEGATED or required not in NEGATED or operator[0]!=required[0]:
        return False
    if bound == threshold:
        return operator == required or operator in ('gt','lt')
    return bound > threshold if operator[0]=='g' else bound < threshold


def stable(bounds, operator, threshold):
    lo, hi, left_closed, right_closed = bounds
    return {'ge':lo >= threshold, 'gt':lo > threshold or (lo == threshold and not left_closed),
            'le':hi <= threshold, 'lt':hi < threshold or (hi == threshold and not right_closed)}[operator]


def corroboration(test, truth, refs, producers, facts, guards, registry):
    """A reviewed intermediate and a fresh static selector must establish the same branch."""
    if test.get('op') not in NEGATED:
        return None
    left, right = test['args']
    if 'input' not in left or type(right.get('const')) not in (int,float):
        return None
    cid = refs[left['input']]
    producer = producers.get(cid)
    if not producer:
        return None
    step, source_id = producer
    source = facts.get(source_id)
    if (not source or source['kind']!='literal' or not source.get('semantic_id')
            or source['polarity']!=1 or not source.get('value_fixed_by_source')
            or source['scope'] or source['conditions'] or source['revision_mode']!='source'
            or source.get('event') or source.get('anchor_reference') or source.get('direction')
            or source['unit_provenance'] not in ('explicit','none')
            or step['output']['subject']!=source['entity'] or step['output'].get('scope')
            or step['output'].get('conditions') or step['output']['revision']!='source'):
        return None
    op = test['op'] if truth else NEGATED[test['op']]
    dim, cut = quantity_key(dict(value=right['const'],unit=right.get('unit')),registry)
    actual_dim, actual = quantity_key(dict(value=step['recomputed_value'],unit=step['recomputed_unit'],
                                           exact_ratio=step['details'].get('exact_ratio')),registry)
    source_dim, reading = quantity_key(source,registry)
    if dim!=actual_dim or dim!=source_dim:
        return None
    matching = []
    for guard in guards:
        if guard['fact_id']!=source_id or guard['operator'] not in NEGATED:
            continue
        guard_dim, bound = quantity_key(guard,registry)
        if guard_dim==dim and implies(guard['operator'],bound,op,cut):
            matching.append((guard,bound))
    if not matching:
        return None
    quantum = resolution(source['evidence']['quote'],source['value'])
    if not quantum:
        return None
    factor = rational(registry.exact_factor(source['unit'])) if source['unit'] else 1
    bounds = interval(source['value'],quantum,factor)
    lo, hi, lc, rc = bounds
    if not ((lo < actual or (lc and lo==actual)) and (actual < hi or (rc and actual==hi))):
        raise ValueError('Derived selector is outside the cited reading interval')
    if not stable(bounds,op,cut):
        return None
    for guard,bound in matching:
        if stable(bounds,guard['operator'],bound):
            return dict(source_id=source_id,semantic_id=source['semantic_id'],derived_id=cid,
                        source_base=str(reading),computed_base=str(actual),dimension=dim,
                        interval=[str(lo),str(hi),lc,rc],operator=op,threshold=str(cut),
                        guard=guard_signature(guard,registry),source_digest=digest(source['evidence']))
    return None


def _is_numeric_const_node(node):
    if not isinstance(node, dict) or set(node) - {'const', 'unit'} or 'const' not in node:
        return False
    val = node.get('const')
    if isinstance(val, bool) or val is None:
        return False
    try:
        rational(val)
        return True
    except (ValueError, TypeError, ArithmeticError):
        return False


def _terms_to_base(poly_terms, unit_name, registry):
    if not unit_name or registry is None:
        return poly_terms, None
    unit_obj = registry.lookup(unit_name)
    raw_fac = rational(registry.exact_factor(unit_obj)) if hasattr(registry, 'exact_factor') else rational(unit_obj.factor)
    factor = raw_fac / rational(100) if unit_obj.dimension == 'ratio' else raw_fac
    scaled = []
    for key_pairs, coeff_str in poly_terms:
        coeff = rational(Fraction(coeff_str)) * factor
        if coeff:
            scaled.append([key_pairs, str(coeff)])
    dim = None if unit_obj.dimension in ('score_points', 'ratio', 'count') else unit_obj.dimension
    return sorted(scaled), dim


def _convert_bound_to_base(bound_node, registry):
    if not isinstance(bound_node, dict):
        return bound_node
    if 'argument' in bound_node:
        poly_terms, u_name = bound_node['argument']
        base_terms, dim = _terms_to_base(poly_terms, u_name, registry)
        return {'base_argument': base_terms, 'dimension': dim}
    if 'op' in bound_node and 'args' in bound_node:
        return {'op': bound_node['op'], 'args': [_convert_bound_to_base(a, registry) for a in bound_node['args']]}
    return bound_node


def _single_fact_var_from_terms(base_terms):
    if (
        isinstance(base_terms, list)
        and len(base_terms) == 1
        and len(base_terms[0]) == 2
        and len(base_terms[0][0]) == 1
        and base_terms[0][0][0][1] == 1
        and rational(Fraction(base_terms[0][1])) == 1
    ):
        return base_terms[0][0][0][0]
    return None


def _univariate_affine_from_terms(base_terms):
    """Return (var, a, b) when base_terms encodes a*var + b with a != 0, else None."""
    if not isinstance(base_terms, list) or not base_terms:
        return None
    var_name = None
    slope = rational(0)
    offset = rational(0)
    for entry in base_terms:
        if not isinstance(entry, list) or len(entry) != 2:
            return None
        key_pairs, coeff_str = entry
        coeff = rational(Fraction(coeff_str))
        if key_pairs == []:
            offset = rational(offset + coeff)
        elif (
            isinstance(key_pairs, list)
            and len(key_pairs) == 1
            and isinstance(key_pairs[0], list)
            and len(key_pairs[0]) == 2
            and key_pairs[0][1] == 1
        ):
            name = key_pairs[0][0]
            if var_name is None:
                var_name = name
            elif var_name != name:
                return None
            slope = rational(slope + coeff)
        else:
            return None
    if var_name is None or slope == 0:
        return None
    return var_name, slope, offset


def _expr_dimension(node, bindings, registry):
    if not isinstance(node, dict) or registry is None:
        return None, False
    if 'input' in node:
        entry = bindings.get(node['input']) if bindings else None
        if not entry or entry[1] is None:
            return None, True
        dim = registry.lookup(entry[1]).dimension
        return (None if dim in ('score_points', 'ratio', 'count') else dim), True
    if 'const' in node:
        u = node.get('unit')
        if not u:
            return None, True
        dim = registry.lookup(u).dimension
        return (None if dim in ('score_points', 'ratio', 'count') else dim), True
    return None, False


def _canonical_pair_guard(b_left, op, b_right):
    """Canonicalize two-sided relational guards into a symmetric normal form."""
    if canonical(b_left) > canonical(b_right):
        b_left, b_right = b_right, b_left
        op = FLIP[op]
    return digest(['pair_condition', b_left, op, b_right])


def _has_branch_node(node):
    if not isinstance(node, dict):
        return False
    if node.get('op') in ('if', 'min', 'max'):
        return True
    return any(_has_branch_node(a) for a in (node.get('args') or ()))


def _rational_to_exact_const(rat: Fraction) -> int | str | None:
    """Represent a rational exactly as an int or finite Decimal string if exact; else None."""
    if rat.denominator == 1:
        return int(rat.numerator)
    d = rat.denominator
    twos = 0
    fives = 0
    while d % 2 == 0:
        d //= 2
        twos += 1
    while d % 5 == 0:
        d //= 5
        fives += 1
    if d != 1:
        return None
    from decimal import Decimal
    scale_exp = max(twos, fives)
    dec = (Decimal(rat.numerator) * (Decimal(10) ** scale_exp) / Decimal(rat.denominator)).scaleb(-scale_exp)
    norm = dec.normalize()
    if norm == norm.to_integral_value():
        norm = norm.quantize(Decimal(1))
    return format(norm, 'f')


def _peel_positive_scale(operand: Any, const_node: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Peel positive scalar/unit denominators or multipliers like `(x / qty(1, 'years')) op c` -> `x op qty(c, 'years')`."""
    cur_op = operand
    cur_const = dict(const_node)
    for _ in range(4):
        if not isinstance(cur_op, dict):
            break
        op = cur_op.get('op')
        args = cur_op.get('args') or []
        if op == 'div' and len(args) == 2 and _is_numeric_const_node(args[1]):
            denom = args[1]
            d_rat = rational(denom['const'])
            if d_rat <= 0:
                break
            c_unit = cur_const.get('unit')
            d_unit = denom.get('unit')
            if c_unit is None and d_unit is not None:
                target_unit = d_unit
            elif d_unit is None:
                target_unit = c_unit
            else:
                break
            scaled = rational(rational(cur_const['const']) * d_rat)
            encoded = _rational_to_exact_const(scaled)
            if encoded is None:
                break
            cur_op = args[0]
            cur_const = {'const': encoded, 'unit': target_unit}
            continue
        if op == 'mul' and len(args) == 2:
            left_c = _is_numeric_const_node(args[0]) and args[0].get('unit') is None
            right_c = _is_numeric_const_node(args[1]) and args[1].get('unit') is None
            if left_c == right_c:
                break
            scale_node, sub = (args[0], args[1]) if left_c else (args[1], args[0])
            k_rat = rational(scale_node['const'])
            if k_rat <= 0:
                break
            scaled = rational(rational(cur_const['const']) / k_rat)
            encoded = _rational_to_exact_const(scaled)
            if encoded is None:
                break
            cur_op = sub
            cur_const = {'const': encoded, 'unit': cur_const.get('unit')}
            continue
        break
    return cur_op, cur_const


def _pure_extremum_guard(node, truth, bound_fn, registry, *, bindings=None, var_dims=None):
    """Normalize 2-branch conditional min/max idioms onto the same guard as min/max."""
    args = node.get('args') or []
    if len(args) != 3:
        return None, None
    test, yes_branch, no_branch = args
    op = test.get('op')
    cmp_args = test.get('args') or []
    if op not in NEGATED or len(cmp_args) != 2:
        return None, None
    left, right = cmp_args
    if any(_has_branch_node(x) for x in (left, right, yes_branch, no_branch)):
        return None, None
    l_dim, l_known = _expr_dimension(left, bindings, registry)
    r_dim, r_known = _expr_dimension(right, bindings, registry)
    if l_known and r_known and l_dim != r_dim:
        return None, None
    b_left = _convert_bound_to_base(bound_fn(left), registry)
    b_right = _convert_bound_to_base(bound_fn(right), registry)
    b_yes = _convert_bound_to_base(bound_fn(yes_branch), registry)
    b_no = _convert_bound_to_base(bound_fn(no_branch), registry)
    c_left, c_right, c_yes, c_no = canonical(b_left), canonical(b_right), canonical(b_yes), canonical(b_no)
    same_order = c_yes == c_left and c_no == c_right
    swapped_order = c_yes == c_right and c_no == c_left
    if not (same_order or swapped_order):
        return None, None
    is_min = (op in ('lt', 'le') and same_order) or (op in ('gt', 'ge') and swapped_order)
    is_max = (op in ('gt', 'ge') and same_order) or (op in ('lt', 'le') and swapped_order)
    if not (is_min or is_max):
        return None, None
    win_node = yes_branch if truth else no_branch
    lose_node = no_branch if truth else yes_branch
    return normalize_guard_condition(
        {'op': 'le' if is_min else 'ge', 'args': [win_node, lose_node]},
        True,
        bound_fn,
        registry,
        bindings=bindings,
        var_dims=var_dims,
    )


def _unit_scale_factor(unit_name, registry):
    if not unit_name or registry is None:
        return rational(1)
    u_obj = registry.lookup(unit_name)
    if u_obj.dimension == 'ratio':
        return rational(u_obj.factor) / rational(100)
    return rational(u_obj.factor)


def normalize_guard_condition(test, truth, bound_fn, registry, *, bindings=None, var_dims=None):
    """Canonicalize inequality/equality branch guards onto exact base-unit normal forms."""
    op_raw = test.get('op')
    args = test.get('args') or []
    if op_raw in NEGATED and len(args) == 2:
        eff_op = op_raw if truth else NEGATED[op_raw]
        left, right = args
        left_is_c = _is_numeric_const_node(left)
        right_is_c = _is_numeric_const_node(right)
        if left_is_c != right_is_c:
            if left_is_c:
                eff_op = FLIP[eff_op]
                operand, const_node = right, left
            else:
                operand, const_node = left, right
            operand, const_node = _peel_positive_scale(operand, const_node)
            dim, base_val = quantity_key(
                dict(value=const_node['const'], unit=const_node.get('unit')),
                registry,
            )
            op_dim, dim_known = _expr_dimension(operand, bindings, registry)
            if op_dim == 'acidity_ph' and const_node.get('unit') is None:
                dim = 'acidity_ph'
            if not dim_known or op_dim == dim:
                bound_op = _convert_bound_to_base(bound_fn(operand), registry)
                var_key = (
                    _single_fact_var_from_terms(bound_op['base_argument'])
                    if isinstance(bound_op, dict) and 'base_argument' in bound_op
                    else None
                )
                c_factor = _unit_scale_factor(const_node.get('unit'), registry)
                raw_thresh_str = str(const_node['const'])
                if (
                    var_key is None
                    and var_dims is not None
                    and isinstance(bound_op, dict)
                    and 'base_argument' in bound_op
                ):
                    affine = _univariate_affine_from_terms(bound_op['base_argument'])
                    if affine is not None:
                        x_var, a_rat, b_rat = affine
                        if x_var in var_dims:
                            x_dim = var_dims[x_var]
                            same_or_temp = (
                                x_dim == dim
                                or (dim in _TEMPERATURE_DIMENSIONS and x_dim in _TEMPERATURE_DIMENSIONS)
                            )
                            if same_or_temp:
                                inv_thresh = rational((base_val - b_rat) / a_rat)
                                if a_rat < 0:
                                    eff_op = FLIP[eff_op]
                                var_key = x_var
                                base_val = inv_thresh
                                raw_thresh_str = str(inv_thresh)
                                c_factor = (
                                    rational(1)
                                    if (dim in _TEMPERATURE_DIMENSIONS and x_dim in _TEMPERATURE_DIMENSIONS)
                                    else rational(c_factor / abs(a_rat))
                                )
                                dim = x_dim
                operand_key = var_key if var_key is not None else digest(['base_expr', bound_op])
                gkey = digest(['bound_condition', operand_key, eff_op, str(base_val), dim])
                return gkey, {
                    'operand_key': operand_key,
                    'operator': eff_op,
                    'threshold': str(base_val),
                    'raw_threshold': raw_thresh_str,
                    'unit_factor': str(c_factor),
                    'dimension': dim,
                    'guard_key': gkey,
                }
        elif not left_is_c and not right_is_c:
            l_dim, l_known = _expr_dimension(left, bindings, registry)
            r_dim, r_known = _expr_dimension(right, bindings, registry)
            if not (l_known and r_known) or l_dim == r_dim:
                b_left = _convert_bound_to_base(bound_fn(left), registry)
                b_right = _convert_bound_to_base(bound_fn(right), registry)
                return _canonical_pair_guard(b_left, eff_op, b_right), None
    elif op_raw in EQ_NEGATED and len(args) == 2:
        eff_op = op_raw if truth else EQ_NEGATED[op_raw]
        left, right = args
        left_is_c = isinstance(left, dict) and 'const' in left and not (set(left) - {'const', 'unit'})
        right_is_c = isinstance(right, dict) and 'const' in right and not (set(right) - {'const', 'unit'})
        if left_is_c != right_is_c:
            operand, const_node = (right, left) if left_is_c else (left, right)
            const_val = const_node['const']
            const_unit = const_node.get('unit')
            bound_op = _convert_bound_to_base(bound_fn(operand), registry)
            var_key = (
                _single_fact_var_from_terms(bound_op['base_argument'])
                if isinstance(bound_op, dict) and 'base_argument' in bound_op
                else None
            )
            if var_key is not None:
                dim_ok = True
                if type(const_val) in (int, float):
                    op_dim, dim_known = _expr_dimension(operand, bindings, registry)
                    c_dim, _ = quantity_key(dict(value=const_val, unit=const_unit), registry)
                    dim_ok = (not dim_known) or (op_dim == c_dim)
                if dim_ok:
                    gkey = digest([var_key, guard_signature({'operator': eff_op, 'value': const_val, 'unit': const_unit}, registry)])
                    return gkey, {
                        'operand_key': var_key,
                        'operator': eff_op,
                        'value_key': digest(guard_signature({'operator': 'eq', 'value': const_val, 'unit': const_unit}, registry)),
                        'guard_key': gkey,
                    }
        bound_args = sorted([_convert_bound_to_base(bound_fn(a), registry) for a in args], key=canonical)
        return digest(['eq_condition', eff_op, bound_args]), None
    elif isinstance(test, dict) and set(test) == {'input'}:
        bound_op = _convert_bound_to_base(bound_fn(test), registry)
        var_key = (
            _single_fact_var_from_terms(bound_op['base_argument'])
            if isinstance(bound_op, dict) and 'base_argument' in bound_op
            else None
        )
        if var_key is not None:
            gkey = digest([var_key, guard_signature({'operator': 'eq', 'value': bool(truth), 'unit': None}, registry)])
            return gkey, {
                'operand_key': var_key,
                'operator': 'eq',
                'value_key': digest(guard_signature({'operator': 'eq', 'value': bool(truth), 'unit': None}, registry)),
                'guard_key': gkey,
            }
    return digest(['condition', bound_fn(test), truth]), None


def decompose_guard_conditions(test, truth, bound_fn, registry, *, bindings=None, var_dims=None):
    """Flatten boolean conjunctions (true `and`, false `or` via De Morgan, and `not`) into atomic normalized guards."""
    op_raw = test.get('op') if isinstance(test, dict) else None
    args = (test.get('args') or []) if isinstance(test, dict) else []
    if op_raw == 'not' and len(args) == 1:
        return decompose_guard_conditions(args[0], not truth, bound_fn, registry, bindings=bindings, var_dims=var_dims)
    if (op_raw == 'and' and truth) or (op_raw == 'or' and not truth):
        if args:
            parts = []
            for sub in args:
                parts.extend(decompose_guard_conditions(sub, truth, bound_fn, registry, bindings=bindings, var_dims=var_dims))
            return parts
    return [normalize_guard_condition(test, truth, bound_fn, registry, bindings=bindings, var_dims=var_dims)]


def reduce_implied_guards(guards, bound_specs):
    """Deduplicate identical guards and drop bounds strictly entailed on the same scoped operand."""
    unique_keys = {key for _, key in guards}
    groups = {}
    eq_groups = {}
    for key in unique_keys:
        spec = bound_specs.get(key)
        if not spec:
            continue
        if spec.get('operator') in NEGATED and 'threshold' in spec:
            group_id = (spec['operand_key'], spec['dimension'], spec['operator'][0])
            groups.setdefault(group_id, []).append(spec)
        elif spec.get('operator') in ('eq', 'ne') and 'value_key' in spec:
            eq_groups.setdefault(spec['operand_key'], []).append(spec)
    redundant = set()
    for specs in groups.values():
        if len(specs) < 2:
            continue
        for weak in specs:
            w_thresh = rational(Fraction(weak['threshold']))
            for strong in specs:
                if strong['guard_key'] == weak['guard_key']:
                    continue
                s_thresh = rational(Fraction(strong['threshold']))
                if implies(strong['operator'], s_thresh, weak['operator'], w_thresh):
                    redundant.add(weak['guard_key'])
                    break
    for specs in eq_groups.values():
        eq_values = {s['value_key'] for s in specs if s['operator'] == 'eq'}
        if not eq_values:
            continue
        for spec in specs:
            if spec['operator'] == 'ne' and spec['value_key'] not in eq_values:
                redundant.add(spec['guard_key'])
    return sorted(unique_keys - redundant)


def specialize(expr, step, refs, bindings, producers, facts, registry, *, var_dims=None):
    """Walk only the path selected by the kernel. Keep other conditions opaque and scoped."""
    decisions = step['details'].get('decisions',[])
    recorded = {d['node']:d for d in decisions}
    used, checks = set(), []

    def bound(node):
        if 'input' in node:
            return dict(argument=bindings[node['input']])
        if 'const' in node:
            return node
        return dict(op=node['op'],args=[bound(a) for a in node['args']])

    def visit(node):
        op = node.get('op')
        if not op:
            return node
        if op not in ('if','min','max'):
            return dict(op=op,args=[visit(a) for a in node['args']])
        key = digest(node)
        choice = recorded[key]
        used.add(key)
        index = choice['selected']
        if choice['operation']!=op:
            raise ValueError('Inconsistent decision trace')
        evidence = dict(step_id=step['step_id'], **choice)
        if op=='if':
            if index != (1 if choice['truth'] else 2):
                raise ValueError('Inconsistent selected branch')
            test = node['args'][0]
            witness = corroboration(test,choice['truth'],refs,producers,facts,step['applicability'],registry)
            if witness:
                evidence['corroboration'] = witness
            else:
                ext_key, ext_bound = _pure_extremum_guard(
                    node, choice['truth'], bound, registry, bindings=bindings, var_dims=var_dims
                )
                if ext_key is not None:
                    evidence['guard_key'] = ext_key
                    if ext_bound is not None:
                        evidence['normalized_bound'] = ext_bound
                else:
                    parts = decompose_guard_conditions(
                        test, choice['truth'], bound, registry, bindings=bindings, var_dims=var_dims
                    )
                    if len(parts) == 1:
                        gkey, norm_bound = parts[0]
                        evidence['guard_key'] = gkey
                        if norm_bound is not None:
                            evidence['normalized_bound'] = norm_bound
                    else:
                        guard_keys = [k for k, _ in parts]
                        evidence['guard_keys'] = guard_keys
                        evidence['guard_key'] = digest(['conjunction', sorted(guard_keys)])
                        norm_bounds = {k: b for k, b in parts if b is not None}
                        if norm_bounds:
                            evidence['normalized_bounds'] = norm_bounds
            checks.append(evidence)
            return visit(node['args'][index])
        args = [visit(a) for a in node['args']]
        numbers = [rational(Fraction(x)) for x in choice['operands']]
        if len(numbers)!=len(args) or index!=numbers.index((min if op=='min' else max)(numbers)):
            raise ValueError('Inconsistent extremum trace')
        if len(args) == 2:
            gkey, norm_bound = normalize_guard_condition(
                {'op': 'le' if op == 'min' else 'ge', 'args': [args[index], args[1 - index]]},
                True,
                bound,
                registry,
                bindings=bindings,
                var_dims=var_dims,
            )
            evidence['guard_key'] = gkey
            if norm_bound is not None:
                evidence['normalized_bound'] = norm_bound
        else:
            evidence['guard_key'] = digest([op,[bound(a) for a in args],index])
        checks.append(evidence)
        return args[index]

    selected = visit(expr)
    if used!=set(recorded):
        raise ValueError('Unsupported decision inside a predicate')
    return selected,checks


def branch_dependencies(expr, step, refs, checks):
    """Return (executed_refs, domain_refs) following only taken if-branches."""
    recorded = {d['node']: d for d in step['details'].get('decisions', [])}
    corroborated = {c['node'] for c in checks if 'corroboration' in c}
    executed, domain = set(), set()

    def walk(node, *, in_domain):
        if not isinstance(node, dict):
            return
        if 'input' in node:
            pid = refs[node['input']]
            executed.add(pid)
            if in_domain:
                domain.add(pid)
            return
        op = node.get('op')
        if not op:
            return
        if op == 'if':
            key = digest(node)
            choice = recorded[key]
            walk(node['args'][0], in_domain=(in_domain and key not in corroborated))
            walk(node['args'][choice['selected']], in_domain=in_domain)
            return
        for arg in node.get('args', []):
            walk(arg, in_domain=in_domain)

    walk(expr, in_domain=True)
    return executed, domain
