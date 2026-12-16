"""Bounded symbolic certificates for independently executed answer graphs.

Sparse Laurent polynomials use exact coefficients. Divisors must be nonzero
monomials. The domain survives cancellation. Opaque operations are compared
structurally and never simplified by sampling their observed outputs.
"""
from collections import Counter
from functools import reduce

from ..semantic.models import canonical, digest
from .precision import rational
from .branch_proof import NEGATED, branch_dependencies, reduce_implied_guards, specialize
from .proof_search import expression_dependencies
from .semantic_identity import guard_signature
from .quantities import scale, cited_ratio, cited_ratios, additive_scales, product_scale, quantity_key, is_dimensionless_unit


def constant(n):
    n = rational(n)
    return {(): n} if n else {}


def variable(key):
    return {((key,1),): rational(1)}


def combine(a,b,product=False):
    if len(a)*len(b)>4096:
        raise ValueError('Symbolic expansion limit')
    out = {} if product else dict(a)
    for x, u in (a.items() if product else [((),1)]):
        for y, v in b.items():
            powers = Counter(dict(x))
            powers.update(dict(y))
            key = tuple(sorted((k,n) for k,n in powers.items() if n))
            if len(key)>64 or any(abs(n)>128 for _,n in key):
                raise ValueError('Symbolic degree limit')
            value = rational(out.get(key,0) + u*v)
            if value:
                out[key] = value
            else:
                out.pop(key,None)
            if len(out)>128:
                raise ValueError('Symbolic term limit')
    return out


def times(a,b):
    return combine(a,b,True)


def inverse(poly, domain):
    if len(poly)!=1:
        raise ValueError('Expected a nonzero monomial')
    (key,n), = poly.items()
    domain.update(k for k,_ in key)
    return {tuple((k,-p) for k,p in key):rational(1)/n}


def terms(poly):
    return [[[list(pair) for pair in key],str(n)] for key,n in sorted(poly.items())]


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
        if len(set(units))!=1 or (op!='neg' and output_unit and output_unit!=units[0]):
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
        return variable(digest(['round_half_up',terms(polys[0]),units[0],places])),units[0]
    if op=='mul':
        typed = [u for u in units if u]
        return reduce(times,polys), ('__compound__' if len(typed)>1 else next(iter(typed),None))
    if op=='div':
        a,b = units
        value = times(polys[0],inverse(polys[1],domain))
        if not b:
            return value,a
        if not a or '__compound__' in units or registry.lookup(a).dimension!=registry.lookup(b).dimension:
            return value,'__compound__'
        return times(value,constant(scale(a,b,registry))),None
    raise ValueError('Non-polynomial primitive')


def _norm_unit(u, registry):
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
        dimension = None if dim in ('score_points', 'ratio') else dim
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
    symbols, pid_to_symbol = set(), {}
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
                factor = (
                    rational(u_obj.factor) / rational(100)
                    if u_obj.dimension == 'ratio'
                    else rational(u_obj.factor)
                )
            else:
                factor = 1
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
                    fact_dim = None if raw_dim in ('score_points', 'ratio') else raw_dim
                else:
                    fact_dim = None
                if fact_dim == dim:
                    gkey = digest(['bound_condition', fact_atom, guard['operator'], str(base_val), dim])
                    bound_specs[gkey] = {
                        'operand_key': fact_atom,
                        'operator': guard['operator'],
                        'threshold': str(base_val),
                        'dimension': dim,
                        'guard_key': gkey,
                    }
                    step_guards[cid].append((guard['fact_id'], gkey))
                    continue
            step_guards[cid].append((guard['fact_id'], guard_key(fact_atom, guard, registry)))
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
            selected, checks = specialize(expr,st,refs,bindings,producers,facts,registry)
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
            if inferred=='__compound__' and st['details'].get('product_factor'):
                bindings = {k:u for k,(_,u) in zip(spec['inputs'],args,strict=True)}
                factor = product_scale(expr,bindings,unit,registry)
                if str(factor)!=st['details']['product_factor']:
                    raise ValueError('Product scale mismatch')
                value, inferred = times(value,constant(factor)),unit
            if _norm_unit(inferred, registry) != _norm_unit(unit, registry):
                raise ValueError('Unresolved result dimension')
            steps.append(digest([route_expression(expr,dict(zip(spec['inputs'],sources))),unit]))
        elif op=='unit_conversion' and len(args)==1:
            value = times(args[0][0],constant(scale(args[0][1],unit,registry)))
            steps.append(digest([op,sources,args[0][1],unit]))
        else:
            # Congruence only, including date_offset and other non-arithmetic nodes.
            opaque = digest([op,st['operation_version'],raw.get('parameters'),raw.get('rule_id'),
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
        observed = rational(observations[key])
        if not observed:
            raise ValueError('Undefined selector')
        local_nonzero[key] = str(observed)
    form = dict(version='exact-expression-3', terms=terms(value), unit=_norm_unit(unit, registry),
                nonzero=sorted(domain), inputs=sorted(active_symbols),
                guards=reduce_implied_guards(active_guards,bound_specs),
                assumptions=sorted(map(canonical,active_assumptions)))
    return dict(form=form, fingerprint=digest(form), route=routes[goal['proof']['root']], registered_scales=active_fixed,
                decisions=active_branches, selector_nonzero=local_nonzero,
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
