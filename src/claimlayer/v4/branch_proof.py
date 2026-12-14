"""Path certificates for the closed expression interpreter. No model-supplied verdicts."""
from fractions import Fraction

from ..semantic.models import digest
from .precision import interval, rational, resolution
from .quantities import quantity_key
from .semantic_identity import guard_signature

NEGATED = {'lt':'ge','le':'gt','gt':'le','ge':'lt'}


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
    factor = rational(registry.lookup(source['unit']).factor) if source['unit'] else 1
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


def specialize(expr, step, refs, bindings, producers, facts, registry):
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
                evidence['guard_key'] = digest(['condition',bound(test),choice['truth']])
            checks.append(evidence)
            return visit(node['args'][index])
        args = [visit(a) for a in node['args']]
        numbers = [rational(Fraction(x)) for x in choice['operands']]
        if len(numbers)!=len(args) or index!=numbers.index((min if op=='min' else max)(numbers)):
            raise ValueError('Inconsistent extremum trace')
        evidence['guard_key'] = digest([op,[bound(a) for a in args],index])
        checks.append(evidence)
        return args[index]

    selected = visit(expr)
    if used!=set(recorded):
        raise ValueError('Unsupported decision inside a predicate')
    return selected,checks
