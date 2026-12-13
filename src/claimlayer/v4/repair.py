"""Preserve named proof obligations within one verify_claim invocation."""
from copy import deepcopy

from ..semantic.models import canonical
from .contracts import ContractError
from .intermediate import index, sequence

ANCHOR = ('quote', 'line_start', 'line_end')
SIGNATURE = ('subject', 'predicate', 'value', 'unit', 'original_quote', 'scope',
             'conditions', 'polarity', 'revision', 'kind')


def reject(message):
    raise ContractError('REPAIR_OBLIGATION_CHANGED', message, 'planning')


def addressable(raw, claim):
    """Even a graph that failed compilation may have unambiguous node names."""
    try:
        index(raw.get('facts'))
        goals = sequence(raw.get('goals'), 64)
        for goal in goals:
            if goal.get('original_quote') and goal['original_quote'] not in claim:
                return False
            index(goal.get('steps', []))
        return bool(goals)
    except (ContractError, AttributeError, TypeError):
        return False


def inherit(old, new, fields, path, restored):
    for key in fields:
        if old.get(key) is not None and new.get(key) is None:
            new[key] = deepcopy(old[key])
            restored.append(f'{path}.{key}')


def retain_fact(old, new, restored):
    name = old['name']
    inherit(old, new, ('document_id', 'predicate', 'entity', 'kind', 'revision', 'scope', 'event', 'conditions', 'polarity', 'revision_mode', 'direction', 'anchor_reference'), name, restored)
    identity = ('document_id', 'entity', 'predicate', 'revision', 'kind', 'value', 'event', 'scope', 'conditions', 'polarity', 'revision_mode', 'direction', 'anchor_reference')
    defaults = dict(predicate=name, scope={}, conditions=[], event='', polarity=1, revision_mode='source')
    if any(canonical(old.get(k, defaults.get(k))) != canonical(new.get(k, defaults.get(k)))
           for k in identity):
        # A new observation must supply its own provenance.
        if old.get('unit') and not new.get('unit'):
            reject(f'{name}: changed observation requires an explicit unit and source')
        return
    inherit(old, new, ('unit', 'measurement_group'), name, restored)
    if not any(new.get(k) is not None for k in ANCHOR):
        inherit(old, new, ANCHOR, name, restored)
    elif new.get('quote') is None and old.get('quote') is None:
        if all(new.get(k) in (None, old.get(k)) for k in ANCHOR):
            inherit(old, new, ANCHOR, name, restored)
    if old.get('unit') == new.get('unit') and all(old.get(k)==new.get(k) for k in ANCHOR):
        inherit(old, new, ('shared_unit_span',), name, restored)


def obligations(goal):
    result = set()
    for step in goal.get('steps', []):
        for key in ('rule_sources', 'applicability', 'assumptions'):
            for item in sequence(step.get(key, [])):
                result.add((key, canonical(item)))
    return result


def preserve(base, proposal, audit):
    """Return a fresh candidate. Nothing inherited counts as verified evidence."""
    result = deepcopy(proposal)
    restored = audit['restored'] = []
    explicit = result.get('reinterpretation') is True
    audit['reinterpretation'] = explicit
    before, after = index(base['facts']), index(result.get('facts'))
    for name in sorted(before.keys() & after.keys()):
        retain_fact(before[name], after[name], restored)
    goals = sequence(result.get('goals'), 64)
    if len(goals) != len(base['goals']):
        reject('Preserve the number and order of original assertions')
    if not explicit:
        inherit(base, result, ('assumptions', 'ambiguities'), 'proof', restored)
        for key in ('assumptions', 'ambiguities'):
            if any(x not in sequence(result.get(key, [])) for x in sequence(base.get(key, []))):
                reject(f'Changing {key} requires explicit reinterpretation')
    for pos, (old, new) in enumerate(zip(base['goals'], goals), 1):
        path = f'goal[{pos}]'
        if not isinstance(new, dict):
            reject(f'{path}: expected an object')
        inherit(old, new, SIGNATURE, path, restored)
        if isinstance(old.get('original_quote'), str) and old['original_quote'] and old['original_quote'] != new.get('original_quote'):
            reject(f'{path}: preserve original_quote')
        if old.get('original_quote') and any(canonical(old[k]) != canonical(new.get(k))
                                             for k in ('scope', 'conditions', 'polarity', 'revision')
                                             if k in old and old[k] is not None):
            reject(f'{path}: preserve scope, conditions, polarity and revision')
        if old.get('unit') and not new.get('unit'):
            reject(f'{path}: cannot erase the asserted unit')
        if not new.get('steps') and not new.get('direct') and not explicit:
            inherit(old, new, ('missing',), path, restored)
            if any(x not in sequence(new.get('missing', [])) for x in sequence(old.get('missing', []))):
                reject(f'{path}: supply a derivation or retain missing evidence')
        previous = index(old.get('steps', []))
        current = index(new.get('steps', []))
        for name in sorted(previous.keys() & current.keys()):
            left, right = previous[name], current[name]
            same = left.get('operation') == right.get('operation')
            if same:
                inherit(left, right, ('unit', 'output'), f'{path}.{name}', restored)
            if not explicit:
                inherit(left, right, ('rule_sources', 'applicability', 'assumptions'),
                        f'{path}.{name}', restored)
        if explicit:
            audit.setdefault('reconsidered', []).extend(
                [path, key, value] for key, value in sorted(obligations(old) - obligations(new)))
        elif obligations(old) - obligations(new):
            reject(f'{path}: retain citations, selectors and assumptions or explicitly reinterpret')
    return result


def fills_units(old_goals, new_goals):
    """Allow only additions grounded directly beside the same decimal token."""
    from .precision import TOKEN, resolution
    if len(old_goals) != len(new_goals):
        return False
    changed = False
    for old, new in zip(old_goals, new_goals):
        if canonical(old) == canonical(new):
            continue
        unit = new.get('unit')
        if not unit or old.get('unit') is not None or canonical({**new, 'unit': None}) != canonical(old):
            return False
        quote = old['original_quote']
        if not resolution(quote, old['value']):
            return False
        def matches(token):
            suffix = quote[token.end():].lstrip()
            return (resolution(token.group(), old['value']) is not None
                    and suffix.startswith(unit) and suffix[len(unit):].strip() in ('', '.', ',', ';'))
        if not any(matches(token) for token in TOKEN.finditer(quote)):
            return False
        changed = True
    return changed
