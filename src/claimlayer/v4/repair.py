"""Preserve named proof obligations within one verify_claim invocation."""
from copy import deepcopy

from ..semantic.models import canonical, digest
from .contracts import ContractError
from .semantic_identity import property_identity, same_property, same_role, obligation_key, same_value
from .intermediate import index, sequence

ANCHOR = ('quote', 'line_start', 'line_end')
SIGNATURE = ('subject', 'predicate', 'value', 'unit', 'original_quote', 'scope',
             'conditions', 'polarity', 'revision', 'kind', 'requested_unit', 'concept', 'event',
             'scale_factor', 'scale_quote')


def reject(message):
    raise ContractError('REPAIR_OBLIGATION_CHANGED', message, 'planning')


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
        inherit(old, new, ('shared_unit_span', 'unit_quote', 'scale_factor', 'scale_quote'), name, restored)


def obligations(goal):
    result = set()
    for step in goal.get('steps', []):
        for key in ('rule_sources', 'applicability', 'assumptions'):
            for item in sequence(step.get(key, [])):
                result.add((key, obligation_key(key,item)))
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
            if not (audit.get('allow_quote_extension') and not explicit
                    and isinstance(new.get('original_quote'),str) and old['original_quote'] in new['original_quote']):
                reject(f'{path}: preserve original_quote')
            audit.setdefault('extended_quotes',[]).append(path)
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


def validation_state(event):
    """Promote only actual contract outputs, never a provider's validation labels.

    Goal validation here means signature capture, not truth. Source validation
    covers explicit literal bindings. Computations must be submitted anew.
    """
    artifacts = event.get('artifacts', {})
    verification = event.get('verification', {}).get('payload', {})
    proposal = event.get('effective_proposal', event.get('merged_proposal', event.get('normalized_proposal',event['raw_proposal'])))
    issues = event.get('issues', [])
    state = dict(proposed=digest(proposal), validated=None,
                 rejected=[i['code'] for i in issues if i.get('code') != 'UNCOVERED_CLAIM_SPANS'])
    if not artifacts or verification.get('semantic_review') in ('failed', 'flagged'):
        return state
    if any(code in state['rejected'] for code in (
            'STALE_ARTIFACT_DEPENDENCY', 'PREMISE_ARTIFACT_MISMATCH', 'MEASUREMENT_GROUP_CONFLICT')):
        return state

    captured = artifacts['task']['payload']['goals']
    rows = {r['goal_id']: r for r in verification['goals']}
    goals = []
    for goal in captured:
        row = rows.get(goal['goal_id'], {})
        signature = {k:deepcopy(goal[k]) for k in SIGNATURE if k in goal}
        if (goal.get('scale') or {}).get('factor'):
            # The model declares the number as written. Show it the goal in that form.
            signature.update(value=goal['scale']['written'], scale_factor=goal['scale']['factor'],
                             scale_quote=goal['scale']['quote'])
        # A registered unit alone does not establish that the claim uses it.
        if signature.get('unit') and not goal.get('unit_supposed') and (
                any('goal_unit' in i for i in row.get('issues', []))
                or not fills_units([{**signature, 'unit':None}], [signature])):
            signature.pop('unit')
        goals.append(signature)
    bindings = {r['claim_id']: r for r in verification['evidence_checks']}
    mapping = event['compilation']['facts']
    admitted = {r['claim_id']:r for r in artifacts['premises']['payload']['admitted']}
    facts = []
    for item in proposal['facts']:
        pid = mapping[item['name']]
        rec = bindings.get(pid)
        if not rec or rec != admitted.get(pid) or not rec.get('value_fixed_by_source'):
            continue
        if rec['kind'] not in ('literal', 'quote') or rec['unit_provenance'] not in ('none', 'explicit'):
            continue
        if item.get('measurement_group') or item.get('shared_unit_span') or item.get('unit_quote') or item.get('scale_factor'):
            continue
        if rec['kind']=='quote' and (item.get('unit') or item.get('value') not in (None, rec['value'])):
            continue
        # The model must restate semantic labels. Keep them only as identity
        # constraints for a source anchor. Never carry unknown model fields.
        fields = ('name','kind','entity','subject','concept','predicate','value','unit','document_id',
                  'revision','conditions','scope','event','direction','polarity',
                  'revision_mode','anchor_reference',*ANCHOR)
        facts.append({k:deepcopy(item[k]) for k in fields if k in item})
    # Enforce already checked rule links as constraints, never by copying steps.
    required = {}
    for pos, entry in enumerate(proposal['goals'], 1):
        gid = f'g{pos}'
        checked = {r['step_id'] for r in rows.get(gid, {}).get('verified_steps', [])}
        goal_comp = event['compilation']['goals'][gid]
        step_ids = goal_comp['steps']
        bound = goal_comp.get('bound_quantities', {})
        for step in entry.get('steps', []):
            sid = step_ids.get(step['name'])
            is_checked = (sid in checked) if sid is not None else any(
                step_ids.get(consumer) in checked for consumer in bound.get(step['name'], ())
            )
            if is_checked:
                for key in ('rule_sources', 'applicability'):
                    for value in step.get(key, []):
                        item = [key, deepcopy(value)]
                        if item not in required.get(gid, []):
                            required.setdefault(gid, []).append(item)
    state['validated'] = dict(goals=goals, facts=facts, required=required)
    return state


def restore_validated(base, proposal, audit):
    """Only restore anchors for an unchanged observation and captured goal fields."""
    clean = deepcopy(base)
    current = index(proposal.get('facts'))
    def identity(fact):
        return canonical({k:v for k,v in fact.items() if k not in (*ANCHOR, 'unit')})
    clean['facts'] = [f for f in clean['facts'] if f['name'] in current
                      and identity(f) == identity(current[f['name']])
                      and current[f['name']].get('unit') in (None, f.get('unit'))
                      and all(current[f['name']].get(k) in (None, f.get(k)) for k in ANCHOR)]
    # A renamed mention can recover only a unique checked source anchor.
    # Require the same document, exact reading, unit and qualifiers. Never
    # transfer a value, a semantic label or a quote across representations.
    for name, fact in current.items():
        if not fact.get('concept') or fact.get('kind')!='literal' or any(fact.get(k) is not None for k in ANCHOR):
            continue
        key = property_identity(fact)
        matches = [f for f in base['facts'] if f.get('kind')=='literal' and f.get('concept')
                   and same_property(property_identity(f), key)
                   and all(canonical(f.get(k))==canonical(fact.get(k))
                           for k in ('document_id','value','unit','polarity','revision'))]
        if len(matches)==1 and not any(f['name']==name for f in clean['facts']):
            previous = matches[0]
            clean['facts'].append({**fact, **{k:previous[k] for k in ANCHOR if k in previous}})
            audit.setdefault('source_aliases', {})[name]=previous['name']
    if proposal.get('reinterpretation') is True:
        # Never populate a new interpretation from old signature defaults.
        for goal in clean['goals']:
            for key in ('subject','predicate','value','unit','kind','requested_unit','concept','event'):
                goal.pop(key, None)
    result = preserve(clean, proposal, audit)
    for pos, goal in enumerate(result['goals'], 1):
        required = base.get('required', {}).get(f'g{pos}', [])
        current_links = obligations(goal)
        for key, value in required:
            if (key, obligation_key(key,value)) not in current_links:
                if not audit['reinterpretation']:
                    reject('Resubmit checked rule links or explicitly reinterpret the goal')
                audit.setdefault('reconsidered', []).append([f'goal[{pos}]', key, value])
    return result


def same_frozen_goals(before, after, registry, *, allow_extension=False):
    """Allow label aliases without changing a frozen value, scale or signature."""
    if len(before) != len(after):
        return False
    for old, new in zip(before, after):
        if canonical(old) == canonical(new):
            continue
        if (allow_extension and old.get('original_quote')
                and old['original_quote'] in new.get('original_quote','')):
            new = {**new,'original_quote':old['original_quote']}
        if same_property(old,new) and same_role(old,new):
            new = {**new,'predicate':old['predicate']}
            if old.get('unit') == new.get('unit') and same_value(old,new,registry):
                new['value'] = old['value']
            if canonical(old)==canonical(new):
                continue
        if canonical({**new, 'unit':old.get('unit')}) != canonical(old):
            return False
        try:
            if registry.lookup(old.get('unit')).name != registry.lookup(new.get('unit')).name:
                return False
        except ValueError:
            return False
    return True
