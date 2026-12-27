"""Lossless normalization of the named planner wire format before compilation."""
from copy import deepcopy

from ..semantic.models import canonical, digest
from .intermediate import fail, formula_tree, index, sequence, symbol

VERSION = 'named-normalization-1'


def _alias(obj, old, key, path, changes):
    if old not in obj:
        return
    value = obj.pop(old)
    if value is not None:
        if obj.get(key) is not None and canonical(obj[key])!=canonical(value):
            fail(f'{path}: conflicting {key} and {old}. Supply one consistent value.')
        obj[key] = value
    changes.append(dict(path=path,action='field_alias',source=old,target=key))


def _records(items, path, changes):
    result = {}
    for i,item in enumerate(sequence(items)):
        if not isinstance(item,dict):
            fail(f'{path}[{i}]: expected a named object')
        name = symbol(item.get('name'))
        if name in result:
            if canonical(result[name])!=canonical(item):
                fail(f'{path}[{i}]: conflicting definitions of {name}')
            changes.append(dict(path=path,action='duplicate_declaration',name=name))
        else:
            result[name] = item
    return list(result.values())


def _goal(goal, path, changes):
    if not isinstance(goal,dict):
        fail(f'{path}: expected an objective')
    _alias(goal,'entity','subject',path,changes)
    pred = goal.get('predicate')
    if isinstance(pred,str) and pred.startswith('present:'):
        if goal.get('concept')==pred and pred[8:]:
            goal['concept']=pred[8:]
            changes.append(dict(path=path,action='separate_presence_operator'))
    elif (isinstance(pred,str) and isinstance(goal.get('unit'),str) and goal['unit']
          and goal.get('requested_unit')==goal['unit']):
        del goal['requested_unit']
        changes.append(dict(path=path,action='redundant_requested_unit'))
    for key in ('steps','missing'):
        if key in goal and goal[key] is None:
            del goal[key]
            changes.append(dict(path=path,action='null_optional_list',field=key))
    if isinstance(goal.get('missing'),str) and goal['missing'].strip():
        goal['missing']=[goal['missing']]
        changes.append(dict(path=path,action='singleton_list',field='missing'))
    if 'steps' not in goal:
        return
    steps = sequence(goal['steps'])
    for j,step in enumerate(steps):
        where = f'{path}.steps[{j}]'
        if not isinstance(step,dict):
            fail(f'{where}: expected a step object')
        for key in ('rule_sources','args'):
            if isinstance(step.get(key),str):
                step[key] = [symbol(step[key])]
                changes.append(dict(path=where,action='singleton_list',field=key))
        if step.get('operation')=='unit_conversion' and 'target_unit' in step:
            params = step.get('parameters')
            if params is None:
                params = step['parameters'] = {}
            target = step.pop('target_unit')
            if not isinstance(params,dict) or not isinstance(target,str) or not target.strip():
                fail(f'{where}: expected conversion target and parameter object')
            if params.get('target_unit',target)!=target or step.get('unit') not in (None,target):
                fail(f'{where}: conflicting conversion targets')
            params['target_unit'] = target
            changes.append(dict(path=where,action='conversion_parameter'))
        if step.get('formula') and step.get('args'):
            args = [symbol(x) for x in sequence(step['args'])]
            _, inferred = formula_tree(step['formula'],allow_quantity=True)
            # Formula syntax binds each symbol. Catalog arguments stay positional.
            if args!=inferred and set(args)==set(inferred):
                step['args']=inferred
                changes.append(dict(path=where,action='formula_input_order'))
        for key in ('args','applicability','assumptions','rule_sources'):
            if key in step and step[key] is None:
                del step[key]
                changes.append(dict(path=where,action='null_optional_list',field=key))
    goal['steps'] = _records(steps,path+'.steps',changes)


def _envelope(raw, base, changes):
    """Distinguish a self-contained submission from explicit validated reuse."""
    if 'patch' in raw and type(raw['patch']) is not bool:
        fail('patch must be a Boolean')
    marked = raw.get('patch') is True
    requested = raw.pop('reuse_facts',[])
    if requested is None:
        requested = []
        changes.append(dict(path='reuse_facts',action='null_optional_list'))
    names = [symbol(name) for name in sequence(requested)]
    if not names:
        if marked:
            if 'facts' not in raw or not raw.get('goals'):
                fail('An empty reuse list requires full facts and goals')
            del raw['patch']
            changes.append(dict(path='patch',action='full_submission'))
        return
    if not marked:
        fail('Nonempty reuse_facts requires patch=true')
    if base is None:
        fail('Reuse unavailable. Send complete facts and goals without a patch.')
    available = index(base['facts'])
    supplied = index(raw.get('facts',[]))
    unique = list(dict.fromkeys(names))
    if len(unique)!=len(names):
        changes.append(dict(path='reuse_facts',action='duplicate_reference'))
    kept_reuse = []
    for name in unique:
        if name not in available:
            if name in supplied:
                changes.append(dict(path='reuse_facts',action='dropped_unknown_supplied',name=name))
                continue
            fail(f'Unknown validated fact {name}. Supply it in facts and remove it from reuse_facts.')
        if name in supplied:
            if canonical(supplied[name])!=canonical(available[name]):
                fail(f'Conflicting reuse of {name}. Remove it from reuse_facts and submit the correction with its source.')
            del supplied[name]
            changes.append(dict(path='facts',action='identical_reuse',name=name))
        kept_reuse.append(name)
    if kept_reuse:
        raw.update(reuse_facts=kept_reuse,facts=list(supplied.values()))
    else:
        raw.pop('patch', None)
        raw['facts'] = list(supplied.values())
        changes.append(dict(path='patch',action='full_submission'))


def _explicit_references(goals):
    # Never choose a label by similarity, unit, value or order.
    names = set()
    for goal in goals:
        for key in ('witness','direct','conversion_rule'):
            if goal.get(key):
                names.add(symbol(goal[key]))
        steps = goal.get('steps',[])
        local = {s['name'] for s in steps}
        for step in steps:
            args = formula_tree(step['formula'],allow_quantity=True)[1] if step.get('formula') else step.get('args',[])
            names.update(symbol(x) for x in args if x not in local)
            names.update(symbol(x) for x in step.get('rule_sources',[]))
            for guard in step.get('applicability',[]):
                if isinstance(guard,dict) and guard.get('fact'):
                    names.add(symbol(guard['fact']))
    return names


def normalize_named(proposal, *, base=None, audit):
    """No inference of values, references, missing inputs or operation semantics."""
    if not isinstance(proposal,dict):
        fail('Expected a named proposal object')
    raw = deepcopy(proposal)
    changes = []
    audit.update(version=VERSION,before=digest(proposal),changes=changes)
    goals = sequence(raw.get('goals',[]),64)
    for i,goal in enumerate(goals):
        _goal(goal,f'goals[{i}]',changes)
    if 'facts' in raw:
        refs = None
        for i,fact in enumerate(sequence(raw['facts'])):
            path = f'facts[{i}]'
            if not isinstance(fact,dict):
                fail(f'{path}: expected a fact object')
            _alias(fact,'verbatim_quote','quote',path,changes)
            if fact.get('name') is None and fact.get('predicate'):
                fact['name']=symbol(fact['predicate'])
                changes.append(dict(path=path,action='predicate_as_name'))
            if fact.get('name') is None and isinstance(fact.get('concept'),str):
                if refs is None:
                    refs = _explicit_references(goals)
                key = fact['concept']
                if key in refs and sum(isinstance(f,dict) and (f.get('concept')==key or
                        f.get('name')==key or f.get('predicate')==key) for f in raw['facts'])==1:
                    fact['name']=symbol(key)
                    changes.append(dict(path=path,action='explicit_concept_reference'))
        raw['facts'] = _records(raw['facts'],'facts',changes)
    if 'patch' in raw or 'reuse_facts' in raw:
        if 'reuse_facts' in raw and raw['reuse_facts']==[] and not raw.get('patch'):
            changes.append(dict(path='reuse_facts',action='empty_optional_list'))
        _envelope(raw,base,changes)
    audit.update(after=digest(raw),mode='patch' if raw.get('patch') else 'full')
    return raw
