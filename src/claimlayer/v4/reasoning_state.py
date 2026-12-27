"""Objective-local concept handles and proof requirements. No answer cache."""
from copy import deepcopy

from .semantic_identity import property_identity, obligation_key

INPUT_KEYS = ('entity', 'concept', 'event', 'description', 'document_id', 'quote')
INPUT_SCHEMA = dict(type='array', items=dict(type='object', additionalProperties=False,
                    required=list(INPUT_KEYS), properties={k:dict(type='string') for k in INPUT_KEYS}))


def unmet_inputs(items, sources):
    """Check provenance of the requirement. Absence itself stays unproved."""
    docs = {s['document']['document_id']:s['document']['text'] for s in sources}
    if not isinstance(items, list) or len(items)>64:
        raise ValueError('Expected unmet_inputs list')
    result = []
    for row in items:
        if (not isinstance(row, dict) or set(row)!=set(INPUT_KEYS)
                or any(not isinstance(v,str) or (k!='event' and not v.strip()) for k,v in row.items())
                or row['quote'] not in docs.get(row['document_id'], '')):
            raise ValueError('Each requirement needs a cited source rule')
        identity = property_identity(row)
        if identity['concept'].startswith('@'):
            raise ValueError('Use the resolved concept in review')
        result.append(dict(row, **identity))
    return result


def extend_registry(before, items):
    """Handles are append-only and scoped to one objective, including its sources."""
    entries = deepcopy(before)
    known = {item['semantic_id']:item for item in entries}
    next_ref = max((int(row['ref'][2:]) for row in entries), default=0)+1
    for item in items:
        key = item.get('semantic_id')
        if not key:
            continue
        if key not in known:
            entry = dict(ref=f'@c{next_ref}', semantic_id=key, concept=item['concept'],
                         entity=item.get('entity') or item.get('subject'), event=item.get('event') or '',
                         scope=item.get('scope',{}), conditions=item.get('conditions',[]),
                         revision=item.get('revision_mode',item.get('revision','source')), labels=[])
            for field in ('direction','anchor_reference'):
                if item.get(field) is not None:
                    entry[field] = item[field]
            next_ref += 1
            entries.append(entry)
            known[key] = entry
        labels = known[key]['labels']
        label = item.get('predicate')
        if label and label not in labels:
            labels.append(label)
    return entries


def public_registry(entries):
    return [{k:v for k,v in item.items() if k!='semantic_id'} for item in entries]


def resolve_handles(proposal, entries):
    """Only explicit references may restore a concept. Never guess from a label."""
    result = deepcopy(proposal)
    index = {entry['ref']:entry for entry in entries}
    for kind in ('facts','goals'):
        for item in result.get(kind,[]):
            if not isinstance(item,dict):
                raise ValueError('Expected a named fact or goal')
            name = item.get('concept')
            if not isinstance(name,str) or not name.strip().startswith('@'):
                continue
            entry = index.get(name.strip())
            if not entry:
                raise ValueError('Unknown concept reference. Use the supplied registry or declare a new concept.')
            item['concept'] = entry['concept']
            key = entry.get('semantic_id') or property_identity(
                dict(entry,revision_mode=entry['revision']))['semantic_id']
            if property_identity(item,goal=kind=='goals')['semantic_id'] != key:
                raise ValueError('Concept reference changed entity, event, revision or scope')
    return result


def reviewed_registry(state, vp, attempts=()):
    entries = state.get('concept_registry',[])
    if vp.get('semantic_review')!='no_objection' or vp['derivation_status'] not in ('valid','incomplete'):
        return entries
    items = [*(g['target'] for g in vp['goals']), *vp['evidence_checks'], *vp.get('unmet_inputs',[])]
    # Reserve provisional handles so an earlier reference cannot change meaning.
    accepted = {item.get('semantic_id') for item in items}
    known = {row['semantic_id'] for row in entries}
    reserved = [dict(row,labels=[]) for row in attempts if row['semantic_id'] not in known]
    return [row for row in extend_registry(entries+reserved,items)
            if row['semantic_id'] in known or row['semantic_id'] in accepted]


def repair_requirements(history, snapshot):
    """Retain checked rule/guard constraints through intervening broken attempts."""
    merged = deepcopy(history)
    if snapshot is not None:
        for goal, links in snapshot.get('required',{}).items():
            curr = merged.setdefault(goal,[])
            for link in links:
                if not any(k==link[0] and obligation_key(k,v)==obligation_key(*link) for k,v in curr):
                    curr.append(deepcopy(link))
        snapshot['required'] = deepcopy(merged)
    return merged
