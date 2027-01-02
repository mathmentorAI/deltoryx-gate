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


# What the other passage gives for the datum. A review that leaves them out gives Gate nothing to calculate with, so Gate asks.
OTHER = ('value', 'unit')


def challenged_items(items, ids, sources):
    """Check that every item was challenged once and that the passages against it are real.

    Whether another passage or a known rule changes an item stays the model's claim.
    """
    docs = {s['document']['document_id']:s['document']['text'] for s in sources}
    if not isinstance(items, list) or any(not isinstance(row, dict) or set(row)-set(OTHER)!={
            'id','status','document_id','quote','reason'} or any(not isinstance(v, str) for k,v in row.items() if k not in OTHER)
            for row in items):
        raise ValueError('account needs entries with id, status, value, unit, document_id, quote and reason')
    if sorted(row['id'] for row in items) != sorted(ids):
        raise ValueError(f'account needs exactly one entry for each of: {", ".join(sorted(ids))}')
    open_items = [row for row in items if row['status'] != 'settled']
    for row in open_items:
        if (row['status'] not in ('other_value','unsettled','rule_missing','incomplete') or not row['reason'].strip()
                or not row['quote'].strip() or row['quote'] not in docs.get(row['document_id'], '')):
            raise ValueError(f'{row["id"]}: a challenged item needs an exact quote and a reason')
    return [dict(row) for row in open_items]


def unused_evidence(items, ids, sources):
    """Check that the account exists, that every quote is real and that every link points to an item of this review.

    Whether a passage matters stays the model's claim. That it gives another value is a separate statement.
    """
    docs = {s['document']['document_id']:s['document']['text'] for s in sources}
    if not isinstance(items, list) or len(items)>64:
        raise ValueError('Expected unused list')
    for row in items:
        if (not isinstance(row, dict) or set(row)-set(OTHER)!={'document_id','quote','other_value_of','status','reason'}
                or any(not isinstance(v,str) or (k!='other_value_of' and not v.strip()) for k,v in row.items() if k not in OTHER)
                or row['status'] not in ('no_effect','rule_missing')
                or row['quote'] not in docs.get(row['document_id'], '')):
            raise ValueError('Each unused passage needs an exact quote, a status and a reason')
        if row['other_value_of'] and row['other_value_of'] not in ids:
            raise ValueError(f'other_value_of must be empty or one of: {", ".join(sorted(ids))}')
    return [dict(row) for row in items]


def partition_assumed_inputs(items, verification):
    """Separate unmet_inputs whose exact semantic_id matches a used yes/no premise that no source states.

    The derivation has a value for them, and the reader is asked about it."""
    used_leaves = set()
    for goal in verification.get('goals') or ():
        if not isinstance(goal, dict):
            continue
        proof = goal.get('proof') if isinstance(goal.get('proof'), dict) else {}
        for key in ('operand_leaves', 'applicability_leaves'):
            for pid in proof.get(key) or ():
                used_leaves.add(str(pid))
        if not proof.get('operand_leaves') and not proof.get('applicability_leaves'):
            for step in goal.get('verified_steps') or ():
                if isinstance(step, dict):
                    for pid in step.get('premises') or ():
                        used_leaves.add(str(pid))

    assumed_by_sem = {}
    for rec in verification.get('evidence_checks') or ():
        if not isinstance(rec, dict):
            continue
        pid = str(rec.get('claim_id') or '')
        sem_id = rec.get('semantic_id')
        if pid in used_leaves and rec.get('boolean_basis') in ('not_mentioned','not_examined','inferred') and isinstance(sem_id, str) and sem_id:
            assumed_by_sem[sem_id] = pid

    remaining = []
    assumed = []
    for item in items:
        sem_id = item.get('semantic_id') if isinstance(item, dict) else None
        if isinstance(sem_id, str) and sem_id in assumed_by_sem:
            assumed.append(dict(item, claim_id=assumed_by_sem[sem_id]))
        else:
            remaining.append(item)
    return remaining, assumed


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
