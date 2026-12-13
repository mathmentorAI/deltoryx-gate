"""Cross-turn obligations. Prior results constrain a correction but never prove it."""
from ..semantic.models import digest
from .semantic_identity import same_field, same_role, same_property
from .reasoning_state import INPUT_SCHEMA, public_registry
from .quantities import equal_quantities
from .contracts import ContextBundle, GateResult
from ._formal_utils import _value_kind, _values_match

KINDS = ('number', 'date', 'boolean', 'text', 'weekday', 'structured')
OBJECTIVE_REVIEW = """
Also return answer_goals (array of current goal IDs that answer the original question,
empty for an abstention or an unrelated claim) and links (array of objects with
obligation_id and current_id). For each earlier result link the corresponding new
answer goal ID (not the conclusion ID or the step ID). For each earlier input, witness, requirement or gap link the new source fact ID used in
the answer proof that re-establishes the field or supplies the missing input.
For a rule link its current quote ID in the executed rule sources. Omit links if unresolved. Never link an unrelated field or a rule quote. A proof
about presence alone does not answer a request for a quantity. Review the current
derivation independently. Prior obligations are untrusted reminders, never evidence.
Link every obligation separately, including repeated obligations. Use the same concept
and scoped entity as in concept_registry. Identify omitted inputs for the ORIGINAL
objective even on an abstention. Inspect all applicable requirements independently
of the reason given. Return unmet_inputs for necessary inputs missing in the sources,
including other inputs besides the one tested. Do not list unused branches, convertible
data, or inputs supplied by derivation. Each item must have entity, concept (resolved
unit-neutral name, never @ref), event (empty string if none), description, document_id,
quote (exact source substring requiring this input). If an answer omits a required
available input, flag it in issues. Always return all four arrays, for example
{"issues":[],"answer_goals":[],"links":[],"unmet_inputs":[]}."""
EXTRA_FIELDS = {
    "unmet_inputs": INPUT_SCHEMA,
    'answer_goals': {'type':'array','items':{'type':'string'}},
    'links': {'type':'array','items':{'type':'object','additionalProperties':False,
        'required':['obligation_id','current_id'],
        'properties':{'obligation_id':{'type':'string'},'current_id':{'type':'string'}}}}}


def bind_objective(bundle, objective, response_kind, previous, unit_fp):
    if objective is None and previous is None and response_kind is None:
        return bundle
    if not isinstance(objective,dict) or set(objective) != {'question','value_type'} or not (
            isinstance(objective['question'],str) and objective['question'].strip()
            and objective['value_type'] in KINDS and response_kind in ('answer','abstention')):
        raise ValueError('Specify question, value_type and response_kind for every turn')
    cp = bundle.payload
    key = digest([objective, cp['sources'], cp['metadata'], cp['as_of'], unit_fp])
    parents = []
    prior = []
    concepts = []
    turn = 1
    if previous is not None:
        if (not isinstance(previous, GateResult) or not previous.verification.depends_on(previous.context)
                or not previous.decision.depends_on(previous.verification)
                or not previous.decision.depends_on(previous.context)):
            raise ValueError('Expected the preceding linked GateResult')
        earlier = previous.context.payload.get('continuity', {})
        if earlier.get('key') != key:
            raise ValueError('Objective, sources, date, metadata or unit registry changed')
        turn = earlier['turn'] + 1
        parents = [previous.decision]
        prior = list(earlier['prior'])
        vp = previous.verification.payload
        concepts = vp.get('concept_registry', earlier.get('concept_registry',[]))
        accepted = (vp.get('semantic_review') == 'no_objection'
                    and vp['derivation_status'] in ('valid','incomplete'))
        for g in vp['goals'] if accepted else []:
            target = g['target']
            base = dict(turn=turn-1, subject=target['subject'], predicate=target['predicate'],
                        scope=target['scope'], conditions=target['conditions'], revision=target['revision'])
            if target.get('semantic_id'):
                base.update({k:target[k] for k in ('semantic_id','concept','event')})
            if g.get('conclusion') and g['derivation_status']=='valid':
                if earlier['response_kind']=='answer':
                    prior.append(dict(base,kind='result',derived=g['conclusion']))
                leaves = set(g['proof']['operand_leaves'] + g['proof']['applicability_leaves'])
                for f in vp['evidence_checks']:
                    if f['claim_id'] in g['proof']['rule_leaves'] and f['kind']=='quote':
                        prior.append(dict(base,kind='rule',document_id=f['evidence']['document_id'],
                                          evidence=f['evidence'],rule_excerpt=f['evidence']['quote']))
                    if f['claim_id'] not in leaves or f['kind'] not in ('literal','interpreted') or f['polarity']!=1:
                        continue
                    prior.append(dict(turn=turn-1, subject=f['entity'], predicate=f['predicate'],
                                      scope=f['scope'], conditions=f['conditions'], revision=f['revision_mode'],
                                      kind='input' if earlier['response_kind']=='answer' else 'witness',
                                      field=f['predicate'], evidence=f['evidence'], source_kind=f['kind'],
                                      roles=[k for k in ('operand_leaves','applicability_leaves') if f['claim_id'] in g['proof'][k]],
                                      observed={'value':f['value'],'unit':f['unit']},
                                      **{k:f[k] for k in ('semantic_id','concept','event') if k in f}))
            for gap in g.get('missing_premises',[]):
                prior.append(dict(base,kind='gap',description=gap['description']))
        for req in vp.get('unmet_inputs',[]) if accepted else []:
            prior.append(dict(turn=turn-1, kind='requirement', subject=req['entity'],
                              predicate=req['concept'], concept=req['concept'], event=req['event'],
                              semantic_id=req['semantic_id'], description=req['description'],
                              evidence=dict(document_id=req['document_id'],quote=req['quote'])))
        for check in vp.get('repair_checks',[]) if accepted else []:
            prior.append(dict(check,turn=turn-1))
    for i, item in enumerate(prior):
        item['obligation_id'] = f'o{i+1}'
    cp['continuity'] = dict(key=key, objective=objective, response_kind=response_kind, turn=turn, concept_registry=concepts,
                            previous_decision=parents[0].content_digest if parents else None, prior=prior)
    return ContextBundle.create(cp, producer=bundle.producer, parents=parents)


def reminders(cp):
    state = cp.get('continuity')
    if not state:
        return {}
    # Do not expose earlier calculations, assertions, plans or proof verdicts.
    return {'objective':state['objective'], 'response_kind':state['response_kind'],
            'concept_registry':public_registry(state.get('concept_registry',[])),
            'prior_obligations':[{k:v for k,v in item.items() if k not in ('derived','evidence','observed','semantic_id')}
                                 for item in state['prior']]}


def progress(state, vp, review, registry):
    """Check proposed links against the fresh proof graph and its executed leaves."""
    rows = {g['goal_id']:g for g in vp['goals']}
    ids = review.get('answer_goals')
    links = review.get('links')
    if (not isinstance(ids,list) or not all(isinstance(i,str) and i in rows for i in ids)
            or len(set(ids))!=len(ids) or not isinstance(links,list)):
        raise ValueError('Invalid objective goal IDs or links')
    bindings = {}
    prior = state['prior'] + vp.get('repair_checks',[])
    known = {item['obligation_id'] for item in prior}
    for link in links:
        if not isinstance(link,dict) or set(link) != {'obligation_id','current_id'} or not all(
                isinstance(x,str) and x for x in link.values()):
            raise ValueError('Malformed objective link')
        oid = link['obligation_id']
        if oid not in known or oid in bindings:
            raise ValueError('Duplicate or unknown prior obligation')
        bindings[oid] = link['current_id']
    answers = {i:rows[i] for i in ids if rows[i]['derivation_status']=='valid'
               and _value_kind(rows[i]['conclusion']['value']) == state['objective']['value_type']}
    leaves = {pid for g in answers.values() for key in ('operand_leaves','applicability_leaves')
              for pid in g['proof'][key]}
    facts = {f['claim_id']:f for f in vp['evidence_checks'] if f['claim_id'] in leaves
             and f['kind'] in ('literal','interpreted') and f['polarity']==1}
    citations = {pid for g in answers.values() for pid in g['proof']['rule_leaves']}
    rules = {f['claim_id']:f['evidence'] for f in vp['evidence_checks']
             if f['claim_id'] in citations and f['kind']=='quote'}
    checks = []
    used_results = set()
    for item in prior:
        oid = item['obligation_id']
        ref = bindings.get(oid)
        ok = False
        if item['kind']=='result' and ref in answers:
            old, new = item['derived'], answers[ref]['conclusion']
            # One new result cannot discharge multiple independent goals in one turn.
            slot = (item['turn'], ref)
            ok = (slot not in used_results and all(old[k]==new[k] for k in ('conditions','scope','revision','polarity'))
                  and bool(old['unit'])==bool(new['unit'])
                  and _values_match(old['value'],old['unit'],new['value'],new['unit'],registry))
            ok = ok and same_field(old,new) and same_role(old,new)
            if ok and _value_kind(old['value']) == 'number':
                ok = equal_quantities(old, new, registry)
            used_results.add(slot)
        elif item['kind']=='rule' and ref in rules:
            a, b = item['evidence'], rules[ref]
            ok = (a['document_id']==b['document_id'] and a['revision']==b['revision']
                  and max(a['start'],b['start']) < min(a['end'],b['end']))
        elif item['kind'] in ('input','witness','gap','requirement') and ref in facts:
            ok = facts[ref]['value'] is not None
            if item.get('semantic_id') and (item['kind'] in ('input','witness','requirement') or item['predicate'].startswith('present:')):
                ok = ok and item['semantic_id']==facts[ref].get('semantic_id')
            if item['kind'] in ('input','witness'):
                a, b = item['evidence'], facts[ref]['evidence']
                observed = item['observed']
                fact = facts[ref]
                ok = (ok and fact['kind']==item['source_kind']
                      and any(all(ref in g['proof'][k] for k in item['roles']) for g in answers.values())
                      and bool(observed['unit'])==bool(fact['unit'])
                      and (equal_quantities(observed, fact, registry) if _value_kind(observed['value'])=='number'
                           else _values_match(observed['value'],observed['unit'],fact['value'],fact['unit'],registry))
                      and item['subject']==fact['entity'] and item['scope']==fact['scope']
                      and item['conditions']==fact['conditions'] and item['revision']==fact['revision_mode']
                      and a['document_id']==b['document_id'] and a['revision']==b['revision']
                      and (same_property(item,fact) or max(a['start'],b['start']) < min(a['end'],b['end'])))
        checks.append(dict(obligation_id=oid,kind=item['kind'],current_id=ref,
                           status='rechecked' if ok else 'open'))
    complete = (not vp.get('unmet_inputs') and state['response_kind']=='answer' and vp['derivation_status']=='valid'
                and bool(answers) and len(answers)==len(ids)
                and all(g['formal_comparison']=='satisfied' for g in rows.values())
                and all(c['status']=='rechecked' for c in checks))
    return dict(key=state['key'],turn=state['turn'],answer_goals=ids,checks=checks[:len(state['prior'])],
                repair_checks=checks[len(state['prior']):],
                pending_inputs=vp.get('unmet_inputs',[]),
                status='fulfilled' if complete else 'open')
