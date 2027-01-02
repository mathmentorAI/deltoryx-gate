"""Cross-turn obligations. Prior results constrain a correction but never prove it."""
import re

from ..semantic.models import digest
from .semantic_identity import same_field, same_role, same_property, same_value
from .reasoning_state import INPUT_SCHEMA, public_registry
from .quantities import scale
from .equivalence import equivalent, lattice_equivalent
from .selector_alignment import literal_anchor, reviewed_pairs, translate, selector_link
from .contracts import ContextBundle, GateResult
from ._formal_utils import _value_kind

KINDS = ('number', 'date', 'boolean', 'text', 'weekday', 'structured')
OBJECTIVE_REVIEW = """
Also return answer_goals (array of current goal IDs that answer the original question,
empty for an abstention or an unrelated claim) and links (array of objects with
obligation_id and current_id). For each earlier result link the corresponding new
answer goal ID (not the conclusion ID or the step ID). For each earlier input, witness, requirement or gap link the new source fact ID used in
the answer proof that re-establishes the field or supplies the missing input.
For response_kind question include the derived goal ID in answer_goals. Check every preselected branch against explicit applicability selectors or a test within the formula. Flag an ungrounded selector as missing_selector. When response_kind is abstention, audit the asserted absence separately from whether the original objective is computable. A witness can refute that reason.
Leave answer_goals empty and report other unmet inputs. Do not demand a calculation or a new answer goal.
For a rule link its current quote ID in the executed rule sources. Semantic obligations preserve the requested result. Evidence obligations require fresh citations in the relevant answer proof. Gate compares operations independently. Omit links if unresolved. Never link an unrelated field or use a rule quote as a measurement. A proof
about presence alone does not answer a request for a quantity. Review the current
derivation independently. Prior obligations are untrusted reminders, never evidence.
Link each listed obligation separately, including repeated ones. IDs may have gaps. Only use IDs listed in prior_obligations. Use the same concept
and scoped entity as in concept_registry. Identify omitted inputs for the ORIGINAL
objective even on an abstention. Inspect all applicable requirements independently
of the reason given. Return unmet_inputs for necessary inputs missing in the sources,
including other inputs besides the one tested. Do not list unused branches, convertible
data, or inputs supplied by derivation, even if their value is open. Each item must have entity, concept (resolved
unit-neutral name, never @ref), event (empty string if none), description, document_id,
quote (exact source substring requiring this input). If an answer omits a required
available input, flag it in issues. Raise an issue only for an error that a corrected derivation would remove. A doubt
that the sources leave open is not an issue, because no derivation can settle it: declare it as unsettled in account.
Then challenge every item. In account return exactly one entry for each ID in account_ids, which are the facts
and the questions. Ask of each one: does anything in the sources, or in the established method for this quantity, give it
another value? Each entry has id, status, value, unit, document_id, quote and reason. Use status other_value when another passage
gives a different value for the same datum, or states a datum that the derivation treats as not mentioned. Report the
other value even if you are sure that the value in use is the right one, and say in reason why it was chosen. That
choice is a deduction, and the person decides. In value and unit give what the passage alone says of that datum, with the
number and unit as written in quote, or true or false for a yes/no fact, and not what you would conclude from everything
else. Gate repeats the calculation with it and asks the person only if the answer changes, so do not decide that yourself.
A passage that gives the value in use is not another value. Use null if it gives none, and with every other status. Two values belong to different data only when the sources state the
difference in words: another subject, another property, or a moment outside the moment or period that the question asks
for. A second reading, a repeat or a later one inside that moment or period is another value of the same datum, and so is
one that does not say when or how it was obtained. declared_doubts lists what the derivation left undecided. Whenever one
of them is about the value of a datum, report here or in unused the value that it did not use. Use rule_missing when the established method would
limit, adjust or replace this value for this subject and no rule in the sources says so. Use unsettled when
the sources do not decide whether the value in use holds for what the rule asks, such as an ambiguous finding or a
measurement under other conditions. The person decides. Use incomplete when the
item lacks something that the question or the sources give it, such as a unit, a scale, a qualifier or a condition. When a
fact has scale, its value is the written number times factor. Check that quote means that factor and governs this row and
column of the source. If another scale governs it, use other_value. Do the
same with unit_quote and the unit. A result computed from
such facts is already in whole units and lacks no scale. For these
four give document_id, an exact quote and a reason that names the other value, the missing rule, what is lacking or what
is open.
An ID that ends in :parts asks about a sum
or an average: is there another part of the same whole in the sources that the derivation leaves out? If so, use
incomplete and quote that part. A part that the question excludes is not missing. Parts that add up to a total that
the sources state are complete.
Otherwise use settled and leave document_id, quote and reason empty. Do not challenge an item for style, rounding or
alternative methods, and do not raise an issue for what you declare here.
Then look the other way: account for what the derivation leaves out. Compare the whole sources with the facts,
rules and steps in paths. In unused list each source passage about the subject that could bear on the questioned
quantity and that no step uses. Each item has document_id, quote (exact source substring), other_value_of, value, unit, status and
reason. First state the fact in other_value_of: the ID in account_ids of the datum for which this passage gives a
different value, by the same test as above, with that value and unit, or an empty string and two nulls. It does not matter there which value is right. Then judge the
rest of the passage in status.
A passage that leaves open a
datum of the derivation belongs to account as unsettled, not here: one doubt is one entry. Use status rule_missing when the passage states something that would normally change an input, a limit, a branch,
a term or an adjustment of this quantity, but no rule in the sources says how to treat it. Name that rule in reason.
Use your knowledge of how such quantities are determined. The choice between two values is not a missing rule. Use status no_effect when the passage does not change
the result, and say why. That is never your conclusion about a passage with a value for a datum in use: put that datum in
other_value_of and Gate calculates it. Do not list passages that a step already uses, passages whose rule in the sources gives
no change, general context, alternative methods, rounding or facts absent from the sources. Do not raise an issue for these
passages. Use [] when nothing else could bear on the quantity. For each preselected coefficient or rule branch list the actual selector in selectors with step_id, fact_id, document_id and quote (exact rule excerpt). Check even implicit default branches. Use the source observation fact ID (never a kind="quote" rule ID) in selectors and links, even if a separate literal mention exists. If the fact or guard is absent report a missing_selector issue. Do not list branches tested dynamically inside an expression. Always return all seven arrays, for example
{"issues":[],"answer_goals":[],"links":[],"unmet_inputs":[],"selectors":[],"account":[],"unused":[]}."""
EXTRA_FIELDS = {
    "account": {"type":"array","items":{"type":"object","additionalProperties":False,
        "required":["id","status","value","unit","document_id","quote","reason"],
        "properties":{"id":{"type":"string"},
                      "status":{"type":"string","enum":["settled","other_value","unsettled","rule_missing","incomplete"]},
                      "value":{"type":["number","string","boolean","null"]},"unit":{"type":["string","null"]},
                      "document_id":{"type":"string"},"quote":{"type":"string"},"reason":{"type":"string"}}}},
    "unused": {"type":"array","items":{"type":"object","additionalProperties":False,
        "required":["document_id","quote","other_value_of","value","unit","status","reason"],
        "properties":{"document_id":{"type":"string"},"quote":{"type":"string"},"other_value_of":{"type":"string"},
                      "value":{"type":["number","string","boolean","null"]},"unit":{"type":["string","null"]},
                      "status":{"type":"string","enum":["no_effect","rule_missing"]},"reason":{"type":"string"}}}},
    "unmet_inputs": INPUT_SCHEMA,
    "selectors": {"type":"array","items":{"type":"object","additionalProperties":False,
        "required":["step_id","fact_id","document_id","quote"],
        "properties":{k:{"type":"string"} for k in ("step_id","fact_id","document_id","quote")}}},
    'answer_goals': {'type':'array','items':{'type':'string'}},
    'links': {'type':'array','items':{'type':'object','additionalProperties':False,
        'required':['obligation_id','current_id'],
        'properties':{'obligation_id':{'type':'string'},'current_id':{'type':'string'}}}}}


def obligation_class(kind):
    if kind=='result':
        return 'semantic'
    if kind in ('operation','scale'):
        return 'operational'
    return 'evidence'


def bind_objective(bundle, objective, response_kind, previous, unit_fp):
    if objective is None and previous is None and response_kind is None:
        return bundle
    if not isinstance(objective,dict) or set(objective) != {'question','value_type'} or not (
            isinstance(objective['question'],str) and objective['question'].strip()
            and objective['value_type'] in KINDS and response_kind in ('answer','abstention','question')):
        raise ValueError('Specify question, value_type and response_kind for every turn')
    cp = bundle.payload
    if response_kind=='question' and cp['original_claim']!=objective['question']:
        raise ValueError('A derivation request must be the exact original question')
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
                owner = None
                cert = g.get('operation_certificate',{})
                if earlier['response_kind'] in ('answer','question'):
                    owner = f'o{len(prior)+1}'
                    prior.append(dict(base,kind='result',derived=g['conclusion']))
                    prior.append(dict(turn=turn-1,kind='operation',owner=owner,certificate=cert))
                active_leaves = cert.get('active_leaves') if owner and isinstance(cert.get('active_leaves'), dict) else None
                operand_leaves = active_leaves['operand_leaves'] if active_leaves is not None else g['proof']['operand_leaves']
                app_leaves = active_leaves['applicability_leaves'] if active_leaves is not None else g['proof']['applicability_leaves']
                rule_leaves = set(active_leaves['rule_leaves'] if active_leaves is not None else g['proof']['rule_leaves'])
                leaves = set(operand_leaves + app_leaves)
                for f in vp['evidence_checks']:
                    conversion = cert.get('registered_scales',{}).get(f['claim_id'])
                    if owner and conversion:
                        if 'conversions' in conversion:
                            for sub_conv in conversion['conversions']:
                                prior.append(dict(
                                    turn=turn-1,
                                    kind='scale',
                                    owner=owner,
                                    conversion={k: v for k, v in sub_conv.items() if k != 'evidence'},
                                    evidence=sub_conv['evidence'],
                                ))
                        else:
                            prior.append(dict(turn=turn-1,kind='scale',owner=owner,conversion=conversion,
                                              evidence=f['evidence']))
                        continue
                    if f['claim_id'] in rule_leaves and f['kind']=='quote':
                        prior.append(dict(base,kind='rule',owner=owner,document_id=f['evidence']['document_id'],
                                          evidence=f['evidence'],rule_excerpt=f['evidence']['quote']))
                    if f['claim_id'] not in leaves or f['kind'] not in ('literal','interpreted') or f['polarity']!=1:
                        continue
                    prior.append(dict(turn=turn-1, owner=owner, subject=f['entity'], predicate=f['predicate'],
                                      scope=f['scope'], conditions=f['conditions'], revision=f['revision_mode'],
                                      kind='input' if earlier['response_kind'] in ('answer','question') else 'witness',
                                      field=f['predicate'], evidence=f['evidence'], source_kind=f['kind'],
                                      roles=[k for k, vals in (('operand_leaves', operand_leaves), ('applicability_leaves', app_leaves)) if f['claim_id'] in vals],
                                      observed={'value':f['value'],'unit':f['unit']},
                                      **{k:f[k] for k in ('semantic_id','concept','event') if k in f}))
            for gap in g.get('missing_premises',[]):
                gap_entry = dict(base,kind='gap',description=gap['description'])
                if earlier['response_kind'] == 'abstention':
                    gap_entry['source_response_kind'] = 'abstention'
                prior.append(gap_entry)
        for req in vp.get('unmet_inputs',[]) if accepted else []:
            prior.append(dict(turn=turn-1, kind='requirement', subject=req['entity'],
                              predicate=req['concept'], concept=req['concept'], event=req['event'],
                              semantic_id=req['semantic_id'], description=req['description'],
                              evidence=dict(document_id=req['document_id'],quote=req['quote'])))
        for check in vp.get('repair_checks',[]) if accepted else []:
            prior.append(dict(check,turn=turn-1))
    for i, item in enumerate(prior):
        item['category'] = obligation_class(item['kind'])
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
                                 for item in state['prior'] if item.get('category')!='operational']}


def _witness_covered_by_interpretation(item, fact, interp_by_fact):
    """True when a literal string witness is backed by an audited model interpretation."""
    if (item.get('kind') != 'witness' or item.get('source_kind') != 'literal'
            or fact.get('kind') != 'interpreted' or fact.get('polarity') != 1):
        return False
    observed = item.get('observed') or {}
    val = observed.get('value')
    if observed.get('unit') is not None or fact.get('unit') is not None:
        return False
    if not isinstance(val, str) or not val.strip():
        return False
    reading = interp_by_fact.get(fact.get('claim_id'))
    if not isinstance(reading, dict):
        return False
    if (reading.get('document_id') != item['evidence']['document_id']
            or reading.get('interpreted_value') != fact.get('value')):
        return False
    pattern = r'(?<!\w)' + re.escape(val.strip()) + r'(?!\w)'
    return (re.search(pattern, str(reading.get('quote') or ''), re.IGNORECASE) is not None
            or literal_anchor(item['evidence'], fact['evidence'], val) is not None)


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
    known = {item['obligation_id'] for item in prior if item.get('category')!='operational'}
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
    root_counts = {}
    root_to_goal = {}
    for gid, g in answers.items():
        root_id = (g.get('proof') or {}).get('root')
        if root_id:
            root_counts[root_id] = root_counts.get(root_id, 0) + 1
            root_to_goal[root_id] = gid
    unique_root_to_goal = {rid: gid for rid, gid in root_to_goal.items() if root_counts[rid] == 1}
    leaves = {pid for g in answers.values() for key in ('operand_leaves','applicability_leaves')
              for pid in g['proof'][key]}
    facts = {f['claim_id']:f for f in vp['evidence_checks'] if f['claim_id'] in leaves
             and f['kind'] in ('literal','interpreted') and f['polarity']==1}
    citations = {pid for g in answers.values() for pid in g['proof']['rule_leaves']}
    rules = {f['claim_id']:f['evidence'] for f in vp['evidence_checks']
             if f['claim_id'] in citations and f['kind']=='quote'}
    checks = []
    used_results = set()
    verified_results = set()
    equivalent_results = set()
    bridges = reviewed_pairs(state, facts, review)
    interp_by_fact = {
        r['fact_id']: r for r in (vp.get('interpretations') or [])
        if isinstance(r, dict) and r.get('fact_id')
    }
    all_facts = {f['claim_id']:f for f in vp['evidence_checks']}
    aligned = {}
    for item in prior:
        oid = item['obligation_id']
        ref = bindings.get(oid)
        if item['kind'] == 'result' and ref not in answers and ref in unique_root_to_goal:
            ref = unique_root_to_goal[ref]
            bindings[oid] = ref
        ok = False
        detail = {}
        owner = item.get('owner')
        linked = bindings.get(owner)
        current = answers.get(linked)
        candidates = [current] if current else ([] if owner else list(answers.values()))
        if item['kind']=='result' and ref in answers:
            old, new = item['derived'], answers[ref]['conclusion']
            # One new result cannot discharge multiple independent goals in one turn.
            slot = (item['turn'], ref)
            ok = (slot not in used_results and all(old[k]==new[k] for k in ('conditions','scope','revision','polarity'))
                  and same_field(old,new) and same_role(old,new)
                  and same_value(old,new,registry))
            used_results.add(slot)
            if ok:
                verified_results.add(oid)
        elif item['kind']=='operation' and current:
            ref = linked
            old = item['certificate']
            new = current.get('operation_certificate',{})
            ok = owner in verified_results and equivalent(old,new)
            lattice_matched = False
            contextual = []
            if not ok and owner in verified_results and lattice_equivalent(old, new):
                ok = True
                lattice_matched = True
            if not ok and owner in verified_results:
                proof = current['proof']
                contextual = [b for b in bridges.get(owner,[])
                              if b['current_id'] in proof['applicability_leaves']
                              or b['current_id'] in proof['operand_leaves']]
                # A reviewed pair may point at a literal mention instead of the
                # executed selector. Only repair a unique, anchored reference.
                contextual = [b for b in contextual if selector_link(b, bindings, all_facts)]
                ok = (len({b['obligation_id'] for b in contextual}) == len(contextual)
                      and translate(old,new,contextual))
            if ok:
                equivalent_results.add(owner)
            detail = dict(previous=old.get('fingerprint'),current=new.get('fingerprint'),
                          comparison=('same_route' if old.get('route')==new.get('route')
                                      else 'lattice_equivalent_route' if lattice_matched
                                      else 'equivalent_route')
                          if ok else 'not_proven')
            if ok and contextual:
                detail.update(comparison='contextual_selector', alignments=contextual)
                for bridge in contextual:
                    key = bridge['obligation_id']
                    bridge['submitted_id'] = bindings.get(key)
                    bindings[key] = bridge['current_id']
                    aligned[key] = bridge
        elif item['kind']=='scale' and current:
            ref = linked
            conversion = item['conversion']
            ok = (owner in equivalent_results and digest(item['evidence'])==conversion['citation']
                  and str(scale(conversion['source'],conversion['target'],registry))==conversion['factor'])
            detail = dict(basis='registry_and_source',**conversion)
        elif item['kind']=='rule' and ref in rules:
            a, b = item['evidence'], rules[ref]
            ok = (any(ref in g['proof']['rule_leaves'] for g in candidates)
                  and a['document_id']==b['document_id'] and a['revision']==b['revision']
                  and max(a['start'],b['start']) < min(a['end'],b['end']))
        elif item['kind'] in ('input','witness','gap','requirement'):
            if ref not in facts and item['kind'] == 'witness' and ref in all_facts:
                mention = all_facts[ref]
                obs_val = (item.get('observed') or {}).get('value')
                if (mention.get('kind') == 'literal' and mention.get('polarity') == 1
                        and same_property(item, mention) and same_value(item['observed'], mention, registry)
                        and isinstance(obs_val, str)):
                    matched_interps = [
                        cand_fact for cand_fact in facts.values()
                        if same_property(item, cand_fact)
                        and any(
                            cand_fact['claim_id'] in g['proof']['operand_leaves']
                            or cand_fact['claim_id'] in g['proof']['applicability_leaves']
                            for g in candidates
                        )
                        and _witness_covered_by_interpretation(item, cand_fact, interp_by_fact)
                        and literal_anchor(mention['evidence'], cand_fact['evidence'], obs_val) is not None
                    ]
                    if len(matched_interps) == 1:
                        detail['submitted_id'] = ref
                        ref = matched_interps[0]['claim_id']
            if ref in facts:
                ok = facts[ref]['value'] is not None
                if item.get('semantic_id') and (item['kind'] in ('input','witness','requirement') or item['predicate'].startswith('present:')):
                    ok = ok and same_property(item,facts[ref])
                if item['kind'] in ('input','witness'):
                    a, b = item['evidence'], facts[ref]['evidence']
                    observed = item['observed']
                    fact = facts[ref]
                    witness_interp = _witness_covered_by_interpretation(item, fact, interp_by_fact)
                    if witness_interp:
                        detail['interpretation_fact_id'] = fact['claim_id']
                    if oid in aligned:
                        detail['alignment_id'] = aligned[oid]['pair_id']
                    ok = (ok and (oid in aligned or witness_interp or fact['kind']==item['source_kind'])
                          and any(
                              ref in g['proof']['operand_leaves'] or ref in g['proof']['applicability_leaves']
                              for g in candidates
                          )
                          and (oid in aligned or witness_interp or same_value(observed,fact,registry))
                          and item['subject']==fact['entity'] and item['scope']==fact['scope']
                          and item['conditions']==fact['conditions'] and item['revision']==fact['revision_mode']
                          and a['document_id']==b['document_id'] and a['revision']==b['revision']
                          and (same_property(item,fact) or max(a['start'],b['start']) < min(a['end'],b['end'])))
        if (not ok and item['kind'] == 'gap'
                and state['response_kind'] == 'question'
                and item.get('source_response_kind') == 'abstention'
                and str(item.get('predicate') or '').startswith('present:')
                and not vp.get('unmet_inputs')
                and vp.get('semantic_review') == 'no_objection'
                and bool(answers) and len(answers) == len(ids)):
            ok = True
            detail['discharged_by'] = 'independent_question_derivation'
        checks.append(dict(obligation_id=oid,kind=item['kind'],current_id=ref,
                           category=obligation_class(item['kind']), **detail,
                           status='rechecked' if ok else 'open'))
    complete = (not vp.get('unmet_inputs') and state['response_kind'] in ('answer','question') and vp['derivation_status']=='valid'
                and bool(answers) and len(answers)==len(ids)
                and all(g['formal_comparison']==('not_evaluated' if state['response_kind']=='question' else 'satisfied') for g in rows.values())
                and all(c['status']=='rechecked' for c in checks))
    return dict(key=state['key'],turn=state['turn'],answer_goals=ids,checks=checks[:len(state['prior'])],
                repair_checks=checks[len(state['prior']):],
                pending_inputs=vp.get('unmet_inputs',[]),
                status='fulfilled' if complete else 'open')
