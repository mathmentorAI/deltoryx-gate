"""Local semantic bridges between independently checked categorical equality guards."""
import re
from collections import Counter

from ..semantic.models import digest
from .equivalence import atom, guard_key, equivalent
from .semantic_identity import same_property, same_value

FIELDS = {'pair_id':'string', 'equivalent':'boolean', 'quote':'string', 'reason':'string'}
SCHEMA = {'type':'array','items':{'type':'object','additionalProperties':False,
          'required':list(FIELDS),'properties':{k:{'type':v} for k,v in FIELDS.items()}}}
PROMPT = """
Additionally return alignments, one object per selector_pairs entry with pair_id,
equivalent (boolean), quote (copy the literal anchor verbatim when it is a single label,
or an exact verbatim substring from the anchor excerpt), reason (specific justification).
Judge whether both labels denote the same category or boolean condition for the cited
observation under the applicable source rule. Check entity, event, context, exceptions and branch.
Ordinary translations or boolean recodings of the same criterion can be justified by language
and clinical knowledge. Explain the equivalence.
A shared field or a plausible association is insufficient. If uncertain, ambiguous
or different, return false. A prior label is untrusted and cannot establish a fact.
Continue to link the earlier input independently in links."""


def _overlap_span(a, b):
    if (a['document_id'], a['revision']) != (b['document_id'], b['revision']):
        return None
    start, end = max(a['start'], b['start']), min(a['end'], b['end'])
    if start >= end:
        return None
    left, right = [r['quote'][start-r['start']:end-r['start']] for r in (a,b)]
    if left != right or not left.strip():
        return None
    return start, end, left


def _is_categorical_value(value):
    if isinstance(value, bool):
        return True
    return (isinstance(value, str) and 0 < len(value) <= 80 and value.strip() == value
            and any(c.isalpha() for c in value))


def literal_anchor(a, b, label):
    ov = _overlap_span(a, b)
    if ov is None:
        return None
    start, _, left = ov
    matches = list(re.finditer(r'(?<!\w)' + re.escape(label) + r'(?!\w)', left))
    if len(matches) == 1:
        return start + matches[0].start()


def pairs(state, facts):
    for item in state.get('prior', []):
        roles = set(item.get('roles') or [])
        if (item['kind'] != 'input' or not roles or not roles <= {'applicability_leaves', 'operand_leaves'}
                or not item.get('semantic_id') or item['observed']['unit'] is not None):
            continue
        for fact in facts:
            kinds = {item['source_kind'], fact['kind']}
            if (not same_property(fact,item) or fact['polarity'] != 1
                    or kinds not in ({'literal','interpreted'}, {'interpreted'})
                    or fact['unit'] is not None or fact['entity'] != item['subject']
                    or fact['revision_mode'] != item['revision']
                    or any(item.get(k) != fact.get(k) for k in ('event','scope','conditions'))):
                continue
            before, after = item['observed']['value'], fact['value']
            if not (_is_categorical_value(before) and _is_categorical_value(after)):
                continue
            if isinstance(before, bool) and isinstance(after, bool):
                continue
            if type(before) is type(after) and before == after:
                continue
            evidence = item['evidence']
            if kinds == {'literal', 'interpreted'}:
                if item['roles'] != ['applicability_leaves'] or not (isinstance(before, str) and isinstance(after, str)):
                    continue
                if any(c.isnumeric() for c in before) or any(c.isnumeric() for c in after):
                    continue
                literal = before if item['source_kind']=='literal' else after
                offset = literal_anchor(evidence, fact['evidence'], literal)
                if offset is None:
                    continue
                anchor_text = literal
            else:
                ov = _overlap_span(evidence, fact['evidence'])
                if ov is None:
                    continue
                offset, _, anchor_text = ov
            pair = dict(obligation_id=item['obligation_id'], current_id=fact['claim_id'],
                        before=before, after=after, anchor=anchor_text, start=offset,
                        document_id=evidence['document_id'], revision=evidence['revision'],
                        concept=item['concept'], entity=item['subject'], event=item.get('event'))
            yield dict(pair, pair_id=digest([state['key'],state['turn'],pair])), item, fact


def _term_vars(terms_obj):
    found = set()
    if isinstance(terms_obj, dict):
        for val in terms_obj.values():
            found.update(_term_vars(val))
    elif isinstance(terms_obj, list):
        for entry in terms_obj:
            if isinstance(entry, list) and len(entry) == 2 and isinstance(entry[0], list):
                for pair in entry[0]:
                    if isinstance(pair, list) and len(pair) == 2 and isinstance(pair[0], str):
                        found.add(pair[0])
    return found


def translate(old, new, bridges):
    """Preserve both fingerprints and prove exact equality modulo a bijection of guards and applicability selector atoms."""
    if not bridges or not equivalent(old,old) or not equivalent(new,new):
        return False
    guards = old['form']['guards']
    target = new['form']['guards']
    mapping = {b['old_key']:b['new_key'] for b in bridges}
    if len(mapping) != len(bridges) or len(set(mapping.values())) != len(mapping):
        return False
    if any(guards.count(k)!=1 or target.count(v)!=1 or k in target or v in guards
           for k,v in mapping.items()):
        return False
    atom_map = {
        b['old_atom']: b['new_atom']
        for b in bridges
        if b.get('old_atom') and b.get('new_atom') and b['old_atom'] != b['new_atom']
    }
    if atom_map:
        old_inputs = old['form'].get('inputs')
        if old_inputs is None or len(set(atom_map.values())) != len(atom_map):
            return False
        term_vars = _term_vars(old['form'].get('terms'))
        nonzero_vars = set(old['form'].get('nonzero') or ())
        if any(oa in term_vars or oa in nonzero_vars or old_inputs.count(oa) != 1 for oa in atom_map):
            return False
        kept_inputs = {a for a in old_inputs if a not in atom_map}
        if any(na in kept_inputs for na in atom_map.values()):
            return False
        return dict(
            old['form'],
            guards=sorted(mapping.get(k,k) for k in guards),
            inputs=sorted(atom_map.get(a, a) for a in old_inputs),
        ) == new['form']
    return dict(old['form'], guards=sorted(mapping.get(k,k) for k in guards)) == new['form']


def selector_link(pair, bindings, facts):
    ref = bindings.get(pair['obligation_id'])
    if ref is None or ref == pair['current_id']:
        return True
    mention = facts.get(ref)
    if not mention or mention['kind'] != 'literal' or mention['polarity'] != 1:
        return False
    selector = facts[pair['current_id']]
    return (same_property(mention,selector)
            and same_value(mention,dict(value=pair['anchor'],unit=None))
            and literal_anchor(mention['evidence'],selector['evidence'],pair['anchor']) == pair['start'])


def reviewed_pairs(state, facts, review):
    rows = review.get('alignments')
    if not isinstance(rows,list) or not rows:
        return {}
    candidates = {p['pair_id']:(p,i,f) for p,i,f in pairs(state,facts.values())}
    ids = Counter(r['pair_id'] for r in rows if isinstance(r,dict) and isinstance(r.get('pair_id'),str))
    result = {}
    for row in rows:
        if (not isinstance(row,dict) or set(row)!=set(FIELDS) or row['equivalent'] is not True
                or not isinstance(row['reason'],str) or not row['reason'].strip()
                or not isinstance(row['pair_id'],str) or ids[row['pair_id']]!=1
                or row['pair_id'] not in candidates):
            continue
        pair, item, fact = candidates[row['pair_id']]
        if {item['source_kind'], fact['kind']} == {'literal', 'interpreted'}:
            if row['quote'] != pair['anchor']:
                continue
        elif not isinstance(row['quote'], str) or not row['quote'].strip() or row['quote'] not in pair['anchor']:
            continue
        prior = dict(item, entity=item['subject'], polarity=1, kind=item['source_kind'],
                     unit=None, revision_mode=item['revision'])
        old_atom = atom(prior)
        new_atom = atom(fact)
        keys = [guard_key(at, dict(operator='eq',value=v,unit=None))
                for at,v in ((old_atom,pair['before']), (new_atom,pair['after']))]
        result.setdefault(item['owner'], []).append(dict(pair, reason=row['reason'],
                                                         old_key=keys[0], new_key=keys[1],
                                                         old_atom=old_atom, new_atom=new_atom))
    return result


READING_SCHEMA = {'type':'array','items':{'type':'object','additionalProperties':False,
    'required':['fact_id','quote','reason'],
    'properties':{k:{'type':'string'} for k in ('fact_id','quote','reason')}}}
READING_PROMPT = """
Also return interpretations, an array with one object per interpretation_ids entry.
Give fact_id, quote (exact original words from the cited fact evidence, in the
source language) and reason (explain the meaning and contextual justification).
An ordinary translation is a model interpretation, never a new literal. No separate
translation rule is needed. Report doubtful or wrong readings in issues. If issues
is nonempty, interpretations may be empty."""


def reviewed_readings(payload, rows):
    """Bind the independent reviewer's interpretation to the precise admitted reading."""
    expected = set(payload['interpretation_ids'])
    facts = {f['claim_id']:f for f in payload['facts']}
    if not isinstance(rows,list) or len(rows)!=len(expected):
        raise ValueError('Each interpreted category requires one justification')
    result = []
    for row in rows:
        if (not isinstance(row,dict) or set(row)!={'fact_id','quote','reason'}
                or not all(isinstance(v,str) and v.strip() for v in row.values())
                or row['fact_id'] not in expected):
            raise ValueError('Unknown, duplicate or incomplete reading')
        expected.remove(row['fact_id'])
        fact = facts[row['fact_id']]
        if row['quote'] not in fact['evidence']['quote']:
            raise ValueError('Interpretation must quote its own evidence')
        result.append(dict(row,document_id=fact['evidence']['document_id'],
                           interpreted_value=fact['value'],responsibility='model'))
    return result
