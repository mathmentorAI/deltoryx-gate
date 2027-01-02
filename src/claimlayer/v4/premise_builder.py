"""Layer 3: semantic premises with independently checkable source binding."""
from __future__ import annotations
from dataclasses import asdict
from decimal import Decimal
import re
from typing import Any, Mapping
from ..semantic.models import EvidenceRef, SourceDocument
from .contracts import ContextBundle, TaskSpec, PremiseSet, ContractError, problem
from .context import documents
from .diff_evidence import parse_unified_diff, verify_diff_presence, diff_premise_metadata, find_revision_pair
from .precision import declared_scale, display, enclosures, is_written, rational, unit_named
from .premise_grounding import verify_premise_grounding, _quantity_spans
from .reconstruction import premise_fidelity
from .semantic_identity import property_identity


class PremiseBindingError(ValueError):
    """Source-binding rejection that keeps each finding's code, message and detail for repair."""
    def __init__(self, findings):
        self.findings=[dict(code=str(f.get('code')),message=str(f.get('message') or ''),detail=f.get('detail')) for f in findings]
        super().__init__(';'.join(f['code'] for f in self.findings))


# Actionable repair guidance per finding code (layer 3 -> layer 4 feedback). Generic text loses the
# reason and made repairs repeat the same defect in the 23-nov run.
REPAIR_GUIDANCE={
    'INVALID_SHARED_UNIT_SPAN':'Use null unless the cited text contains the exact pair and trailing unit. Only the earlier value can share the trailing unit.',
    'INCOMPLETE_SCALE':'Declare scale_factor and scale_quote together, or leave both null.',
    'INVALID_SCALE_FACTOR':'scale_factor is the power of ten that multiplies the number as written, for example 1000 for a table in thousands. Use null when the number has no scale.',
    'SCALE_QUOTE_NOT_FOUND':'scale_quote must be an exact substring of the same document, the words that state the scale.',
    'SCALE_WORDS_DISAGREE':'The words in scale_quote state another multiplier. Correct scale_factor or quote the words that govern this number.',
    'SCALE_ALREADY_APPLIED':'With a scale, value is the number exactly as written in the cited text. Gate multiplies it.',
    'UNIT_QUOTE_NOT_FOUND':'unit_quote must be an exact substring of the same document, the words that state the unit of the number.',
    'SCALE_NEEDS_LITERAL':'A scale applies only to a literal number written in the source.',
    'DIRECTION_SIGN_MISMATCH':'Offsets toward the past (before, earlier, ago, antes, hace) must be NEGATIVE numbers with direction="before"; toward the future POSITIVE with direction="after".',
    'EVENT_VALUE_MISMATCH':'Check the referenced event against the competing source clause.',
    'ENTITY_VALUE_CLAUSE_MISMATCH':'Check which entity owns this value in the cited source.',
    'EXPLICIT_UNIT_DROPPED':'Keep the explicit unit. For conversions use unit_conversion on the original quantity with parameters.target_unit, never a bare multiplier.',
    'TRUNCATED_QUANTITY_REFERENCE':'Include the entire quantity and its unit in the reference.',
    'UNIT_MISMATCH_WITH_EVIDENCE':'Keep the cited unit and convert explicitly using unit_conversion; if the source contains a typo/unregistered unit spelling, use kind="interpreted" with the intended registered unit.',
    'VALUE_NOT_IN_EVIDENCE':'A literal premise value must match the cited span (verbatim value/date/weekday, or an equivalent declared unit conversion or compound measurement such as "5 ft 3 in" -> 63 in). Never copy a derived or claimed target answer into a literal premise; extract the atomic source inputs and compute the target with plan steps. If the source uses a non-verbatim synonym (e.g. \'woman\' vs \'female\'), either use the exact source wording or set kind=\'interpreted\'. Use kind=interpreted only for an uncomputable model reading.',
    'MISSING_SOURCE_REFERENCE':'Every premise must cite its source. Supply BOTH line_start and line_end as actual 1-based DOCUMENT line numbers (1 and 1 for a one-line source), or for non-diff_presence premises supply a nonempty quote copied exactly from the source. With a line range omit quote. diff_presence requires a line range. If the evidence cannot be located, remove the unreferenced premise and declare the missing evidence in missing_premises; do not change the frozen task.',
    'SOURCE_REVISION_MISMATCH':'Copy the source revision string exactly as given, or omit the revision field.',
    'QUOTE_NOT_FOUND_IN_SOURCE':'quote must be an exact substring of the source; or cite line_start/line_end and omit quote.',
    'QUOTE_RANGE_MISMATCH':'When using a line range, omit quote or copy the exact source range including diff prefixes.',
    'INVALID_LINE_RANGE':'line_start/line_end are 1-based DOCUMENT line numbers from numbered_text, with line_start <= line_end.',
    'DIFF_PRESENCE_AMBIGUOUS_SIDE':'Cite a range containing only added, only removed or only context lines. For a mixed-side block, use kind=quote; do not guess a side.',
    'DIFF_PRESENCE_FILE_MISMATCH':'Use the exact file path of the cited range; do not cite another file. Omit file only when the entire range identifies one file and one side.',
    'DIFF_PRESENCE_SIDE_MISMATCH':'The declared side conflicts with the cited lines. Choose the intended range and its actual side; do not relabel removed or context lines as added.',
    'DIFF_PRESENCE_INVALID_SIDE':'Use side=added, removed or context, or omit it only for a range that unambiguously identifies one file and one side.',
    'UNKNOWN_PREMISE_KIND':'Premise kind MUST be one of "literal", "interpreted", "quote", or "diff_presence" (never "fact" or "claim"; "fact" is only for task.goals[].kind).',
    'INVALID_BOOLEAN_BASIS':'boolean_basis is allowed only on interpreted boolean premises and must be "stated", "inferred", "not_mentioned" or "not_examined".',
    'MISSING_BASIS_NOTE':'boolean_basis="inferred" or "not_examined" requires a nonempty basis_note explaining the reading of the cited quote.',
    'INVALID_DEFAULT_RULE_REFERENCE':'default_rule_id is allowed only with boolean_basis="not_mentioned" and must reference an admitted quote premise.',
}

BOOLEAN_BASES = ('stated', 'inferred', 'not_mentioned', 'not_examined')


def _reference(raw,doc):
    if raw.get('revision') and raw['revision']!=doc.revision:
        raise ValueError('SOURCE_REVISION_MISMATCH')
    a,b=raw.get('line_start'),raw.get('line_end')
    if a is not None or b is not None:
        lines=doc.text.split('\n')
        if type(a) is not int or type(b) is not int or not 1<=a<=b<=len(lines):
            raise ValueError('INVALID_LINE_RANGE')
        start=sum(len(x)+1 for x in lines[:a-1]);end=sum(len(x)+1 for x in lines[:b])-1
        end=min(end,len(doc.text))
        quote=doc.text[start:end]
        if raw.get('quote') is not None and raw['quote']!=quote:
            raise ValueError('QUOTE_RANGE_MISMATCH')
    else:
        quote=raw.get('quote')
        if not isinstance(quote,str) or not quote:
            raise ValueError('MISSING_SOURCE_REFERENCE')
        start=doc.text.find(quote);end=start+len(quote)
        if start<0:raise ValueError('QUOTE_NOT_FOUND_IN_SOURCE')
    if not quote:raise ValueError('EMPTY_SOURCE_REFERENCE')
    return EvidenceRef(doc.document_id,doc.revision,start,end,quote)


def _shared_unit_reference(span, quote, value, unit, registry):
    """Check a model-selected group and trailing unit, without certifying semantic scope."""
    if (not isinstance(span, str) or not span or quote.count(span) != 1
            or type(value) not in (int, float)):
        return False
    start = quote.index(span)
    if start and (quote[start-1].isdigit() or quote[start-1] in ".+-"):
        return False
    for _, _, (lo, hi), name, _ in _quantity_spans(quote, registry):
        if name != unit or hi != start + len(span) or lo <= start:
            continue
        prefix = quote[start:lo]
        numbers = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)\s*(?:[/,;–]|to|and|y)\s*", prefix)
        if numbers and Decimal(numbers[1]) == Decimal(str(value)):
            return True
    return False



# The number is in the source, but not whose it is or which moment it belongs to.
UNCLEAR = frozenset({'owner_unclear', 'event_unclear'})
# The number stands between parentheses, which can mean that it is negative.
SIGN_READ = frozenset({'sign_unclear', 'sign_read_by_model'})


def _is_number(value: Any) -> bool:
    return isinstance(value,(int,float,Decimal)) and not isinstance(value,bool)


def bind_premise(raw: Mapping[str,Any], docs: Mapping[str,SourceDocument], registry: Any) -> dict[str,Any]:
    """Pure source checks. Values interpreted by the model remain explicitly unverified."""
    pid=str(raw.get('claim_id') or '')
    if not pid:raise ValueError('MISSING_PREMISE_ID')
    doc=docs.get(str(raw.get('document_id') or ''))
    if doc is None:raise ValueError('SOURCE_DOCUMENT_NOT_FOUND')
    kind=raw.get('kind','literal')
    if kind not in ('literal','interpreted','quote','diff_presence'):
        raise ValueError('UNKNOWN_PREMISE_KIND')
    def _opt_str(val):
        if val is None:
            return None
        if isinstance(val, str):
            s = val.strip()
            return s if s else None
        return val

    boolean_basis=_opt_str(raw.get('boolean_basis'))
    basis_note=_opt_str(raw.get('basis_note'))
    default_rule_id=_opt_str(raw.get('default_rule_id'))
    if kind != 'interpreted' or not isinstance(raw.get('value'), bool):
        # Ignore boolean_basis metadata on non-boolean or non-interpreted premises instead of rejecting the datum.
        boolean_basis = None
        basis_note = None
        default_rule_id = None
    elif boolean_basis is not None:
        if boolean_basis not in BOOLEAN_BASES:
            raise ValueError('INVALID_BOOLEAN_BASIS')
        if boolean_basis in ('inferred', 'not_examined') and (not isinstance(basis_note, str) or not basis_note):
            raise ValueError('MISSING_BASIS_NOTE')
        if boolean_basis != 'not_mentioned' and default_rule_id is not None:
            raise ValueError('INVALID_DEFAULT_RULE_REFERENCE')
        if default_rule_id is not None and not isinstance(default_rule_id, str):
            raise ValueError('INVALID_DEFAULT_RULE_REFERENCE')
    else:
        # Ignore stray basis_note without boolean_basis (stays undetermined).
        basis_note = None
        if default_rule_id is not None:
            raise ValueError('INVALID_DEFAULT_RULE_REFERENCE')
    is_unquoted_not_mentioned = (
        boolean_basis == 'not_mentioned'
        and raw.get('quote') in (None, '')
        and raw.get('line_start') is None
        and raw.get('line_end') is None
    )
    if is_unquoted_not_mentioned:
        if raw.get('revision') and raw['revision'] != doc.revision:
            raise ValueError('SOURCE_REVISION_MISMATCH')
        ref = None
        ev_dict = {'document_id': doc.document_id, 'revision': doc.revision, 'start': None, 'end': None, 'quote': ''}
        checks = ['source_document_and_revision', 'boolean_not_mentioned']
    else:
        ref = _reference(raw, doc)
        ev_dict = asdict(ref)
        checks = ['source_document_and_revision', 'verbatim_span_bound']
    dmap=parse_unified_diff(doc.text)
    diff=None;presence=None;binding=None
    if dmap is not None and ref is not None:
        binding=dmap.binding_for_span(ref.start,ref.end)
        if binding.get('document_lines'):
            diff=diff_premise_metadata(dmap,doc.document_id,*binding['document_lines'])
    subject=str(raw.get('entity') or raw.get('subject') or '')
    predicate=str(raw.get('predicate') or '')
    value=raw.get('value');unit=raw.get('unit');fixed=False
    factor=declared_scale(raw.get('scale_factor'),raw.get('scale_quote'),doc.text)
    scale=None
    if factor is not None:
        if kind!='literal' or not _is_number(value):
            raise ValueError('SCALE_NEEDS_LITERAL')
        if not is_written(ref.quote,value):
            raise ValueError('SCALE_ALREADY_APPLIED')
        scale=dict(factor=factor,quote=raw['scale_quote'],written=value)
    reclassified_by_gate=None
    if kind=='diff_presence':
        defects,presence=verify_diff_presence(raw,doc.text,dmap,find_revision_pair(d.text for d in docs.values()))
        if defects:raise PremiseBindingError(defects)
        subject=presence['file'];predicate='text_present';value=True;unit=None;fixed=True
        checks.append('diff_presence_verified')
    elif kind=='quote':
        subject=next(iter(dmap.files()),doc.document_id) if dmap is not None else doc.document_id
        predicate='text_span';value=ref.quote;unit=None;fixed=True
    elif kind=='literal':
        def ground(candidate):
            return verify_premise_grounding({**raw,'value':candidate,'quote':ref.quote,'revision':doc.revision,'_reference_start':ref.start+len(ref.quote)-len(ref.quote.lstrip())},docs,unit_registry=registry,diff_files=(binding.get('files') if isinstance(binding,Mapping) else None))
        # "(598)" does not say whether it is a negative number. The model reads the sign.
        signs=(1,-1) if _is_number(value) and value<0 and any(enclosures(ref.quote,value)) else (1,)
        full=None if scale is None else display(rational(value)*factor)
        # The words of the scale can stand between the number and its unit, as in "$ 385 million".
        first=None
        for candidate,sign in [(v,s) for v in (value,full) if v is not None for s in signs]:
            gr=ground(candidate if sign>0 else display(-rational(candidate)))
            first=first or gr
            if gr.grounded:break
        # A second attempt never hides what was wrong with the number as declared.
        if not gr.grounded:raise PremiseBindingError([dict(code=d.code,message=d.message,detail=d.detail) for d in first.defects])
        value,unit=full if scale is not None else gr.normalized_value if sign>0 else display(-rational(gr.normalized_value)),gr.normalized_unit
        checks.extend(gr.checks_passed)
        if scale is not None:checks.append('scale_declared_by_model')
        if sign<0:checks.append('sign_read_by_model')
        fixed=premise_fidelity(value)=='literal'
    elif kind=='interpreted' and not isinstance(value,bool):
        # Changing the label to interpreted cannot bypass explicit registered source units.
        gr=verify_premise_grounding({**raw,'quote':ref.quote,'revision':doc.revision,'_reference_start':ref.start+len(ref.quote)-len(ref.quote.lstrip())},docs,unit_registry=registry,diff_files=(binding.get('files') if isinstance(binding,Mapping) else None))
        conflicts=[dict(code=d.code,message=d.message,detail=d.detail) for d in gr.defects
                   if d.code in ('EXPLICIT_UNIT_DROPPED','TRUNCATED_QUANTITY_REFERENCE')
                   or (d.code=='UNIT_MISMATCH_WITH_EVIDENCE' and not (d.detail or {}).get('opaque_source_unit'))]
        if conflicts:raise PremiseBindingError(conflicts)
        if (
            isinstance(value, (int, float, Decimal))
            and gr.grounded
            and 'unit_explicit' in gr.checks_passed
            and not UNCLEAR & set(gr.checks_passed)
            and premise_fidelity(gr.normalized_value) == 'literal'
        ):
            value,unit=gr.normalized_value,gr.normalized_unit
            checks.extend(gr.checks_passed)
            checks.append('reclassified_interpreted_as_literal')
            fixed=True
            reclassified_by_gate='interpreted_to_literal'
        elif unit and gr.grounded:
            unit=gr.normalized_unit
            checks.extend(c for c in gr.checks_passed if c in ('unit_explicit','unit_converted','unit_inferred'))
    if kind in ('literal','interpreted') and _is_number(raw.get('value')) and raw['value']>0:
        enclosed=enclosures(ref.quote,raw['value'])
        if enclosed and all(enclosed):checks.append('sign_unclear')
    if not subject:
        subject=doc.document_id
    if not predicate:raise ValueError('MISSING_PREMISE_SUBJECT_OR_PREDICATE')
    if unit is not None:unit=registry.lookup(str(unit)).name
    conditions=raw.get('conditions',[]);scope=raw.get('scope',{})
    if not isinstance(conditions,list) or not isinstance(scope,dict):raise ValueError('INVALID_PREMISE_SCOPE_OR_CONDITIONS')
    if kind in ('diff_presence','quote'):
        # The model cannot attach behavioral conditions to a mechanical span fact.
        conditions=[];scope={}
    if type(raw.get('polarity',1)) is not int or raw.get('polarity',1) not in (1,-1):raise ValueError('INVALID_PREMISE_POLARITY')
    origin=next((c[5:] for c in checks if c in ('unit_explicit','unit_converted','unit_inferred')),
                'inferred' if unit else 'none')
    shared = raw.get('shared_unit_span')
    if shared is not None:
        if kind != 'literal' or origin != 'inferred' or not _shared_unit_reference(
                shared, ref.quote, value if scale is None else scale['written'], unit, registry):
            raise ValueError('INVALID_SHARED_UNIT_SPAN')
        origin = 'shared'
        checks.append('shared_unit_span_bound')
    unit_quote = raw.get('unit_quote')
    if unit_quote is not None:
        if not isinstance(unit_quote, str) or not unit_quote.strip() or unit_quote not in doc.text:
            raise ValueError('UNIT_QUOTE_NOT_FOUND')
        if unit is None or origin != 'inferred':
            unit_quote = None
        elif unit_named(unit_quote, unit, registry):
            # The unit is in the source, away from the number. That it governs this number is the model's reading.
            origin = 'quoted'
            checks.append('unit_read_by_model')
    transformation = None if fixed else dict(source_text=ev_dict['quote'], interpreted_value=value,
                                              interpreted_unit=unit, responsibility='model')
    group = raw.get('measurement_group')
    if group is not None and (not isinstance(group,str) or not group.strip() or len(group)>128):
        raise ValueError('INVALID_MEASUREMENT_GROUP')
    identity = property_identity(raw) if kind in ('literal','interpreted') else {}
    result = dict(concept=identity.get('concept'),semantic_id=identity.get('semantic_id'),measurement_group=group,semantic_transformation=transformation, shared_unit_span=shared, value_provenance='interpreted' if not fixed else 'converted' if origin=='converted' else 'literal',
                  unit_provenance=origin,claim_id=pid,kind=kind,entity=subject,predicate=predicate,value=value,unit=unit,
                  polarity=raw.get('polarity',1),conditions=conditions,scope=scope,
                  revision_mode=presence['side'] if presence else raw.get('revision_mode','source'),evidence=ev_dict,
                  checks_passed=list(dict.fromkeys(checks)),value_fixed_by_source=fixed,
                  semantic_origin='source_procedure' if kind in ('quote','diff_presence') else 'model',
                  grade='A' if fixed and scale is None and origin not in ('inferred','shared','quoted') and not (UNCLEAR | SIGN_READ) & set(checks) else 'E',diff=diff,diff_binding=binding,diff_presence=presence,
                  event=raw.get('event',''),direction=raw.get('direction'),anchor_reference=raw.get('anchor_reference'))
    if scale is not None:
        result['scale'] = scale
    if unit_quote is not None:
        result['unit_quote'] = unit_quote
    if reclassified_by_gate is not None:
        result['model_declared_kind'] = kind
        result['reclassified_by_gate'] = reclassified_by_gate
    if boolean_basis is not None:
        result['boolean_basis'] = boolean_basis
        if isinstance(basis_note, str) and basis_note.strip():
            result['basis_note'] = basis_note.strip()
        if default_rule_id is not None:
            result['default_rule_id'] = default_rule_id.strip()
    return result


def build_premises(raw: Any, context: ContextBundle, task: TaskSpec, profile: Any,
                   producer: Mapping[str,Any]) -> PremiseSet:
    if not isinstance(raw,list) or len(raw)>512:
        raise ContractError('INVALID_PREMISES','premises must be a list of at most 512 entries','premises')
    docs=documents(context);records=[];errors=[];seen=set()
    for p in raw:
        try:
            if not isinstance(p,dict):raise ValueError('INVALID_PREMISE')
            if p.get('claim_id') in seen:raise ValueError('DUPLICATE_PREMISE_ID')
            seen.add(p.get('claim_id'))
            records.append(bind_premise(p,docs,profile.effective_unit_registry()))
        except (ValueError,TypeError,KeyError) as exc:
            findings=getattr(exc,'findings',None) or [dict(code=str(exc),message='',detail=None)]
            codes=[f['code'].split(':')[0] for f in findings]
            guidance=[REPAIR_GUIDANCE[c] for c in dict.fromkeys(codes) if c in REPAIR_GUIDANCE]
            errors.append(problem(str(exc),'; '.join(f['message'] for f in findings if f['message']) or 'Premise source binding rejected',
                                  stage='premises',detected_by='source_binding',repair_owner='premises',
                                  claim_id=p.get('claim_id') if isinstance(p,dict) else None,
                                  findings=findings,
                                  required_change=' '.join(guidance) or 'Repair the cited source reference or premise fields'))
    return PremiseSet.create(dict(proposed=raw,admitted=records,rejected=errors),
                             producer={**producer,'component':'premises','version':'premises-3'},parents=[context,task])
