"""Layer 3: semantic premises with independently checkable source binding."""
from __future__ import annotations
from dataclasses import asdict
from typing import Any, Mapping
from ..semantic.models import EvidenceRef, SourceDocument
from .contracts import ContextBundle, TaskSpec, PremiseSet, ContractError, problem
from .context import documents
from .diff_evidence import parse_unified_diff, verify_diff_presence, diff_premise_metadata, find_revision_pair
from .premise_grounding import verify_premise_grounding
from .reconstruction import premise_fidelity


class PremiseBindingError(ValueError):
    """Source-binding rejection that keeps each finding's code, message and detail for repair."""
    def __init__(self, findings):
        self.findings=[dict(code=str(f.get('code')),message=str(f.get('message') or ''),detail=f.get('detail')) for f in findings]
        super().__init__(';'.join(f['code'] for f in self.findings))


# Actionable repair guidance per finding code (layer 3 -> layer 4 feedback). Generic text loses the
# reason and made repairs repeat the same defect in the 23-nov run.
REPAIR_GUIDANCE={
    'DIRECTION_SIGN_MISMATCH':'Offsets toward the past (before, earlier, ago, antes, hace) must be NEGATIVE numbers with direction="before"; toward the future POSITIVE with direction="after".',
    'EVENT_VALUE_MISMATCH':'event must be words that literally appear in the cited clause, in the source language (do not translate, do not use the attribute name); widen the cited span to the whole clause if needed.',
    'ENTITY_NOT_IN_EVIDENCE':'entity must be words that literally appear in the cited span.',
    'ENTITY_VALUE_CLAUSE_MISMATCH':'entity must name the subject of the cited value clause (or its own section heading / cited document_id), never an entity or document name from another clause.',
    'VALUE_NOT_IN_EVIDENCE':'A literal premise value must appear verbatim in the cited span. Never copy a derived or claimed target value into a literal premise; instead extract the atomic values actually written in the source (e.g. anchor weekday/date + signed offset, or source numbers) and compute the target with a catalog operation (weekday_shift, date_offset, add, sub). For compound measurements (e.g. "5 ft 10 in"), extract each written component separately (or an explicitly written equivalent) and combine them in plan steps — never place a mentally pre-converted total in a literal premise. If the source uses a non-verbatim synonym (e.g. \'woman\' vs \'female\'), either use the exact source wording or set kind=\'interpreted\'. Use kind=interpreted only for an uncomputable model reading.',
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
}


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


def bind_premise(raw: Mapping[str,Any], docs: Mapping[str,SourceDocument], registry: Any) -> dict[str,Any]:
    """Pure source checks. Values interpreted by the model remain explicitly unverified."""
    pid=str(raw.get('claim_id') or '')
    if not pid:raise ValueError('MISSING_PREMISE_ID')
    doc=docs.get(str(raw.get('document_id') or ''))
    if doc is None:raise ValueError('SOURCE_DOCUMENT_NOT_FOUND')
    ref=_reference(raw,doc)
    kind=raw.get('kind','literal')
    if kind not in ('literal','interpreted','quote','diff_presence'):
        raise ValueError('UNKNOWN_PREMISE_KIND')
    dmap=parse_unified_diff(doc.text)
    diff=None;presence=None;binding=None;checks=['source_document_and_revision','verbatim_span_bound']
    if dmap is not None:
        binding=dmap.binding_for_span(ref.start,ref.end)
        if binding.get('document_lines'):
            diff=diff_premise_metadata(dmap,doc.document_id,*binding['document_lines'])
    subject=str(raw.get('entity') or raw.get('subject') or '')
    predicate=str(raw.get('predicate') or '')
    value=raw.get('value');unit=raw.get('unit');fixed=False
    if kind=='diff_presence':
        defects,presence=verify_diff_presence(raw,doc.text,dmap,find_revision_pair(d.text for d in docs.values()))
        if defects:raise PremiseBindingError(defects)
        subject=presence['file'];predicate='text_present';value=True;unit=None;fixed=True
        checks.append('diff_presence_verified')
    elif kind=='quote':
        subject=next(iter(dmap.files()),doc.document_id) if dmap is not None else doc.document_id
        predicate='text_span';value=ref.quote;unit=None;fixed=True
    elif kind=='literal':
        gr=verify_premise_grounding({**raw,'quote':ref.quote,'revision':doc.revision},docs,unit_registry=registry,diff_files=(binding.get('files') if isinstance(binding,Mapping) else None))
        if not gr.grounded:raise PremiseBindingError([dict(code=d.code,message=d.message,detail=d.detail) for d in gr.defects])
        value,unit=gr.normalized_value,gr.normalized_unit
        checks.extend(gr.checks_passed)
        fixed=premise_fidelity(value)=='literal'
    if not subject or not predicate:raise ValueError('MISSING_PREMISE_SUBJECT_OR_PREDICATE')
    if unit is not None:registry.lookup(str(unit))
    conditions=raw.get('conditions',[]);scope=raw.get('scope',{})
    if not isinstance(conditions,list) or not isinstance(scope,dict):raise ValueError('INVALID_PREMISE_SCOPE_OR_CONDITIONS')
    if kind in ('diff_presence','quote'):
        # The model cannot attach behavioral conditions to a mechanical span fact.
        conditions=[];scope={}
    if type(raw.get('polarity',1)) is not int or raw.get('polarity',1) not in (1,-1):raise ValueError('INVALID_PREMISE_POLARITY')
    return dict(claim_id=pid,kind=kind,entity=subject,predicate=predicate,value=value,unit=unit,
                polarity=raw.get('polarity',1),conditions=conditions,scope=scope,
                revision_mode=presence['side'] if presence else raw.get('revision_mode','source'),evidence=asdict(ref),
                checks_passed=list(dict.fromkeys(checks)),value_fixed_by_source=fixed,
                semantic_origin='source_procedure' if kind in ('quote','diff_presence') else 'model',
                grade='A' if fixed else 'E',diff=diff,diff_binding=binding,diff_presence=presence,
                event=raw.get('event',''),direction=raw.get('direction'),anchor_reference=raw.get('anchor_reference'))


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
                             producer={**producer,'component':'premises','version':'premises-2'},parents=[context,task])
