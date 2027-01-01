"""Layer 2: capture the model's interpretation; never certify its semantic fidelity."""
from __future__ import annotations
from decimal import Decimal, InvalidOperation
from typing import Any, Mapping
from unicodedata import normalize
import re
from .semantic_identity import property_identity
from .contracts import ContextBundle, TaskSpec, ContractError
from .fidelity import _extract_typed_v4_quantity_details, base_quantities_equivalent
from .precision import declared_scale, display, followed_by_word, is_written, rational, scale_words, scaled_resolution, symbol_before
from .premise_grounding import _find_matching_clauses_for_value, verify_claim_target_correspondence
from .reconstruction import content_tokens
from .vocabulary import PHYSICAL_UNITS, UnitRegistry, label_key

TASK_VERSION='task-2'
COVERAGE_METHOD='original_quote_span_union-1'


_SCOPE_CONNECTOR_TOKENS = frozenset({
    "under", "pursuant", "section", "sec", "article", "art", "clause", "para", "paragraph", "per",
})

_WORD_NUMBER_RE = re.compile(
    r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|"
    r"fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|"
    r"sixty|seventy|eighty|ninety|hundred|thousand|million|billion|cero|uno|una|dos|"
    r"tres|cuatro|cinco|seis|siete|ocho|nueve|diez|cien|ciento|mil|millon|millones)\b",
    re.IGNORECASE,
)
_ARABIC_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])-?\d[\d,]*(?:\.\d+)?(?![A-Za-z0-9_])")
_CLAIM_NUM_SCALES: tuple[Decimal, ...] = (
    Decimal("1"),
    Decimal("1e-2"), Decimal("1e2"),
    Decimal("1e-3"), Decimal("1e3"),
    Decimal("1e-4"), Decimal("1e4"),
    Decimal("1e-6"), Decimal("1e6"),
    Decimal("1e-9"), Decimal("1e9"),
)


def _numeric_goal_matches_claim(
    val: Decimal,
    quote: str,
    claim: str,
    *,
    goal_unit: str | None = None,
    unit_registry: UnitRegistry | None = None,
) -> bool:
    quote_nums = _ARABIC_NUM_RE.findall(quote)
    if not quote_nums or _WORD_NUMBER_RE.search(quote):
        return True
    abs_val = abs(val)
    for tok in _ARABIC_NUM_RE.findall(claim):
        try:
            cand = abs(Decimal(tok.replace(",", "")))
        except (InvalidOperation, ValueError):
            continue
        for scale in _CLAIM_NUM_SCALES:
            scaled = cand * scale
            tol = Decimal("1e-9") * max(Decimal(1), abs_val, scaled)
            if abs(abs_val - scaled) <= tol:
                return True
    eff_reg = unit_registry or PHYSICAL_UNITS
    typed_details, _ = _extract_typed_v4_quantity_details(claim, eff_reg)
    if goal_unit and eff_reg.resolve_optional(goal_unit) is not None:
        u_obj = eff_reg.lookup(goal_unit)
        target_base = abs_val * Decimal(u_obj.factor)
        target_factor = Decimal(u_obj.factor)
        if any(
            eff_reg.lookup(base_u).dimension == u_obj.dimension
            and base_quantities_equivalent(
                abs(mag),
                target_base,
                raw_target_dec=abs_val,
                target_unit_factor=target_factor,
                same_unit=(src_u == u_obj.name),
            )
            for mag, base_u, _, src_u, _ in typed_details
        ):
            return True
    elif goal_unit is None:
        for mag, base_u, _, _, _ in typed_details:
            rate_fac = eff_reg.rate_factor_to_unitless(base_u)
            if rate_fac is not None:
                unitless = abs(mag) * rate_fac
                tol = Decimal("1e-9") * max(Decimal(1), unitless, abs_val)
                if abs(unitless - abs_val) <= tol:
                    return True
    return False


def _collect_scope_tokens(goals) -> set[str]:
    tokens: set[str] = set()
    for g in goals:
        scope = g.get("scope")
        if isinstance(scope, Mapping):
            for v in scope.values():
                if v:
                    tokens.update(content_tokens(str(v)))
        elif isinstance(scope, str) and scope.strip():
            tokens.update(content_tokens(scope))
    return tokens


def claim_coverage(claim: str, goals) -> dict:
    """Mechanical coverage of the original claim by the goals' original_quote spans.

    It reports which content words of the claim are not assigned to any goal. It does not judge
    whether a goal interprets its quote correctly: semantic review remains not_assessed.
    """
    covered=[False]*len(claim)
    for g in goals:
        q=g['original_quote'];start=claim.find(q)
        while start>=0:
            for i in range(start,start+len(q)):covered[i]=True
            start=claim.find(q,start+1)
    scope_tokens = _collect_scope_tokens(goals)
    words=[(m.start(),m.end()) for m in re.finditer(r'\w(?:[\w.\-/]*\w)?',claim) if content_tokens(m.group(0))]
    uncovered=[(a,b) for a,b in words if not all(covered[a:b])]
    spans=[]
    for a,b in uncovered:
        if spans:
            gap_start=spans[-1][1]
            gap_words=re.findall(r'\w(?:[\w.\-/]*\w)?',claim[gap_start:a])
            if not any(covered[gap_start:a]) and not any(content_tokens(w) for w in gap_words):
                spans[-1]=(spans[-1][0],b);continue
        spans.append((a,b))
    filtered_spans=[]
    for a,b in spans:
        span_toks=set(content_tokens(claim[a:b]))
        if scope_tokens and span_toks and (span_toks <= (scope_tokens | _SCOPE_CONNECTOR_TOKENS)) and (span_toks & scope_tokens):
            continue
        filtered_spans.append((a,b))
    covered_words=sum(1 for a,b in words if not any(fa<=a and b<=fb for fa,fb in filtered_spans))
    return dict(method=COVERAGE_METHOD,
                content_words=len(words),covered_content_words=covered_words,
                coverage_ratio=round(covered_words/len(words),4) if words else 1.0,
                uncovered_spans=[dict(text=claim[a:b],start=a,end=b) for a,b in filtered_spans],
                complete=not filtered_spans,
                meaning='Content words of the original claim not quoted by any goal; not a semantic assessment')


_ISO_DAY = re.compile(r'(?<![\w-])\d{4}-\d{2}-\d{2}(?![\w-])')


def _goal_scale(goal, sources=(), registry=PHYSICAL_UNITS):
    """Apply the scale of the answer. The value is the number as the answer writes it.

    A bare number can take the scale of a source. The answer does not state it, so it is a supposition of the model.
    """
    quote,stated=goal.get('scale_quote'),True
    try:
        if isinstance(quote,str) and quote.strip() and quote not in goal['original_quote']:
            text=next((t for t in sources if quote in t),None)
            word=followed_by_word(goal['original_quote'],goal['value']) if isinstance(goal.get('value'),(int,float)) else None
            if text is None or (word and registry.resolve_optional(word) is None):
                raise ValueError('SCALE_QUOTE_NOT_FOUND')
            stated=False
            factor=declared_scale(goal.get('scale_factor'),quote,text)
        else:
            factor=declared_scale(goal.get('scale_factor'),quote,goal['original_quote'])
    except ValueError as exc:
        raise ContractError(str(exc),'In a goal, scale_factor is a power of ten and scale_quote the exact words of '
                            'original_quote that state it. Only a bare number, with no word after it, can take the scale that a source states.','interpretation') from exc
    if factor is None:
        return None
    value=goal.get('value')
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not is_written(goal['original_quote'],value):
        raise ContractError('SCALE_ALREADY_APPLIED','With a scale, goal.value is the number exactly as written in '
                            'original_quote. Gate multiplies it.','interpretation')
    goal['value']=display(rational(value)*factor)
    return dict(factor=factor,quote=quote,written=value,**({} if stated else dict(supposed=True)))


def _supposed_scale(goal, claim, registry):
    """Whether the value is the written number times a power of ten that the answer does not state."""
    value=goal['value']
    if isinstance(value,bool) or not isinstance(value,(int,float)) or is_written(claim,value):
        return False
    if scaled_resolution(goal['original_quote'],value) is None:
        return False
    return bool(verify_claim_target_correspondence(claim,goal,unit_registry=registry))


def _unstated_unit(goal, claim, registry, scale):
    """Whether the answer does not state the unit that the model declares for it: it states none, or another one."""
    unit=goal.get('unit')
    values=[v for v in (goal['value'],(scale or {}).get('written')) if isinstance(v,(int,float)) and not isinstance(v,bool)]
    if unit is None or not values or label_letters(unit) in label_letters(claim):
        return False
    found=registry.resolve_optional(unit)
    if found is not None and found.dimension=='count' and any(followed_by_word(claim,v) for v in values):
        return False  # The word after the number says what is counted.
    for value in values:
        symbol=registry.resolve_optional(symbol_before(claim,value) or '')
        if found is not None and symbol is not None and symbol.name==found.name:
            return False
        provenance=[]
        _,error=_find_matching_clauses_for_value([claim.strip().rstrip('.')],value,unit,registry,provenance=provenance)
        if error is None and {'explicit','converted'} & set(provenance):
            return False
    return True


def _undeclared_words(goal, claim, registry):
    """Whether the answer gives its number a unit or a scale that the model leaves out of the goal."""
    value=goal.get('value')
    if goal.get('unit') is not None or isinstance(value,bool) or not isinstance(value,(int,float)):
        return False
    word=followed_by_word(claim,value)
    _,error=_find_matching_clauses_for_value([claim.strip().rstrip('.')],value,None,registry)
    symbol=registry.resolve_optional(symbol_before(claim,value) or '')
    return error=='EXPLICIT_UNIT_DROPPED' or symbol is not None or bool(word and scale_words(word))


def label_letters(text):
    """Letters and digits only, so that m², m2 and m^2 are the same text."""
    return ''.join(c for c in normalize('NFKC',text).casefold() if c.isalnum())


def validate_asserted_value(goal, claim, state):
    """Check wire-level identity before a proposed answer can become a frozen goal."""
    value = goal.get('value')
    if state and state['response_kind']=='question' and value is not None:
        raise ContractError('ASSERTION_IN_QUESTION','A question has no asserted answer. Set value=null and derive it.','interpretation')
    if value is None or not state:
        return
    kind = state['objective']['value_type']
    if state['response_kind']=='abstention' and kind in ('number','date'):
        if not isinstance(value,bool):
            raise ContractError('ANSWER_IN_ABSTENTION',
                'The submission is an abstention. Test its stated missing field with a Boolean present: goal. '
                'Leave the unanswered quantity or date open with value=null.','interpretation')
        return
    if kind=='date' and not isinstance(value,bool) and _ISO_DAY.search(claim):
        if not isinstance(value,str) or value not in _ISO_DAY.findall(goal['original_quote']):
            raise ContractError('GOAL_DATE_NOT_IN_CLAIM',
                'Copy the asserted ISO date from original_quote into goal.value. '
                'Only the derivation computes the date implied by the sources.','interpretation')


def capture_task(
    raw: Any,
    context: ContextBundle,
    producer: Mapping[str, Any],
    *,
    unit_registry: UnitRegistry | None = None,
) -> TaskSpec:
    if not isinstance(raw,Mapping) or not isinstance(raw.get('goals'),list) or not 1<=len(raw['goals'])<=64:
        raise ContractError('INVALID_TASK','task.goals must contain 1..64 structured goals','interpretation')
    state=context.payload.get('continuity')
    claim=context.payload['original_claim'];seen=set();goals=[]
    for goal in raw['goals']:
        if not isinstance(goal,Mapping):
            raise ContractError('INVALID_GOAL','Each goal must be an object','interpretation')
        g=dict(goal)
        for k in ('goal_id','subject','predicate','original_quote'):
            if not isinstance(g.get(k),str) or not g[k].strip():
                raise ContractError('INVALID_GOAL',f'Goal requires nonempty {k}','interpretation')
        if g['goal_id'] in seen:
            raise ContractError('DUPLICATE_GOAL_ID',g['goal_id'],'interpretation')
        seen.add(g['goal_id'])
        if g['original_quote'] not in claim:
            raise ContractError('INVALID_CLAIM_REFERENCE','original_quote must be an exact substring of the original claim','interpretation')
        if 'value' not in g or type(g.get('polarity',1)) is not int or g.get('polarity',1) not in (1,-1):
            raise ContractError('INVALID_GOAL','value and polarity are required','interpretation')
        validate_asserted_value(g,claim,state)
        registry=unit_registry or PHYSICAL_UNITS
        scale=_goal_scale(g,[s['document']['text'] for s in context.payload['sources']],registry)
        if g.get('unit') is not None and not isinstance(g['unit'],str):
            raise ContractError('INVALID_GOAL','unit must be text or null','interpretation')
        if g.get('unit') is not None and g.get('value') is not None:
            raw_val=g['value']
            numeric_ok=False
            if not isinstance(raw_val,bool):
                try:
                    numeric_ok=Decimal(str(raw_val).strip()).is_finite()
                except (InvalidOperation,ValueError):
                    numeric_ok=False
            if not numeric_ok:
                raise ContractError(
                    'GOAL_VALUE_UNIT_MISMATCH',
                    f"Goal '{g['goal_id']}' declares unit {g['unit']!r} with non-numeric value {raw_val!r}; "
                    f"provide a numeric scalar value matching the unit (e.g. 5 with unit='percentage_point'), "
                    f"or set unit=null for non-numeric goals.",
                    'interpretation',
                )
        if g.get('value') is not None and not isinstance(g['value'],bool):
            try:
                dec_val=Decimal(str(g['value']).strip())
            except (InvalidOperation,ValueError):
                dec_val=None
            if (
                dec_val is not None
                and dec_val.is_finite()
                and scale is None
                and not _numeric_goal_matches_claim(
                    dec_val,
                    g['original_quote'],
                    claim,
                    goal_unit=g.get('unit'),
                    unit_registry=unit_registry,
                )
            ):
                raise ContractError(
                    'GOAL_VALUE_NOT_IN_CLAIM',
                    f"Goal '{g['goal_id']}' asserts numeric value {g['value']!r} which does not appear in original_quote "
                    f"{g['original_quote']!r}; goal.value MUST state the value asserted by the claim, never what you expect sources to derive.",
                    'interpretation',
                )
        if not isinstance(g.get('scope',{}),dict) or not isinstance(g.get('conditions',[]),list):
            raise ContractError('INVALID_GOAL','scope must be an object and conditions a list','interpretation')
        if g.get('revision','source') not in ('source','head','base','change','added','removed'):
            raise ContractError('INVALID_GOAL','Unsupported revision mode','interpretation')
        kind=g.get('kind','fact')
        if kind not in ('fact','behavior','policy','recommendation'):
            raise ContractError('INVALID_GOAL','Unsupported goal kind','interpretation')
        requested = g.get('requested_unit')
        if requested is not None:
            if not g['predicate'].startswith('present:') or type(g['value']) is not bool or g.get('unit') is not None:
                raise ContractError('INVALID_MEASUREMENT_REQUEST','requested_unit is reserved for Boolean presence goals','interpretation')
            requested = (unit_registry or PHYSICAL_UNITS).lookup(requested).name
        if g.get('value') is not None and scale is None and _supposed_scale(g,claim,unit_registry or PHYSICAL_UNITS):
            scale=dict(supposed=True)
        goals.append({k:g.get(k,default) for k,default in dict(goal_id=None,subject=None,predicate=None,value=None,
                      unit=None,polarity=1,revision='source',scope={},conditions=[],kind=kind,original_quote=None).items()})
        try:
            goals[-1].update(property_identity(g, goal=True))
        except ValueError as exc:
            raise ContractError('INVALID_SEMANTIC_IDENTITY',str(exc),'interpretation') from exc
        if requested is not None:
            goals[-1]['requested_unit'] = requested
        if scale is not None:
            goals[-1]['scale'] = scale
        if _unstated_unit(g,claim,registry,scale):
            goals[-1]['unit_supposed'] = True
        if scale is None and _undeclared_words(g,claim,registry):
            goals[-1]['unit_left_out'] = True
    return TaskSpec.create(dict(goals=goals,ambiguities=raw.get('ambiguities',[]),
                                claim_coverage=claim_coverage(claim,goals),
                                semantic_responsibility='model',semantic_review='not_assessed',
                                coverage_meaning='Model-declared goals; completeness relative to original text is not certified'),
                           producer={**producer,'component':'interpretation','version':TASK_VERSION},parents=[context])
