"""Scoped property identity, separate from a value, a mention and a proof node."""
import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any
from unicodedata import normalize

from ..semantic.models import canonical, digest
from .precision import rational
from .quantities import equal_quantities, quantity_key
from .vocabulary import STANDARD_UNITS, label_key, normalize_date

VERSION = 'scoped-property-2'


def _to_decimal_safe(val: Any) -> Decimal | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        d = Decimal(str(val).strip())
        return d if d.is_finite() else None
    except (InvalidOperation, ValueError):
        return None

def _value_kind(val: Any) -> str:
    from .operations import normalize_weekday
    if isinstance(val, bool):
        return "boolean"
    if isinstance(val, str) and normalize_weekday(val) is not None:
        return "weekday"
    if _to_decimal_safe(val) is not None:
        return "number"
    if isinstance(val, str):
        try:
            normalize_date(val)
            return "date"
        except ValueError:
            return "text"
    return "structured" if val is not None else "null"

def value_key(value):
    """Typed key for comparison, never a replacement for the source spelling."""
    if type(value) in (float, int, Decimal, Fraction):
        return ('number', str(rational(value)))
    if isinstance(value, str):
        from .operations import normalize_weekday
        day = normalize_weekday(value)
        if day:
            return ('weekday', day[0])
        try:
            date = normalize_date(value)
        except ValueError:
            # Preserve signs, punctuation and code separators in observed values.
            return ('text', ' '.join(normalize('NFC',value).casefold().split()))
        fraction = re.search(r'\.(\d+)', value)
        return ('date', date, fraction[1].rstrip('0') if fraction else '')
    return ('literal', canonical(value))


def same_value(left, right, registry=STANDARD_UNITS):
    """One exact comparison for verified assertions, continuity and publication."""
    a, b = left.get('value'), right.get('value')
    kind = _value_kind(a)
    if kind == 'null' or kind != _value_kind(b):
        return False
    if kind == 'number':
        return equal_quantities(left, right, registry)
    return left.get('unit') == right.get('unit') and value_key(a) == value_key(b)


def guard_signature(guard, registry=None):
    """Canonical threshold, including its type, comparator and measurement dimension."""
    value, unit = guard['value'], guard['unit']
    if registry is not None and unit and type(value) in (float,int):
        dimension, base = quantity_key(guard,registry)
        return (guard['operator'], value_key(base), dimension)
    return (guard['operator'], value_key(value), unit)


def obligation_key(kind, item):
    if kind == 'applicability' and isinstance(item,dict) and {'value','operator','unit'} <= item.keys():
        other = {k:v for k,v in item.items() if k not in ('operator','unit','value')}
        item = (other,guard_signature(item))
    return canonical(item)


def property_identity(item, *, goal=False):
    """The model declares co-reference. Gate supplies a deterministic scoped key."""
    if 'semantic_id' in item:
        raise ValueError('Gate assigns semantic_id. Supply concept only.')
    concept = item.get('concept')
    if concept is None:
        return {}
    if (not isinstance(concept, str) or not concept.strip() or len(concept)>128
            or concept.strip().startswith('present:')):
        raise ValueError('Expected a nonempty concept without the presence operator')
    entity = item.get('subject') if goal else item.get('entity') or item.get('subject')
    if not isinstance(entity, str) or not entity.strip():
        raise ValueError('A concept requires an explicit entity or goal subject')
    event = item.get('event')
    if event is not None and not isinstance(event, str):
        raise ValueError('Expected a text event or null')
    revision = item.get('revision' if goal else 'revision_mode', 'source')
    concept = label_key(normalize('NFC',concept)).strip()
    if not concept or concept.startswith(('present:', '@')):
        raise ValueError('Resolve the concept before assigning an identity')
    identity = dict(version=VERSION, entity=entity, concept=concept, event=event or '',
                    revision=revision, scope=item.get('scope', {}), conditions=item.get('conditions', []),
                    direction=item.get('direction'), anchor_reference=item.get('anchor_reference'))
    return dict(concept=identity['concept'], event=identity['event'], semantic_id=digest(identity))


def same_property(a, b):
    return bool(a.get('semantic_id')) and a['semantic_id']==b.get('semantic_id')


def same_field(a, b):
    """An explicit identity on either side requires a matching identity on both."""
    if a.get('semantic_id') or b.get('semantic_id'):
        return same_property(a, b)
    return bool(a.get('predicate')) and a['predicate'] == b.get('predicate')


def same_role(a, b):
    return str(a.get('predicate','')).startswith('present:') == str(b.get('predicate','')).startswith('present:')


def check_observation(goal, fact):
    if (goal.get('semantic_id') or fact.get('semantic_id')) and not same_property(goal, fact):
        raise ValueError('Source and goal must identify the same scoped concept and event')


def presence_step(witness, goal, facts):
    """Lower an explicit reference. Never pick an observation based on its unit."""
    if (not isinstance(witness,str) or witness not in facts
            or not str(goal.get('predicate','')).startswith('present:')
            or not goal.get('concept') or facts[witness].get('kind')!='literal'):
        raise ValueError('witness needs a present: goal with concept and a named literal')
    check_observation(property_identity(goal, goal=True), property_identity(facts[witness]))
    name = next(f'check_presence_{n}' for n in range(len(facts)+1)
                if f'check_presence_{n}' not in facts)
    return name, dict(operation='is_present',args=[witness])
