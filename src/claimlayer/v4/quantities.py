"""Registry-scoped exact comparisons and evidence for measurement availability."""
from decimal import InvalidOperation
from fractions import Fraction

from .precision import display, rational


def scale(source, target, registry):
    """No conversion by spelling similarity, floating tolerance or magnitude alone."""
    a, b = registry.lookup(source), registry.lookup(target)
    if a.dimension != b.dimension:
        raise ValueError('Incompatible measurement dimensions')
    return rational(a.factor) / rational(b.factor)


def exact_quantity(item):
    if item.get('exact_ratio'):
        return rational(Fraction(item['exact_ratio']))
    return rational(item['value'])


def equal_quantities(left, right, registry):
    a, b = left.get('unit'), right.get('unit')
    if (a is None) != (b is None):
        return False
    try:
        multiplier = scale(a, b, registry) if a is not None else 1
        return exact_quantity(left) * multiplier == exact_quantity(right)
    except (ValueError, KeyError, InvalidOperation, OverflowError, ZeroDivisionError):
        return False


def measurement_witness(record, requested, registry):
    """Called after the positive literal and its proposition have been checked."""
    source = record.get('unit')
    evidence = dict(source_id=record['claim_id'], source_value=record['value'],
                    source_unit=source, requested_unit=requested)
    if requested is None:
        return dict(evidence, status='present')
    if record.get('unit_provenance') not in ('explicit','shared'):
        raise ValueError('Requested measurement requires a source-bound unit')
    multiplier = scale(source, requested, registry)
    try:
        converted = rational(rational(record['value']) * multiplier)
    except (InvalidOperation, ValueError) as exc:
        raise ValueError('Expected a numeric source measurement') from exc
    return dict(evidence, status='present_equivalent' if multiplier == 1 else 'present_convertible',
                factor=str(multiplier), exact_ratio=str(converted), value=display(converted),
                unit=registry.lookup(requested).name)
