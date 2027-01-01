"""Bounded rational arithmetic and non-authorizing display precision checks."""
from decimal import Decimal, InvalidOperation, localcontext
from fractions import Fraction
import re


def rational(value):
    """Use the declared decimal representation, never the binary float expansion."""
    if isinstance(value, bool):
        raise ValueError('Boolean quantity')
    if isinstance(value, Fraction):
        result = value
    else:
        d = Decimal(str(value))
        if not d.is_finite() or abs(d.as_tuple().exponent)>1000 or len(d.as_tuple().digits)>1000:
            raise ValueError('Unsupported decimal magnitude')
        result = Fraction(d)
    if max(result.numerator.bit_length(), result.denominator.bit_length()) > 4096:
        raise ValueError('Exact arithmetic capacity exceeded')
    return result


def display(value):
    f = rational(value)
    if f.denominator == 1:
        return f.numerator
    with localcontext() as ctx:
        ctx.prec = 34
        d = Decimal(f.numerator) / Decimal(f.denominator)
    approx = float(d)
    return approx if Decimal(str(approx)) == d else format(d,'f')


def node_value(node):
    """Only derived nodes created by the kernel can supply a rational carry."""
    ratio = node.metadata.get('exact_ratio') if node.kind == 'derivation' else None
    if not ratio:
        return node.value
    value = rational(Fraction(ratio))
    if display(value) != node.value:
        raise ValueError('Inconsistent rational carry')
    return value


def round_half_up(value, places):
    quantum = Fraction(10) ** -places
    magnitude = abs(value) / quantum
    n = (2*magnitude.numerator + magnitude.denominator) // (2*magnitude.denominator)
    return (-n if value < 0 else n) * quantum


TOKEN = re.compile(r'(?<![\w.,+-])[+-]?\d+(?:[.,]\d+)*(?![\w]|[.,]\d)')


def written_as(token, target):
    """Return the token as a plain decimal when one of its two notations equals the declared value.

    The last separator is either the decimal mark or, like all the others, a mark between groups of three.
    The declared value settles which one was meant. The notation is never guessed from the language.
    """
    parts = token.replace(',', '.').split('.')
    marks = [c for c in token if c in ',.']
    grouped = len(parts) > 1 and len(set(marks)) == 1 and all(len(p) == 3 for p in parts[1:])
    decimal = len(parts) == 2 or (len(parts) > 2 and marks[-1] not in marks[:-1] and len(set(marks[:-1])) == 1
                                  and all(len(p) == 3 for p in parts[1:-1]))
    readings = [token] if len(parts) == 1 else []
    if grouped:
        readings.append(''.join(parts))
    if decimal:
        readings.append(''.join(parts[:-1]) + '.' + parts[-1])
    return next((r for r in readings if rational(r) == target), None)


def power_of_ten(value):
    """The exponent of an exact power of ten, or None."""
    try:
        f = rational(value)
    except (ValueError, InvalidOperation, TypeError):
        return None
    if f <= 0:
        return None
    n = Decimal(f.numerator).normalize().as_tuple()
    d = Decimal(f.denominator).normalize().as_tuple()
    return n.exponent - d.exponent if n.digits == d.digits == (1,) else None


def declared_scale(factor, quote, text):
    """Check a multiplier that the model declares, such as a table given in thousands.

    Gate checks that it is a power of ten and that the quote is in the text. That the words of the quote mean this
    multiplier, and that they govern this number, is the model's reading. Gate has no list of scale words here.
    """
    if (factor is None) != (quote is None):
        raise ValueError('INCOMPLETE_SCALE')
    if factor is None:
        return None
    exponent = power_of_ten(factor)
    if exponent is None or exponent < 1:
        raise ValueError('INVALID_SCALE_FACTOR')
    if not isinstance(quote, str) or not quote.strip() or quote not in text:
        raise ValueError('SCALE_QUOTE_NOT_FOUND')
    return 10 ** exponent


def is_written(text, value):
    """Whether the text contains this number in digits, with either notation and any sign."""
    target = abs(rational(value))
    for m in TOKEN.finditer(text):
        try:
            if written_as(m.group().lstrip('+-'), target) is not None:
                return True
        except (ValueError, InvalidOperation):
            continue
    return False


def enclosures(text, value):
    """For each place where the text writes this number, whether parentheses enclose it and nothing else."""
    target, found = abs(rational(value)), []
    for m in TOKEN.finditer(text):
        try:
            if written_as(m.group().lstrip('+-'), target) is None:
                continue
        except (ValueError, InvalidOperation):
            continue
        before, after = '', ''
        for c in reversed(text[:m.start()]):
            if c.isalnum() or c in '()':
                before = c
                break
        for c in text[m.end():]:
            if c.isalnum() or c in '()':
                after = c
                break
        found.append(before == '(' and after == ')')
    return found


def resolution(text, value):
    """Return a display quantum only for an unambiguous original decimal token."""
    try:
        target = rational(value)
        tokens = [w for w in (written_as(m.group(), target) for m in TOKEN.finditer(text)) if w is not None]
    except (ValueError, InvalidOperation):
        return None
    if len(tokens)!=1:
        return None
    return Fraction(10) ** Decimal(tokens[0]).as_tuple().exponent


def scaled_resolution(text, value):
    """The display step when the text writes the value with a scale: 382.67 million has a step of 0.01 million."""
    steps = set()
    for m in TOKEN.finditer(text):
        parts = m.group().lstrip('+-').replace(',', '.').split('.')
        for reading in {''.join(parts), '.'.join((''.join(parts[:-1]), parts[-1])) if len(parts) > 1 else parts[0]}:
            written = rational(reading)
            exponent = power_of_ten(abs(rational(value)) / written) if written else None
            if exponent is not None and exponent > 0:
                steps.add(Fraction(10) ** (Decimal(reading).as_tuple().exponent + exponent))
    return steps.pop() if len(steps) == 1 else None


def compare_display(value, asserted, original):
    """Half-away-from-zero is a diagnostic hypothesis, never an equality policy."""
    step = resolution(original, asserted) or scaled_resolution(original, asserted)
    if not step:
        return {'relation':'precision_unavailable'}
    x, y = rational(value), rational(asserted)
    rounded = round_half_up(x/step, 0) * step
    relation = 'equal' if x==y else 'compatible_if_rounded' if rounded==y else 'different'
    return dict(relation=relation, quantum=str(step), mode='nearest_ties_away_from_zero',
                rounded=display(rounded), difference=str(x-y))


def interval(value, quantum, factor):
    """Bounds and endpoint closure for a displayed reading, in a shared unit."""
    center = rational(value)*rational(factor)
    half = quantum*rational(factor)/2
    return center-half, center+half, center>0, center<0


def overlap(a,b):
    if a[1]==b[0]:
        return a[3] and b[2]
    if b[1]==a[0]:
        return b[3] and a[2]
    return max(a[0],b[0]) < min(a[1],b[1])


def measurement_groups(records, registry):
    """The model declares co-reference. Only independently bound literal readings qualify."""
    from .premise_grounding import _quantity_spans
    from .semantic_identity import same_property
    groups = {}
    for rec in records.values():
        group = rec.get('measurement_group')
        if group:
            groups.setdefault(group,[]).append(rec)
    reports = []
    for group, members in groups.items():
        report = dict(group=group, relation='unresolved', readings=[])
        reports.append(report)
        if len(members)<2:
            continue
        first = members[0]
        bounds = []
        centers = []
        try:
            for rec in members:
                if (rec['kind']!='literal' or rec['unit_provenance']!='explicit'
                        or rec['polarity']!=1 or not rec['value_fixed_by_source']
                        or not same_property(first,rec)
                        or any(first[k]!=rec[k] for k in ('entity','event','scope','conditions','revision_mode'))):
                    break
                unit = registry.lookup(rec['unit'])
                if unit.dimension != registry.lookup(first['unit']).dimension:
                    break
                quote = rec['evidence']['quote']
                factor = rational(unit.factor)
                center = rational(rec['value'])*factor
                spans = [quote[a:b] for val,_,(a,b),name,_ in _quantity_spans(quote,registry)
                         if name==unit.name and rational(val)==center]
                step = resolution(spans[0],rec['value']) if len(spans)==1 else None
                if not step:
                    break
                bound = interval(rec['value'],step,factor)
                bounds.append(bound)
                centers.append(center)
                report['readings'].append(dict(claim_id=rec['claim_id'],quantum=str(step),
                    base_unit=registry.base(unit.dimension),base_interval=list(map(str,bound[:2])),
                    closed=list(bound[2:])))
            if len(bounds)==len(members):
                report['relation'] = ('equal' if len(set(centers))==1 else
                    'compatible_if_rounded' if all(overlap(a,b) for i,a in enumerate(bounds)
                                                   for b in bounds[i+1:]) else 'inconsistent')
        except (ValueError,TypeError,ArithmeticError):
            continue
    return reports
