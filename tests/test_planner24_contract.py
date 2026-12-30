"""Representation, arithmetic and display contracts only. No product evaluation."""
from fractions import Fraction
from decimal import Decimal
import pytest
from claimlayer.v4.precision import rational, display, compare_display, interval, overlap, round_half_up
from claimlayer.v4.intermediate import formula_tree
from claimlayer.v4.contracts import ContractError
from claimlayer.v4.plan_synthesis import build_named_schema


def test_repeating_rational_carry():
    f=rational('11.1')/7
    assert (f+3)*7==rational('32.1')
    assert (f*7).denominator!=1
    assert Fraction(str(f))==f
    assert isinstance(display(f),str)


@pytest.mark.parametrize('bad',[True,'1e99999','NaN','Infinity'])
def test_numeric_bounds(bad):
    with pytest.raises(ValueError):
        rational(bad)


@pytest.mark.parametrize('n,digits,want',[('2.25',1,'2.3'),('-2.25',1,'-2.3'),('150',-2,'200')])
def test_half_away(n,digits,want):
    assert round_half_up(rational(n),digits)==rational(want)


def test_precision_retains_zeroes():
    assert compare_display(Fraction(1234,1000),1.2,'x = 1.2 m')['relation']=='compatible_if_rounded'
    assert compare_display(Fraction(1234,1000),1.2,'x = 1.20 m')['relation']=='different'
    assert compare_display(Fraction(1),1,'1 or 1.00')['relation']=='precision_unavailable'


def test_mixed_unit_intervals():
    a=interval(1, Fraction(1,10),1)
    assert overlap(a,interval(104,1,Decimal('0.01')))
    assert not overlap(a,interval('1.1',Fraction(1,10),1))
    assert not overlap(interval(0,1,1),interval(-1,1,1))


def test_decimal_token_precision():
    with pytest.raises(ContractError):
        formula_tree('x * 0.123456789012345678901')


def test_named_precision_schema():
    for item in build_named_schema([],[])['properties']['facts']['items']['anyOf']:
        assert 'measurement_group' in item['required']


def test_rounding_is_recognized_in_every_decimal_notation():
    exact = Fraction('22.4256')
    for text in ('es de 22,43 euros.', 'is 22.43 EUR.'):
        assert compare_display(exact, 22.43, text)['relation'] == 'compatible_if_rounded'
    for text in ('1.234,57 euros', '1,234.57 USD', '1234,57 euros'):
        assert compare_display(Fraction('1234.5678'), 1234.57, text)['relation'] == 'compatible_if_rounded'
    assert compare_display(Fraction('23.4'), 22.43, 'es de 22,43 euros')['relation'] == 'different'
    # The declared value settles whether a mark separates decimals or groups of three.
    assert compare_display(Fraction('1234.4'), 1234, '1.234 euros')['quantum'] == '1'
    assert compare_display(Fraction('1.2341'), 1.234, '1,234 kg')['quantum'] == '1/1000'
    assert compare_display(Fraction(22), 22.43, '22,43 o 22.43')['relation'] == 'precision_unavailable'
    assert compare_display(Fraction(1), 1234.5, '1.23.4,5')['relation'] == 'precision_unavailable'
