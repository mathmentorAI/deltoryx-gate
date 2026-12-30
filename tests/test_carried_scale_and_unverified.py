"""Scale comes from the unit a value carries, and assumed data never reads as supported."""
from fractions import Fraction
from itertools import product
from types import SimpleNamespace

import pytest

from claimlayer.v4.equivalence import _norm_unit, normalize
from claimlayer.v4.quantities import carried_scale, dim_signature
from claimlayer.v4.reconstruction import ProposedOperation, _make_executor
from claimlayer.v4._formal_utils import resolve_unit_profile

REG = resolve_unit_profile("auto", "x", ["x"])[1]


def run(expr, values, unit):
    op = ProposedOperation(name="f", description="", inputs=tuple(values), expression=expr,
                           output_type="any", output_unit=unit, grade="C")
    nodes = [SimpleNamespace(value=v, unit=u, kind="evidence", metadata={}, claim_id=k)
             for k, (v, u) in values.items()]
    return _make_executor(op)(nodes, {}, SimpleNamespace(effective_unit_registry=lambda: REG))


def node(op, *args):
    return {"op": op, "args": list(args)}


def inp(name):
    return {"input": name}


def rate(value):
    return {"const": value, "unit": "1/min"}


@pytest.mark.parametrize("order", ["product_first", "ratio_first", "division_first"])
def test_equivalent_writings_give_the_same_corrected_qt(order):
    total = node("add", rate(120), inp("hr"))
    expr = {
        "product_first": node("div", node("mul", inp("qt"), total), rate(180)),
        "ratio_first": node("mul", inp("qt"), node("div", total, rate(180))),
        "division_first": node("mul", node("div", inp("qt"), rate(180)), total),
    }[order]
    out = run(expr, {"qt": (396, "ms"), "hr": (157, "1/min")}, "ms")
    assert out.ok, out.error_code
    assert (Fraction(str(out.value)), out.unit) == (Fraction("609.4"), "ms")


UNITS = {"time": ("ms", "s", "min", "hour"), "mass": ("mcg", "mg", "g", "kg"), "rate": ("1/min", "1/hour", "1/s")}


def truth(values, unit, sign):
    total = Fraction(1)
    for (value, u), power in zip(values, sign):
        total *= (Fraction(value) * Fraction(dim_signature(u, REG).factor)) ** power
    return total / Fraction(dim_signature(unit, REG).factor)


@pytest.mark.parametrize("first,second,third,target", [
    c for kind in ("time", "mass")
    for c in product(UNITS[kind], UNITS["rate"], UNITS["rate"], UNITS[kind])])
def test_every_grouping_matches_the_exact_scale(first, second, third, target):
    values = {"a": (7, first), "b": (5, second), "c": (3, third)}
    want = truth(values.values(), target, (1, 1, -1))
    for expr in (node("div", node("mul", inp("a"), inp("b")), inp("c")),
                 node("mul", inp("a"), node("div", inp("b"), inp("c"))),
                 node("mul", node("div", inp("a"), inp("c")), inp("b"))):
        out = run(expr, values, target)
        assert out.ok, out.error_code
        exact = (out.details or {}).get("exact_ratio")
        assert Fraction(exact if exact is not None else str(out.value)) == want
        # The independent algebraic check reaches the same constant.
        poly, unit = normalize(expr, {k: ({(): Fraction(v)}, u) for k, (v, u) in values.items()}, REG, set())
        scale = 1 if _norm_unit(unit, REG) == _norm_unit(target, REG) else carried_scale(unit, target, REG)
        assert poly[()] * scale == want


def test_incompatible_dimensions_are_still_rejected():
    out = run(node("mul", inp("a"), inp("b")), {"a": (1, "mg"), "b": (1, "1/min")}, "mg")
    assert not out.ok and "UNIT_MISMATCH" in out.error_code
