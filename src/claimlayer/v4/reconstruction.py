"""Traceable reconstruction support: model-proposed operations, premise fidelity and reliability grades.

Evidence Intelligence direction: an AI produces a result; Deltoryx asks the planner to rebuild it
from the sources with explicit operations. The planner MAY propose operations it needs. Deltoryx
never executes model-written code: a proposed operation is either

* an expression in a closed, data-only language interpreted here (grade C, re-executed by Deltoryx), or
* a declared-but-unexecutable operation whose result is the value the model asserts (grade D).

The reliability of a conclusion is its weakest link (premises and steps it depends on):

  A  premise value verified literally in its quote + application core operation
  B  application-declared rule
  C  model-proposed operation expressed over core primitives, executed by Deltoryx
  D  model-proposed operation without executable definition (model-asserted result)
  E  premise whose value cannot be checked against its quote (model interpretation)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation, localcontext
from fractions import Fraction
import math
from .quantities import (
    _reg_factor,
    DimSignature,
    additive_scales,
    difference_scales,
    carried_scale,
    dim_signature,
    div_signatures,
    is_dimensionless_unit,
    mul_signatures,
    product_scale,
    resolve_exact_product_unit,
    resolve_exact_quotient_unit,
    resolve_signature_unit,
)
from .precision import rational, display, node_value, round_half_up
import re
from typing import Any, Mapping, Sequence

from ..semantic.models import digest
from .justification import ClaimNode
from .operations import OperationCatalog, OperationOutput, OperationSpec
from .vocabulary import UnitRegistry, UnmappedProposal, label_key

GRADES: tuple[str, ...] = ("A", "B", "C", "D", "E")
GRADE_LABELS: dict[str, str] = {
    "A": "literal_premises_and_core_operations",
    "B": "application_declared_rule",
    "C": "model_composed_operation_executed_by_deltoryx",
    "D": "model_asserted_operation_not_executed",
    "E": "model_interpreted_premise",
}
GRADE_GUARANTEES: dict[str, str] = {
    "A": "Texto fuente comprobado y operaciones del núcleo de Deltoryx.",
    "B": "Regla declarada y versionada por la aplicación.",
    "C": "Composición propuesta por el modelo, interpretada y re-ejecutada por Deltoryx.",
    "D": "Resultado afirmado por el modelo mediante una operación propuesta que Deltoryx no puede ejecutar.",
    "E": "El valor o la unidad depende de la interpretación del modelo.",
}


def weakest(grades: Sequence[str]) -> str:
    return max(grades, key=GRADES.index) if grades else "A"


def grade_at_least(grade: str, minimum: str) -> bool:
    return GRADES.index(grade) <= GRADES.index(minimum)


@dataclass(frozen=True)
class ReliabilityPolicy:
    """Application policy: minimum grade that may route to PASS (default B)."""

    pass_min_grade: str = "B"

    def __post_init__(self) -> None:
        if self.pass_min_grade not in GRADES:
            raise ValueError(f"pass_min_grade must be one of {GRADES}.")

    def describe(self) -> dict[str, Any]:
        return {"pass_min_grade": self.pass_min_grade}


DEFAULT_RELIABILITY_POLICY = ReliabilityPolicy()


# ---------------------------------------------------------------------------
# Premise fidelity
# ---------------------------------------------------------------------------

def premise_fidelity(value: Any) -> str:
    """'literal' when grounding verified the value against the quote with deterministic
    normalizers (numbers, weekdays, dates, text whose content words occur in the clause);
    'interpreted' otherwise (booleans, empty/structured values) because grounding accepts
    them without checking the quote."""
    if isinstance(value, bool) or value is None:
        return "interpreted"
    if isinstance(value, (int, float, Decimal)):
        return "literal"
    if isinstance(value, str):
        return "literal" if re.search(r"[0-9A-Za-zÀ-ÿ]{2,}|\d", value) else "interpreted"
    return "interpreted"


# ---------------------------------------------------------------------------
# Closed expression language (data, never code)
# ---------------------------------------------------------------------------

MAX_EXPR_DEPTH = 24
MAX_EXPR_NODES = 200
MAX_STR_LEN = 10_000

EXPRESSION_PRIMITIVES: dict[str, dict[str, Any]] = {
    "add": {"arity": "2+", "doc": "suma numérica exacta"},
    "sub": {"arity": 2, "doc": "a - b"},
    "mul": {"arity": "2+", "doc": "producto numérico exacto"},
    "div": {"arity": 2, "doc": "a / b (b != 0)"},
    "neg": {"arity": 1, "doc": "-a"},
    "abs": {"arity": 1, "doc": "|a|"},
    "min": {"arity": "2+", "doc": "mínimo numérico"},
    "max": {"arity": "2+", "doc": "máximo numérico"},
    "eq": {"arity": 2, "doc": "igualdad (números exactos, texto sin mayúsculas/acentos)"},
    "ne": {"arity": 2, "doc": "desigualdad"},
    "lt": {"arity": 2, "doc": "a < b"}, "le": {"arity": 2, "doc": "a <= b"},
    "gt": {"arity": 2, "doc": "a > b"}, "ge": {"arity": 2, "doc": "a >= b"},
    "and": {"arity": "2+", "doc": "conjunción booleana"},
    "or": {"arity": "2+", "doc": "disyunción booleana"},
    "not": {"arity": 1, "doc": "negación booleana"},
    "if": {"arity": 3, "doc": "if(cond, a, b)"},
    "contains": {"arity": 2, "doc": "texto a contiene texto b (sin mayúsculas/acentos)"},
    "starts_with": {"arity": 2, "doc": "texto a empieza por b"},
    "length": {"arity": 1, "doc": "longitud de un texto"},
    "lower": {"arity": 1, "doc": "texto en minúsculas"},
    "round": {"arity": "1-2", "doc": "redondeo numérico (1 arg entero, 2 args decimales)"},
    "floor": {"arity": 1, "doc": "entero inferior"},
    "ceil": {"arity": 1, "doc": "entero superior"},
    "pow": {"arity": 2, "doc": "potencia adimensional a ** b (base > 0 para exponentes no enteros)"},
    "sqrt": {"arity": 1, "doc": "raíz cuadrada adimensional (a >= 0)"},
    "ln": {"arity": 1, "doc": "logaritmo natural adimensional (a > 0)"},
    "log10": {"arity": 1, "doc": "logaritmo base 10 adimensional (a > 0)"},
    "exp": {"arity": 1, "doc": "exponencial e^a adimensional"},
}


def _decimal_to_bounded_rational(d: Decimal) -> Fraction:
    """Quantize a high-precision nonlinear Decimal output to 20 sig digits before Fraction conversion."""
    if not d.is_finite():
        raise ExpressionError("non-finite nonlinear result")
    with localcontext() as ctx:
        ctx.prec = 20
        bounded = +d
    if bounded == 0:
        return Fraction(0)
    if abs(bounded.adjusted()) > 250:
        raise ExpressionError("nonlinear result exceeds bounded magnitude")
    return rational(str(bounded))


class ExpressionError(ValueError):
    pass


def _num(v: Any) -> Fraction:
    try:
        return rational(v.strip().replace(",", "") if isinstance(v,str) else v)
    except (InvalidOperation, ValueError) as exc:
        raise ExpressionError(f"not a bounded number: {v!r}") from exc


def _bool(v: Any) -> bool:
    if not isinstance(v, bool):
        raise ExpressionError(f"not a boolean: {v!r}")
    return v


def _text(v: Any) -> str:
    if not isinstance(v, str):
        raise ExpressionError(f"not a text: {v!r}")
    return v


def _out(d: Any) -> Any:
    return display(d) if isinstance(d, (Fraction,Decimal)) else d


def order_bindings(expr):
    """Compile simultaneous lexical bindings independent of JSON object order.

    Sibling names are local throughout their block. Cycles, including self
    references, must be disambiguated by using a fresh name. The existing
    validator checks unbound names, size, depth and the expression grammar.
    """
    def visit(node):
        if not isinstance(node, dict):
            return node, set()
        if set(node) == {'input'} and isinstance(node['input'], str):
            return node, {node['input']}
        if set(node) == {'let', 'in'} and isinstance(node['let'], dict):
            if len(node['let']) > 32:
                raise ExpressionError('Too many local bindings')
            bindings = {k: visit(val) for k, val in node['let'].items()}
            body, free = visit(node['in'])
            pending = {k: deps & bindings.keys() for k, (_, deps) in bindings.items()}
            ordered = {}
            while pending:
                ready = sorted(k for k, deps in pending.items() if not deps)
                if not ready:
                    raise ExpressionError('Cyclic local bindings: ' + ', '.join(sorted(pending)))
                for k in ready:
                    del pending[k]
                    ordered[k], refs = bindings[k]
                    free.update(refs)
                for deps in pending.values():
                    deps.difference_update(ready)
            return {'let': ordered, 'in': body}, free - bindings.keys()
        if isinstance(node.get('args'), list):
            args = [visit(arg) for arg in node['args']]
            return {**node, 'args': [arg for arg, _ in args]}, set().union(*(refs for _, refs in args))
        return node, set()

    return visit(expr)[0]


def validate_expression(expr: Any, inputs: Sequence[str]) -> int:
    """Structural validation; returns node count. Raises ExpressionError."""
    count = 0

    def walk(node: Any, depth: int, scope: set[str]) -> None:
        nonlocal count
        count += 1
        if count > MAX_EXPR_NODES:
            raise ExpressionError("expression too large")
        if depth > MAX_EXPR_DEPTH:
            raise ExpressionError("expression too deep")
        if not isinstance(node, Mapping) or len(node) == 0:
            raise ExpressionError(f"node must be a non-empty object: {node!r}")
        keys = set(node)
        if keys == {"input"}:
            if node["input"] not in scope:
                raise ExpressionError(f"unknown input {node['input']!r}")
            return
        if keys == {"const"} or keys == {"const", "unit"}:
            c = node["const"]
            if c is not None and (not isinstance(c, (bool, int, float, str)) or (isinstance(c, str) and len(c) > MAX_STR_LEN)):
                raise ExpressionError("const must be a scalar or null")
            if "unit" in node:
                u = node["unit"]
                if u is not None and (isinstance(c, bool) or not isinstance(c, (int, float))):
                    raise ExpressionError("Dimensional constants require numeric values")
                if u is not None and (not isinstance(u, str) or not (1 <= len(u.strip()) <= 64)):
                    raise ExpressionError("const unit must be a short string or null")
            return
        if keys == {"let", "in"}:
            bindings = node["let"]
            if not isinstance(bindings, Mapping) or not (1 <= len(bindings) <= 32):
                raise ExpressionError("let bindings must be a non-empty object with at most 32 bindings")
            inner_scope = set(scope)
            for var_name, val_expr in bindings.items():
                if not isinstance(var_name, str) or not _INPUT_RE.match(var_name):
                    raise ExpressionError(f"invalid let binding name {var_name!r}")
                walk(val_expr, depth + 1, inner_scope)
                inner_scope.add(var_name)
            walk(node["in"], depth + 1, inner_scope)
            return
        if keys == {"op", "args"}:
            op = node["op"]
            spec = EXPRESSION_PRIMITIVES.get(op) if isinstance(op, str) else None
            if spec is None:
                raise ExpressionError(f"primitive not allowed: {op!r}")
            args = node["args"]
            if not isinstance(args, list):
                raise ExpressionError("args must be a list")
            ar = spec["arity"]
            if (isinstance(ar, int) and len(args) != ar) or (ar == "2+" and len(args) < 2) or (ar == "1-2" and not (1 <= len(args) <= 2)):
                raise ExpressionError(f"wrong arity for {op}")
            for a in args:
                walk(a, depth + 1, scope)
            return
        raise ExpressionError(f"unknown node shape {sorted(keys)}")

    walk(expr, 0, set(inputs))
    return count


def _lookup_unit_opt(unit_label: str | None, registry: UnitRegistry | None):
    if not unit_label or registry is None:
        return None
    try:
        return registry.lookup(str(unit_label))
    except UnmappedProposal as exc:
        raise ExpressionError(f"unknown unit {unit_label!r}") from exc


def evaluate_expression(
    expr: Mapping[str, Any],
    env: Mapping[str, Any],
    *,
    units_env: Mapping[str, str | None] | None = None,
    unit_registry: UnitRegistry | None = None,
    return_unit: bool = False,
    exact: bool = False,
    output_unit=None, conversions=None, decisions=None,
) -> Any:
    """Interpret a validated expression over input values. Pure; no I/O; bounded."""

    def ev(node: Mapping[str, Any], cur_env: Mapping[str, Any], cur_units: Mapping[str, str | None]) -> tuple[Any, str | None]:
        if "input" in node:
            k = node["input"]
            return cur_env[k], cur_units.get(k)
        if "const" in node:
            u = node.get("unit")
            if u is not None and unit_registry is not None:
                u = _lookup_unit_opt(u, unit_registry).name
            return node["const"], u
        if "let" in node:
            next_env = dict(cur_env)
            next_units = dict(cur_units)
            for k, vexpr in node["let"].items():
                vval, vu = ev(vexpr, next_env, next_units)
                next_env[k] = vval
                next_units[k] = vu
            return ev(node["in"], next_env, next_units)
        op, args = node["op"], node["args"]
        if op == "if":
            cond_v, _ = ev(args[0], cur_env, cur_units)
            selected = 1 if _bool(cond_v) else 2
            if decisions is not None:
                decisions.append(dict(node=digest(node),operation=op,selected=selected,
                                      condition=args[0],truth=selected==1,
                                      readings={k:dict(value=str(v) if isinstance(v,Fraction) else v,
                                                       unit=cur_units.get(k)) for k,v in cur_env.items()}))
            return ev(args[selected], cur_env, cur_units)
        if op == "and":
            return all(_bool(ev(a, cur_env, cur_units)[0]) for a in args), None
        if op == "or":
            return any(_bool(ev(a, cur_env, cur_units)[0]) for a in args), None
        pairs = [ev(a, cur_env, cur_units) for a in args]
        vals = [p[0] for p in pairs]
        units_list = [p[1] for p in pairs]

        if op in ("eq", "ne", "lt", "le", "gt", "ge"):
            u0_raw, u1_raw = units_list[0], units_list[1]
            if isinstance(u0_raw, DimSignature) or isinstance(u1_raw, DimSignature):
                if unit_registry is None:
                    raise ExpressionError(f"UNIT_MISMATCH_IN_PROPOSED_EXPRESSION: {op} cannot compare compound units without registry")
                s0 = dim_signature(u0_raw, unit_registry)
                s1 = dim_signature(u1_raw, unit_registry)
                if s0.exponents != s1.exponents:
                    raise ExpressionError(f"UNIT_MISMATCH_IN_PROPOSED_EXPRESSION: incompatible compound units in '{op}'")
                vals[0] = rational(_num(vals[0]) * s0.factor)
                vals[1] = rational(_num(vals[1]) * s1.factor)
                units_list = [None, None]
            else:
                both_dimensionless = (
                    unit_registry is not None
                    and is_dimensionless_unit(u0_raw, unit_registry)
                    and is_dimensionless_unit(u1_raw, unit_registry)
                )
                ph_vs_unitless = (
                    unit_registry is not None
                    and ((u0_raw is None) != (u1_raw is None))
                    and any(
                        u is not None
                        and _lookup_unit_opt(u, unit_registry) is not None
                        and _lookup_unit_opt(u, unit_registry).dimension == "acidity_ph"
                        for u in units_list
                    )
                )
                if ((u0_raw is None) != (u1_raw is None)) and not (both_dimensionless or ph_vs_unitless):
                    raise ExpressionError(f"UNIT_MISMATCH_IN_PROPOSED_EXPRESSION: {op} operands {args!r} have units {units_list!r}"[:700])
        if op in ("add", "sub", "min", "max"):
            out_u: str | DimSignature | None = None
            if "__compound__" in units_list:
                raise ExpressionError(
                    f"UNIT_MISMATCH_IN_PROPOSED_EXPRESSION: cannot apply '{op}' to unresolved compound units {units_list!r}"[:700]
                )
            if any(isinstance(u, DimSignature) for u in units_list):
                if unit_registry is None:
                    raise ExpressionError(
                        f"UNIT_MISMATCH_IN_PROPOSED_EXPRESSION: cannot apply '{op}' to compound units without registry"
                    )
                sigs = [dim_signature(u, unit_registry) for u in units_list]
                exp_set = {s.exponents for s in sigs}
                if len(exp_set) != 1:
                    raise ExpressionError(
                        f"UNIT_MISMATCH_IN_PROPOSED_EXPRESSION: incompatible compound dimensions in '{op}'"[:700]
                    )
                preferred = output_unit if node is expr and output_unit != 'inherit' else None
                base_sig = sigs[0]
                resolved_base = resolve_signature_unit(
                    base_sig, unit_registry, preferred=preferred,
                    allow_dynamic=getattr(unit_registry, "compositional", False),
                )
                if resolved_base is not None:
                    out_u, base_scale = resolved_base
                    target_sig = dim_signature(out_u, unit_registry) if out_u is not None else DimSignature((), rational(1))
                    vals = [rational(_num(v) * rational(s.factor / target_sig.factor)) for v, s in zip(vals, sigs, strict=True)]
                else:
                    raise ExpressionError(
                        f"UNIT_MISMATCH_IN_PROPOSED_EXPRESSION: cannot apply '{op}' to unresolved compound units {units_list!r}"[:700]
                    )
            elif unit_registry is not None:
                resolved = [_lookup_unit_opt(u, unit_registry) for u in units_list if u is not None]
                if resolved:
                    if all(is_dimensionless_unit(u, unit_registry) for u in units_list):
                        preferred = output_unit if node is expr and output_unit != 'inherit' else None
                        if preferred is not None and not is_dimensionless_unit(preferred, unit_registry):
                            raise ExpressionError(
                                f"UNIT_MISMATCH_IN_PROPOSED_EXPRESSION: incompatible preferred unit {preferred!r} for dimensionless '{op}'"[:700]
                            )
                        target = unit_registry.lookup(preferred).name if preferred is not None else resolved[0].name
                        if op in ('add', 'sub') and any(
                            u is not None and unit_registry.lookup(u).name != target for u in units_list
                        ):
                            target, factors = additive_scales(units_list, unit_registry, target)
                            vals = [rational(_num(v) * f) for v, f in zip(vals, factors, strict=True)]
                        out_u = target
                    else:
                        names = [uo.name for uo in resolved]
                        preferred = output_unit if node is expr and output_unit!='inherit' else None
                        if (len(resolved)==len(pairs) and op in ('add','sub')
                                and (len(set(names)) > 1 or (preferred and preferred != names[0]))):
                            try:
                                target, factors = (difference_scales(op,names,unit_registry,preferred)
                                                   or additive_scales(names,unit_registry,preferred))
                                vals = [rational(_num(v)*f) for v,f in zip(vals,factors,strict=True)]
                            except ValueError as exc:
                                raise ExpressionError(f"UNIT_MISMATCH_IN_PROPOSED_EXPRESSION: {exc}") from exc
                            if conversions is not None:
                                conversions.append(dict(operation=op,units=names,target=target,
                                                        factors=list(map(str,factors))))
                            names = [target]
                        if len(set(names)) > 1 or len(resolved) != len(pairs):
                            raise ExpressionError(
                                f"UNIT_MISMATCH_IN_PROPOSED_EXPRESSION: operands of '{op}' have differing units "
                                f"{units_list!r} in {args!r}"[:700]
                            )
                        if len(resolved) == len(pairs):
                            out_u = names[0]
            if op == "add":
                return sum((_num(v) for v in vals), rational(0)), out_u
            if op == "sub":
                return _num(vals[0]) - _num(vals[1]), out_u
            numbers = [_num(v) for v in vals]
            chosen = (min if op=="min" else max)(numbers)
            if decisions is not None:
                decisions.append(dict(node=digest(node),operation=op,selected=numbers.index(chosen),
                                      operands=list(map(str,numbers)),unit=out_u if not isinstance(out_u, DimSignature) else "__compound__"))
            return chosen, out_u

        if op == "mul":
            r = rational(1)
            for v in vals:
                r = rational(r * _num(v))
            typed = [u for u in units_list if u is not None]
            if not typed:
                return r, None
            if len(typed) == 1 and not isinstance(typed[0], DimSignature):
                return r, typed[0]
            if "__compound__" not in typed and unit_registry is not None:
                sigs = [dim_signature(u, unit_registry) for u in units_list]
                combined = mul_signatures(sigs)
                if combined.is_dimensionless:
                    return rational(r * combined.factor), None
                resolved_u = resolve_signature_unit(
                    combined, unit_registry,
                    allow_dynamic=getattr(unit_registry, "compositional", False),
                )
                if resolved_u is not None:
                    out_u, scale_fac = resolved_u
                    return rational(r * scale_fac), out_u
                return r, combined
            return r, "__compound__"

        if op == "div":
            d = _num(vals[1])
            if d == 0:
                raise ExpressionError("division by zero")
            if "__compound__" in units_list:
                return _num(vals[0]) / d, "__compound__"
            if unit_registry is not None and units_list[0] is not None and units_list[1] is not None:
                if not isinstance(units_list[0], DimSignature) and not isinstance(units_list[1], DimSignature):
                    u0 = _lookup_unit_opt(units_list[0], unit_registry)
                    u1 = _lookup_unit_opt(units_list[1], unit_registry)
                    assert u0 is not None and u1 is not None
                    if u0.dimension == u1.dimension:
                        num_b = _num(vals[0]) * rational(unit_registry.exact_factor(u0))
                        den_b = d * rational(unit_registry.exact_factor(u1))
                        return num_b / den_b, None
                q_sig = div_signatures(
                    dim_signature(units_list[0], unit_registry),
                    dim_signature(units_list[1], unit_registry),
                )
                if q_sig.is_dimensionless:
                    return rational((_num(vals[0]) / d) * q_sig.factor), None
                resolved_u = resolve_signature_unit(
                    q_sig, unit_registry,
                    allow_dynamic=getattr(unit_registry, "compositional", False),
                )
                if resolved_u is not None:
                    out_u, scale_fac = resolved_u
                    return rational((_num(vals[0]) / d) * scale_fac), out_u
                return _num(vals[0]) / d, q_sig
            if units_list[1] is None:
                return _num(vals[0]) / d, units_list[0]
            if unit_registry is not None:
                q_sig = div_signatures(
                    dim_signature(units_list[0], unit_registry),
                    dim_signature(units_list[1], unit_registry),
                )
                resolved_u = resolve_signature_unit(
                    q_sig, unit_registry,
                    allow_dynamic=getattr(unit_registry, "compositional", False),
                )
                if resolved_u is not None:
                    out_u, scale_fac = resolved_u
                    return rational((_num(vals[0]) / d) * scale_fac), out_u
                return _num(vals[0]) / d, q_sig
            return _num(vals[0]) / d, "__compound__"

        if op == "neg":
            return -_num(vals[0]), units_list[0]
        if op == "abs":
            return abs(_num(vals[0])), units_list[0]

        if op in ("eq", "ne"):
            a, b = vals
            from .semantic_identity import value_key
            if isinstance(a, bool) or isinstance(b, bool) or (isinstance(a,str) and isinstance(b,str)):
                same = value_key(a) == value_key(b)
            else:
                da, db = _num(a), _num(b)
                if unit_registry is not None and units_list[0] is not None and units_list[1] is not None:
                    u0 = _lookup_unit_opt(units_list[0], unit_registry)
                    u1 = _lookup_unit_opt(units_list[1], unit_registry)
                    assert u0 is not None and u1 is not None
                    if u0.dimension != u1.dimension:
                        raise ExpressionError(
                            f"UNIT_MISMATCH_IN_PROPOSED_EXPRESSION: incompatible units '{u0.name}' and '{u1.name}' in '{op}'"
                        )
                    da = da * rational(u0.factor)
                    db = db * rational(u1.factor)
                same = value_key(da) == value_key(db)
            return (same if op == "eq" else not same), None

        if op in ("lt", "le", "gt", "ge"):
            da, db = _num(vals[0]), _num(vals[1])
            if unit_registry is not None and units_list[0] is not None and units_list[1] is not None:
                u0 = _lookup_unit_opt(units_list[0], unit_registry)
                u1 = _lookup_unit_opt(units_list[1], unit_registry)
                assert u0 is not None and u1 is not None
                if u0.dimension != u1.dimension:
                    raise ExpressionError(
                        f"UNIT_MISMATCH_IN_PROPOSED_EXPRESSION: incompatible units '{u0.name}' and '{u1.name}' in '{op}'"
                    )
                da = da * rational(u0.factor)
                db = db * rational(u1.factor)
            return {"lt": da < db, "le": da <= db, "gt": da > db, "ge": da >= db}[op], None

        if op == "not":
            return not _bool(vals[0]), None
        if op == "contains":
            return label_key(_text(vals[1])) in label_key(_text(vals[0])), None
        if op == "starts_with":
            return label_key(_text(vals[0])).startswith(label_key(_text(vals[1]))), None
        if op == "length":
            return len(_text(vals[0])), None
        if op == "lower":
            return _text(vals[0]).lower(), None
        if op == "round":
            x = _num(vals[0])
            if len(vals) == 1:
                return round_half_up(x,0), units_list[0]
            if units_list[1] is not None:
                raise ExpressionError("UNIT_MISMATCH_IN_PROPOSED_EXPRESSION: round precision must be unitless")
            nd_dec = _num(vals[1])
            if nd_dec.denominator != 1 or abs(int(nd_dec)) > 12:
                raise ExpressionError("round decimals must be an integer in [-12, 12]")
            return round_half_up(x,int(nd_dec)), units_list[0]
        if op == "floor":
            return math.floor(_num(vals[0])), units_list[0]
        if op == "ceil":
            return math.ceil(_num(vals[0])), units_list[0]
        if op in ("sqrt", "ln", "log10", "exp", "pow"):
            if any(
                u is not None
                and not (isinstance(u, DimSignature) and u.is_dimensionless)
                and (isinstance(u, DimSignature) or not is_dimensionless_unit(u, unit_registry))
                for u in units_list
            ):
                raise ExpressionError(
                    f"UNIT_MISMATCH_IN_PROPOSED_EXPRESSION: {op} requires dimensionless operands"
                )
            x = _num(vals[0])
            if op == "sqrt":
                if x < 0:
                    raise ExpressionError("sqrt domain error: negative argument")
                if x == 0:
                    return Fraction(0), None
                with localcontext() as ctx:
                    ctx.prec = 50
                    d_x = Decimal(x.numerator) / Decimal(x.denominator)
                    res_dec = d_x.sqrt()
                return _decimal_to_bounded_rational(res_dec), None
            if op in ("ln", "log10"):
                if x <= 0:
                    raise ExpressionError(f"{op} domain error: argument must be positive")
                with localcontext() as ctx:
                    ctx.prec = 50
                    d_x = Decimal(x.numerator) / Decimal(x.denominator)
                    res_dec = d_x.ln() if op == "ln" else d_x.log10()
                return _decimal_to_bounded_rational(res_dec), None
            if op == "exp":
                if abs(x) > 500:
                    raise ExpressionError("exp argument exceeds bounded domain [-500, 500]")
                with localcontext() as ctx:
                    ctx.prec = 50
                    d_x = Decimal(x.numerator) / Decimal(x.denominator)
                    res_dec = d_x.exp()
                return _decimal_to_bounded_rational(res_dec), None
            # op == "pow"
            y = _num(vals[1])
            if y.denominator == 1:
                k = int(y)
                if abs(k) > 100:
                    raise ExpressionError("pow integer exponent exceeds limit [-100, 100]")
                if x == 0 and k <= 0:
                    raise ExpressionError("pow domain error: zero to non-positive exponent")
                if k == 0:
                    return Fraction(1), None
                if abs(k) <= 20 and max(x.numerator.bit_length(), x.denominator.bit_length()) * abs(k) <= 2048:
                    return rational(x ** k), None
                with localcontext() as ctx:
                    ctx.prec = 50
                    d_x = Decimal(x.numerator) / Decimal(x.denominator)
                    res_dec = d_x ** k
                return _decimal_to_bounded_rational(res_dec), None
            if abs(y) > 1000:
                raise ExpressionError("pow exponent exceeds limit [-1000, 1000]")
            if x < 0:
                raise ExpressionError("pow domain error: negative base with non-integer exponent")
            if x == 0:
                if y <= 0:
                    raise ExpressionError("pow domain error: zero to non-positive exponent")
                return Fraction(0), None
            with localcontext() as ctx:
                ctx.prec = 50
                d_x = Decimal(x.numerator) / Decimal(x.denominator)
                d_y = Decimal(y.numerator) / Decimal(y.denominator)
                if abs(d_y * d_x.ln()) > Decimal(500):
                    raise ExpressionError("pow result exceeds bounded exponential range")
                res_dec = d_x ** d_y
            return _decimal_to_bounded_rational(res_dec), None
        raise ExpressionError(f"primitive not allowed: {op!r}")

    result, result_unit = ev(expr, env, dict(units_env or {}))
    if isinstance(result_unit, DimSignature):
        result_unit = "__compound__"
    value = result if exact else _out(result)
    return (value, result_unit) if return_unit else value


# ---------------------------------------------------------------------------
# Proposed operations
# ---------------------------------------------------------------------------

_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{1,63}$")
_INPUT_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,63}$")
_TYPED_INPUT_RE = re.compile(r"^([A-Za-z][A-Za-z0-9_]{0,63}):[A-Za-z][A-Za-z0-9_]{0,31}$")
_LEADING_SLASH_INPUT_RE = re.compile(r"^/([A-Za-z][A-Za-z0-9_]{0,63})$")
_EXTRA_DESC_OP_KEYS = frozenset({"output", "description", "unit"})
PROPOSED_FAMILY = "explicit_logic"


def _normalize_input_name(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if _INPUT_RE.match(s):
        return s
    sm = _LEADING_SLASH_INPUT_RE.match(s)
    if sm:
        s = sm.group(1)
        if _INPUT_RE.match(s):
            return s
    tm = _TYPED_INPUT_RE.match(s.lstrip("/"))
    if tm and (not s.startswith("/") or "/" not in s[1:]):
        return tm.group(1)
    return None


def _normalize_expression_arg(arg: Any) -> Any:
    if isinstance(arg, (int, float, bool)):
        return {"const": arg}
    return _normalize_expression(arg)


def _normalize_expression(node: Any) -> Any:
    """Normalize benign planner surface variants (e.g. '/x' inputs, op='const', descriptive op keys, scalar args)."""
    if not isinstance(node, Mapping):
        return node
    keys = set(node)
    if node.get("op") == "const" and "value" in node and keys <= {"op", "value", "unit"}:
        out: dict[str, Any] = {"const": node["value"]}
        if "unit" in node:
            out["unit"] = node["unit"]
        return out
    if keys == {"input"}:
        clean_in = _normalize_input_name(node["input"])
        return {"input": clean_in if clean_in is not None else node["input"]}
    if keys == {"var"} and isinstance(node["var"], str):
        clean_in = _normalize_input_name(node["var"])
        return {"input": clean_in if clean_in is not None else node["var"]}
    if keys == {"let", "in"} and isinstance(node["let"], Mapping):
        return {
            "let": {str(k): _normalize_expression_arg(v) for k, v in node["let"].items()},
            "in": _normalize_expression_arg(node["in"]),
        }
    if "op" in node and "args" in node and keys - {"op", "args"} <= _EXTRA_DESC_OP_KEYS:
        extra_valid = all(
            node[k] is None or isinstance(node[k], (str, int, float, bool))
            for k in (keys - {"op", "args"})
        )
        if extra_valid and isinstance(node["args"], list):
            return {
                "op": node["op"],
                "args": [_normalize_expression_arg(a) for a in node["args"]],
            }
    if len(keys) == 1:
        only_k = next(iter(keys))
        if only_k in EXPRESSION_PRIMITIVES and isinstance(node[only_k], list):
            return {
                "op": only_k,
                "args": [_normalize_expression_arg(a) for a in node[only_k]],
            }
    return {
        k: ([_normalize_expression_arg(a) for a in v] if (k == "args" and isinstance(v, list)) else ([_normalize_expression(a) for a in v] if isinstance(v, list) else (_normalize_expression(v) if isinstance(v, Mapping) else v)))
        for k, v in node.items()
    }


@dataclass(frozen=True)
class ProposedOperation:
    name: str
    description: str
    inputs: tuple[str, ...]
    expression: dict[str, Any] | None
    output_type: str
    output_unit: str | None
    grade: str  # 'C' (executable) or 'D' (model-asserted)
    node_count: int = 0
    input_units: tuple[str | None, ...] = ()

    def describe(self) -> dict[str, Any]:
        defn: dict[str, Any] = {
            "name": self.name, "inputs": list(self.inputs), "expression": self.expression,
            "output_unit": self.output_unit,
        }
        if self.input_units:
            defn["input_units"] = list(self.input_units)
        out = {
            "name": self.name, "description": self.description, "inputs": list(self.inputs),
            "expression": self.expression, "output_type": self.output_type, "output_unit": self.output_unit,
            "grade": self.grade, "grade_label": GRADE_LABELS[self.grade],
            "definition_digest": digest(defn),
        }
        if self.input_units:
            out["input_units"] = list(self.input_units)
        return out


def parse_proposed_operations(
    raw: Any,
    *,
    core_catalog: OperationCatalog,
    registry: UnitRegistry,
) -> tuple[list[ProposedOperation], list[dict[str, Any]]]:
    """Validate planner-proposed operations. Returns (operations, defects)."""
    ops: list[ProposedOperation] = []
    defects: list[dict[str, Any]] = []
    if raw in (None, []):
        return ops, defects
    if not isinstance(raw, list):
        return ops, [{"code": "MALFORMED_PROPOSED_OPERATIONS", "message": "proposed_operations must be a list."}]
    seen: set[str] = set()
    for idx, po in enumerate(raw):
        if not isinstance(po, Mapping):
            defects.append({"code": "MALFORMED_PROPOSED_OPERATION", "message": f"proposed_operations[{idx}] must be an object."})
            continue
        name = str(po.get("name") or "").strip()
        if not _NAME_RE.match(name):
            defects.append({"code": "INVALID_PROPOSED_OPERATION_NAME", "message": f"Invalid operation name {name!r}."})
            continue
        if core_catalog.has(name) or name in seen:
            defects.append({"code": "PROPOSED_OPERATION_SHADOWS_EXISTING", "message": f"'{name}' already exists; core operations cannot be redefined."})
            continue
        raw_inputs = po.get("inputs") or []
        norm_inputs: list[str] = []
        valid_inputs = isinstance(raw_inputs, list)
        if valid_inputs:
            for item in raw_inputs:
                clean_item = _normalize_input_name(item)
                if clean_item is None:
                    valid_inputs = False
                    break
                norm_inputs.append(clean_item)
        if not valid_inputs or len(set(norm_inputs)) != len(norm_inputs):
            defects.append({
                "code": "INVALID_PROPOSED_OPERATION_INPUTS",
                "message": f"'{name}': inputs must be distinct plain identifiers like ['x', 'y'] (without ':type' suffixes).",
            })
            continue
        inputs = norm_inputs
        raw_iu = po.get("input_units")
        norm_iu: tuple[str | None, ...] = ()
        if raw_iu is not None:
            if isinstance(raw_iu, list):
                if len(raw_iu) != len(inputs):
                    defects.append({
                        "code": "INVALID_PROPOSED_OPERATION_INPUT_UNITS",
                        "message": f"'{name}': input_units list length ({len(raw_iu)}) must match inputs ({len(inputs)}).",
                    })
                    continue
                iu_items = list(raw_iu)
            elif isinstance(raw_iu, Mapping):
                unknown_iu_keys = sorted(set(str(k) for k in raw_iu) - set(inputs))
                if unknown_iu_keys:
                    defects.append({
                        "code": "INVALID_PROPOSED_OPERATION_INPUT_UNITS",
                        "message": f"'{name}': input_units references unknown inputs {unknown_iu_keys}.",
                    })
                    continue
                iu_items = [raw_iu.get(inp) for inp in inputs]
            else:
                defects.append({
                    "code": "INVALID_PROPOSED_OPERATION_INPUT_UNITS",
                    "message": f"'{name}': input_units must be null, a list aligned with inputs, or an object keyed by input name.",
                })
                continue
            bad_iu_unit: str | None = None
            canon_iu: list[str | None] = []
            for item_u in iu_items:
                if item_u in (None, ""):
                    canon_iu.append(None)
                else:
                    try:
                        canon_iu.append(registry.lookup(str(item_u)).name)
                    except UnmappedProposal:
                        bad_iu_unit = str(item_u)
                        break
            if bad_iu_unit is not None:
                defects.append({"code": "UNKNOWN_UNIT:" + bad_iu_unit, "message": f"'{name}': input_units entry {bad_iu_unit!r} not declared."})
                continue
            norm_iu = tuple(canon_iu)
        unit = po.get("output_unit")
        if unit not in (None, "", "inherit"):
            try:
                unit = registry.lookup(str(unit)).name
            except UnmappedProposal:
                defects.append({"code": "UNKNOWN_UNIT:" + str(unit), "message": f"'{name}': output_unit {unit!r} not declared."})
                continue
        raw_expr = po.get("expression")
        expr = _normalize_expression(raw_expr) if raw_expr is not None else None
        node_count = 0
        if expr is not None:
            try:
                expr = order_bindings(expr)
                node_count = validate_expression(expr, inputs)
                from .proof_search import expression_dependencies
                used = expression_dependencies(expr, inputs)
                if not used or used != set(inputs):
                    raise ExpressionError("Use source inputs in the result. Remove unused inputs or constant-only conclusions.")
            except ExpressionError as exc:
                defects.append({
                    "code": "INVALID_PROPOSED_EXPRESSION",
                    "message": f"'{name}': {exc}",
                    "required_change": (
                        'Expression nodes MUST use ONLY {"input":"<name>"}, {"const":<scalar|null>}, '
                        '{"op":"<primitive>","args":[<expr>,...]}, or {"let":{var:expr,...},"in":expr}.'
                    ),
                })
                continue
        seen.add(name)
        raw_ot = str(po.get("output_type") or "").strip()
        norm_ot = "any" if (not raw_ot or raw_ot == "value") else raw_ot
        ops.append(ProposedOperation(
            name=name, description=str(po.get("description") or "")[:1000], inputs=tuple(inputs),
            expression=dict(expr) if isinstance(expr, Mapping) else None,
            output_type=norm_ot, output_unit=(None if unit in (None, "") else str(unit)),
            grade="C" if expr is not None else "D", node_count=node_count, input_units=norm_iu,
        ))
    return ops, defects


def _has_bare_mul_const(expr: Mapping[str, Any], target: Fraction) -> bool:
    """Return True if a unitless constant == target multiplies along the multiplicative spine."""
    if not isinstance(expr, Mapping):
        return False
    if "const" in expr:
        if expr.get("unit") is not None:
            return False
        raw = expr.get("const")
        if isinstance(raw, bool) or raw is None:
            return False
        try:
            return _num(raw) == target
        except ExpressionError:
            return False
    if "let" in expr and isinstance(expr.get("in"), Mapping):
        return _has_bare_mul_const(expr["in"], target)
    op = expr.get("op")
    args = expr.get("args") or ()
    if op == "mul":
        return any(_has_bare_mul_const(a, target) for a in args)
    if op == "div" and args:
        return _has_bare_mul_const(args[0], target)
    if op == "neg" and args:
        return _has_bare_mul_const(args[0], target)
    return False


def _make_executor(op: ProposedOperation):
    def _exec(premises: Sequence[ClaimNode], parameters: Mapping[str, Any], profile: Any) -> OperationOutput:
        if op.expression is None:
            if "__asserted_value" not in parameters or parameters.get("__asserted_value") is None:
                return OperationOutput(ok=False, error_code=f"MODEL_ASSERTED_OPERATION_WITHOUT_VALUE:{op.name}",
                                       error_kind="undeclared_rule")
            return OperationOutput(
                ok=True, value=parameters["__asserted_value"], unit=parameters.get("__asserted_unit"),
                details={"proposed_operation": op.name, "grade": "D", "model_asserted": True},
                assumptions=(f"model_asserted_operation:{op.name}",),
            )
        if len(premises) != len(op.inputs):
            return OperationOutput(ok=False, error_code=f"PROPOSED_OPERATION_ARITY:{op.name}", error_kind="formal_error")
        reg = profile.effective_unit_registry()
        env: dict[str, Any] = {}
        units_env: dict[str, str | None] = {}
        if op.input_units:
            for name, p, req_u in zip(op.inputs, premises, op.input_units):
                if req_u is None:
                    env[name] = node_value(p)
                    units_env[name] = p.unit
                    continue
                tgt_u = reg.lookup(req_u)
                if p.unit is None:
                    return OperationOutput(ok=False, error_code=f"PROPOSED_OPERATION_INPUT_UNIT_MISMATCH:{op.name}",
                                           error_kind="formal_error", details={"input": name, "expected_unit": tgt_u.name})
                src_u = reg.lookup(p.unit)
                if src_u.dimension != tgt_u.dimension:
                    return OperationOutput(
                        ok=False,
                        error_code=f"PROPOSED_OPERATION_INPUT_UNIT_MISMATCH:{op.name}",
                        error_kind="formal_error",
                        details={"input": name, "actual_unit": p.unit, "expected_unit": tgt_u.name},
                    )
                if src_u.name == tgt_u.name:
                    env[name] = node_value(p)
                else:
                    try:
                        conv = _num(node_value(p)) * rational(src_u.factor) / rational(tgt_u.factor)
                    except ExpressionError as exc:
                        return OperationOutput(ok=False, error_code=f"PROPOSED_EXPRESSION_ERROR:{exc}", error_kind="formal_error")
                    env[name] = conv
                units_env[name] = tgt_u.name
        else:
            env = {name: node_value(p) for name, p in zip(op.inputs, premises)}
            units_env = {name: p.unit for name, p in zip(op.inputs, premises)}
        try:
            conversions, decisions = [], []
            value, inferred = evaluate_expression(op.expression, env, units_env=units_env, unit_registry=reg,
                                                  return_unit=True, exact=True, output_unit=op.output_unit,
                                                  conversions=conversions, decisions=decisions)
        except ExpressionError as exc:
            msg = str(exc)
            if "UNIT_MISMATCH_IN_PROPOSED_EXPRESSION" in msg:
                return OperationOutput(
                    ok=False,
                    error_code=f"PROPOSED_EXPRESSION_UNIT_MISMATCH:{op.name}",
                    error_kind="formal_error",
                    details={"detail": msg},
                )
            return OperationOutput(ok=False, error_code=f"PROPOSED_EXPRESSION_ERROR:{exc}", error_kind="formal_error")
        if value is None:
            return OperationOutput(
                ok=False,
                error_code=f"PROPOSED_EXPRESSION_CONDITION_NOT_MET:{op.name}",
                error_kind="missing_input",
            )
        unit = op.output_unit
        if unit == "inherit":
            units = {p.unit for p in premises}
            unit = units.pop() if len(units) == 1 else None
        compound = inferred == "__compound__"
        product_factor = None
        can_product_scale = (
            compound
            or (
                unit is not None
                and unit != "inherit"
                and inferred is None
                and reg.lookup(unit).dimension == "ratio"
                and op.expression.get("op") in ("mul", "div")
            )
            or (
                unit is not None
                and inferred is not None
                and inferred != unit
                and not is_dimensionless_unit(unit, reg)
                and op.expression.get("op") in ("mul", "div")
            )
        )
        if can_product_scale and unit and op.output_unit != 'inherit':
            try:
                factor = (product_scale(op.expression, units_env, unit, reg) if compound
                          else carried_scale(inferred, unit, reg))
            except LookupError:
                pass  # An opaque label keeps the existing interpreted grade.
            except ValueError as exc:
                return OperationOutput(ok=False, error_code=f'PROPOSED_EXPRESSION_UNIT_MISMATCH:{op.name}',
                                       error_kind='formal_error',details={'detail':str(exc)})
            else:
                if unit == "percent" and factor == 100 and _has_bare_mul_const(op.expression, Fraction(100)):
                    # "a / b * 100" in percent is the usual way to write it. The formula already gives the percentage.
                    factor = rational(1)
                value = rational(_num(value)*factor)
                inferred, compound, product_factor = unit, False, str(factor)
        declared = reg.resolve_optional(unit) if isinstance(unit, str) and unit != "inherit" else None
        if (
            inferred is None and declared is not None and declared.dimension in ("ratio", "ratio_difference")
            and op.expression.get("op") in ("add", "sub")
        ):
            # A sum or difference of ratios. Every term writes its own "* 100", or none does.
            written = {_has_bare_mul_const(arg, Fraction(100)) for arg in op.expression.get("args") or ()}
            if len(written) == 1 and not (declared.dimension == "ratio_difference" and op.expression["op"] != "sub"):
                product = rational((1 if True in written else 100) / _reg_factor(declared, reg))
                value, inferred, product_factor = rational(_num(value)*product), unit, str(product)
        if (compound and (not unit or op.output_unit == "inherit")) or (
            not compound
            and inferred != unit
            and not (is_dimensionless_unit(inferred, reg) and is_dimensionless_unit(unit, reg))
        ):
            return OperationOutput(ok=False, error_code=f"PROPOSED_EXPRESSION_UNIT_MISMATCH:{op.name}",
                                   error_kind="formal_error", details={"computed": inferred, "declared": unit})
        assumptions = [f"model_composed_operation:{op.name}"]
        if compound:
            assumptions.append(f"compound_unit_interpreted_by_model:{unit}")
        return OperationOutput(ok=True, value=value, unit=unit,
                               details={"proposed_operation": op.name, "decisions": decisions, "exact_conversions": conversions, "product_factor":product_factor, "grade": "E" if compound else "C",
                                        "inputs": {k:_out(v) for k,v in env.items()}, "unit_interpreted": compound},
                               assumptions=tuple(assumptions))
    return _exec


def proposed_operation_specs(ops: Sequence[ProposedOperation]) -> list[OperationSpec]:
    return [
        OperationSpec(
            name=op.name, version="proposed-" + op.describe()["definition_digest"][:12], family=PROPOSED_FAMILY,
            description=f"[propuesta por el planificador, grado {op.grade}] {op.description}",
            inputs=tuple({"name": i} for i in op.inputs), output_type=op.output_type, executor=_make_executor(op),
        )
        for op in ops
    ]


# ---------------------------------------------------------------------------
# Grades
# ---------------------------------------------------------------------------

QUOTE_CONSUMING_OPS = frozenset({"count_lines"})

_STOP = frozenset("""a al and as at by con de del el en es for from in is la las los of on or para por que se the to un una y this that""".split())


def _fold(text: str) -> str:
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c)).casefold()


def content_tokens(text: Any) -> set[str]:
    toks = re.findall(r"[a-z0-9][a-z0-9_.]*", _fold(str(text or "")))
    return {t.strip(".") for t in toks if len(t.strip(".")) >= 2 and t.strip(".") not in _STOP}


def _ordered_tokens(text: Any) -> list[str]:
    toks = re.findall(r"[a-z0-9][a-z0-9_.]*", _fold(str(text or "")))
    return [x.strip(".") for x in toks if len(x.strip(".")) >= 2 and x.strip(".") not in _STOP]


def _lcs_len(a: Sequence[str], b: Sequence[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            cur[j] = prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]


def is_claim_restatement(quote: str, claim: str, *, min_tokens: int = 4, threshold: float = 0.8) -> bool:
    """A quoted span that reproduces the claim's wording in order (>= threshold of the claim's
    content tokens as an ordered subsequence) accredits only that someone asserted it, not the
    fact. Ordered matching avoids flagging code that merely shares vocabulary with the claim."""
    ct = _ordered_tokens(claim)
    if len(ct) < min_tokens:
        return False
    qt = _ordered_tokens(quote)[:4000]
    # A quote carrying a different number/version is a potential counterexample, not a restatement.
    digit_tokens = {x for x in ct if any(ch.isdigit() for ch in x)}
    if digit_tokens and not digit_tokens <= set(qt):
        return False
    return _lcs_len(ct, qt) / len(ct) >= threshold


def step_grade(operation: str, proposed: Mapping[str, ProposedOperation]) -> str:
    if operation in proposed:
        return proposed[operation].grade
    if operation == "rule_application":
        return "B"
    return "A"


def compute_reliability(
    *,
    conclusion_id: str,
    premises: Mapping[str, Mapping[str, Any]],
    steps: Sequence[Mapping[str, Any]],
    proposed: Mapping[str, ProposedOperation],
    policy: ReliabilityPolicy,
) -> dict[str, Any]:
    by_conc = {str(s["conclusion_id"]): s for s in steps}
    elements: list[dict[str, Any]] = []
    seen: set[str] = set()

    def visit(node_id: str) -> None:
        if node_id in seen:
            return
        seen.add(node_id)
        if node_id in premises:
            consumers = {str(s["operation"]) for s in steps if node_id in (s.get("premises") or ())}
            if premises[node_id].get("kind") == "diff_presence":
                fid = "diff_presence_verified"
            else:
                fid = ("literal_quote" if consumers and consumers <= QUOTE_CONSUMING_OPS
                       else premise_fidelity(premises[node_id].get("value")))
            elements.append({"kind": "premise", "id": node_id, "fidelity": fid,
                             "grade": "A" if fid in ("literal", "literal_quote", "diff_presence_verified") else "E",
                             "value": premises[node_id].get("value"),
                             "document_id": (premises[node_id].get("evidence") or {}).get("document_id")})
            return
        st = by_conc.get(node_id)
        if st is None:
            return
        op = str(st["operation"])
        elements.append({"kind": "step", "id": str(st.get("step_id")), "operation": op,
                         "grade": st.get("grade") or step_grade(op, proposed)})
        for p in st.get("premises") or ():
            visit(str(p))

    visit(conclusion_id)
    grade = weakest([e["grade"] for e in elements])
    weakest_links = [e for e in elements if e["grade"] == grade] if grade != "A" else []
    return {
        "grade": grade,
        "grade_label": GRADE_LABELS[grade],
        "guarantee": GRADE_GUARANTEES[grade],
        "weakest_links": weakest_links,
        "elements": elements,
        "proposed_operations": [op.describe() for op in proposed.values()],
        "policy": policy.describe(),
        "pass_allowed_by_grade": grade_at_least(grade, policy.pass_min_grade),
    }


# ---------------------------------------------------------------------------
# Grade E structured reason classification (read-only over verified receipts)
# ---------------------------------------------------------------------------

GRADE_E_REASON_CODES: tuple[str, ...] = (
    "owner_unclear",
    "event_unclear",
    "sign_unclear",
    "sign_read",
    "scale_declared",
    "unit_shared",
    "unit_quoted",
    "unit_inferred",
    "unit_converted",
    "unit_explicit_interpreted",
    "interpreted_number",
    "interpreted_boolean",
    "interpreted_category",
    "selector_alignment",
    "compound_unit_interpreted",
    "source_equality_check",
    "corroboration",
    "undetermined",
)


def _classify_grade_e_premise(premise_id: str, record: Mapping[str, Any]) -> dict[str, Any]:
    kind = str(record.get("kind") or "")
    value = record.get("value")
    unit = record.get("unit")
    concept = str(record.get("concept") or record.get("predicate") or "")
    up = record.get("unit_provenance")
    u_origin = str(up.get("origin") or "") if isinstance(up, Mapping) else str(up or "")
    checks = set(record.get("checks_passed") or ())
    ev = record.get("evidence") if isinstance(record.get("evidence"), Mapping) else {}
    quote = str(ev.get("quote") or "")
    doc_id = ev.get("document_id")

    code: str
    priority: str
    yes_no_basis: str | None = None

    unclear = next((c for c in ("owner_unclear", "event_unclear") if c in checks), None)
    if unclear and kind == "literal":
        code, priority = unclear, "high"
    elif "sign_unclear" in checks:
        code, priority = "sign_unclear", "high"
    elif record.get("scale") and u_origin != "inferred":
        code, priority = "scale_declared", "low"
    elif "sign_read_by_model" in checks and u_origin != "inferred":
        code, priority = "sign_read", "low"
    elif kind == "literal":
        if u_origin == "shared" or "shared_unit_span_bound" in checks:
            code, priority = "unit_shared", "low"
        elif u_origin == "quoted":
            code, priority = "unit_quoted", "low"
        elif u_origin == "inferred" or "unit_inferred" in checks:
            code, priority = "unit_inferred", "medium"
        else:
            code, priority = "undetermined", "medium"
    elif kind == "interpreted":
        if isinstance(value, bool):
            code, priority = "interpreted_boolean", "high"
            bb = record.get("boolean_basis")
            if bb in ("stated", "inferred", "not_mentioned", "not_examined"):
                yes_no_basis = str(bb)
            else:
                yes_no_basis = "not_mentioned" if record.get("diff_presence") == "absent" else "undetermined"
        elif isinstance(value, (int, float, Decimal)):
            if u_origin == "inferred" or "unit_inferred" in checks:
                code, priority = "unit_inferred", "medium"
            elif u_origin == "converted" or "unit_converted" in checks:
                code, priority = "unit_converted", "medium"
            elif u_origin == "explicit" or "unit_explicit" in checks:
                code = "unit_explicit_interpreted"
                priority = "low" if "value_correspondence" in checks else "medium"
            else:
                code, priority = "interpreted_number", "medium"
        elif isinstance(value, str):
            code, priority = "interpreted_category", "high"
        else:
            code, priority = "undetermined", "medium"
    else:
        code, priority = "undetermined", "medium"

    entry: dict[str, Any] = {
        "premise_id": premise_id,
        "code": code,
        "review_priority": priority,
        "concept": concept,
        "interpreted_value": value,
        "document_id": doc_id,
        "quote": quote,
    }
    if unit is not None:
        entry["interpreted_unit"] = unit
    if yes_no_basis is not None:
        entry["yes_no_basis"] = yes_no_basis
    if record.get("basis_note"):
        entry["basis_note"] = str(record["basis_note"])
    if record.get("boolean_basis") == "not_mentioned":
        entry["default_rule_id"] = record.get("default_rule_id")
    return entry


def classify_grade_e_reasons(
    *,
    conclusion_id: str,
    records: Mapping[str, Mapping[str, Any]],
    verified_steps: Sequence[Mapping[str, Any]],
    extra_reasons: Sequence[Mapping[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Return structured reasons explaining why a Grade-E derivation fell to E.

    Traverses only the ancestors of ``conclusion_id`` (premises, applicability
    facts, and steps) and classifies each Grade-E dependency without altering
    values, dispositions, or grades.
    """
    by_conc = {str(s["conclusion_id"]): s for s in verified_steps if s.get("conclusion_id") is not None}
    seen_nodes: set[str] = set()
    reasons: list[dict[str, Any]] = []

    def visit(node_id: str) -> None:
        if node_id in seen_nodes:
            return
        seen_nodes.add(node_id)
        if node_id in records:
            rec = records[node_id]
            if rec.get("grade") == "E":
                reasons.append(_classify_grade_e_premise(node_id, rec))
            return
        st = by_conc.get(node_id)
        if st is None:
            return
        details = st.get("details") if isinstance(st.get("details"), Mapping) else {}
        if details.get("unit_interpreted"):
            reasons.append({
                "step_id": str(st.get("step_id") or ""),
                "code": "compound_unit_interpreted",
                "review_priority": "medium",
                "concept": str(st.get("operation") or ""),
                "interpreted_value": st.get("recomputed_value"),
                "interpreted_unit": st.get("recomputed_unit"),
                "document_id": None,
                "quote": "",
            })
        if st.get("operation") == "is_present" and details.get("source_equality") is True:
            reasons.append({
                "step_id": str(st.get("step_id") or ""),
                "code": "source_equality_check",
                "review_priority": "medium",
                "concept": str(st.get("operation") or ""),
                "interpreted_value": st.get("recomputed_value"),
                "document_id": None,
                "quote": "",
            })
        for pid in st.get("premises") or ():
            visit(str(pid))
        for chk in st.get("applicability") or ():
            fid = chk.get("fact_id") if isinstance(chk, Mapping) else None
            if fid is not None:
                visit(str(fid))

    visit(str(conclusion_id))
    for item in extra_reasons:
        reasons.append(dict(item))
    return reasons
