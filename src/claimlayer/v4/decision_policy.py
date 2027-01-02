"""Layer 6: explicit application authorization; default decisions only inform."""
from __future__ import annotations
from dataclasses import dataclass
from decimal import Decimal
import math
from typing import Any, Mapping, Sequence
from .assurance import build_assurance
from ..semantic.models import digest
from .conclusions import offer_conclusion, prior_answer_for_review, resolve_objective
from .vocabulary import STANDARD_UNITS
from .contracts import GateResult, ContextBundle, TaskSpec, VerificationReceipt, DecisionReceipt
from .reconstruction import GRADES, grade_at_least


def _validate_threshold(name: str, value: float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{name} must be a number in [0, 1] or None')
    f = float(value)
    if not math.isfinite(f) or not 0.0 <= f <= 1.0:
        raise ValueError(f'{name} must be finite in [0, 1]')
    return round(f, 6)


@dataclass(frozen=True)
class ActionPolicy:
    policy_id: str
    version: str
    operation_id: str
    payload_digest: str
    accept_model_interpretation: bool
    context_digest: str
    pass_min_grade: str = 'B'
    require_full_claim_coverage: bool = True
    min_confidence_lower: float | None = None
    max_uncertainty_width: float | None = None
    escalate_on_unmentioned_assumptions: bool = False

    def __post_init__(self):
        if not all(isinstance(v,str) and v.strip() for v in (self.policy_id,self.version,self.operation_id,self.payload_digest,self.context_digest)):
            raise ValueError('An action policy must identify policy, version, operation and payload digest')
        if (type(self.accept_model_interpretation) is not bool
                or type(self.require_full_claim_coverage) is not bool
                or type(self.escalate_on_unmentioned_assumptions) is not bool
                or self.pass_min_grade not in GRADES):
            raise ValueError('Invalid action policy')
        object.__setattr__(self, 'min_confidence_lower', _validate_threshold('min_confidence_lower', self.min_confidence_lower))
        object.__setattr__(self, 'max_uncertainty_width', _validate_threshold('max_uncertainty_width', self.max_uncertainty_width))


def _extract_contradiction_witnesses(vp: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Collect verified Layer-3 premise witnesses backing formally contradicted goals."""
    by_id: dict[str, Mapping[str, Any]] = {}
    for rec in vp.get("evidence_checks") or ():
        if isinstance(rec, Mapping) and rec.get("claim_id") is not None:
            by_id[str(rec["claim_id"])] = rec

    witnesses: list[dict[str, Any]] = []
    for g in vp.get("goals") or ():
        if not isinstance(g, Mapping):
            continue
        if g.get("derivation_status") != "valid" or g.get("formal_comparison") != "contradicted":
            continue
        conc = g.get("conclusion") if isinstance(g.get("conclusion"), Mapping) else {}
        steps = [s for s in (g.get("verified_steps") or ()) if isinstance(s, Mapping)]
        by_conc = {str(s.get("conclusion_id")): s for s in steps if s.get("conclusion_id") is not None}

        leaf_ids: list[str] = []
        seen_leaves: set[str] = set()
        root_cid = conc.get("claim_id")
        if root_cid is not None and str(root_cid) in by_conc:
            stack = [str(root_cid)]
            visited_nodes: set[str] = set()
            while stack:
                node_id = stack.pop()
                if node_id in visited_nodes:
                    continue
                visited_nodes.add(node_id)
                st = by_conc.get(node_id)
                if st is not None:
                    # Push in reverse so earlier premises are visited first in LIFO stack
                    for pid in reversed([str(p) for p in (st.get("premises") or ())]):
                        stack.append(pid)
                elif node_id in by_id and node_id not in seen_leaves:
                    seen_leaves.add(node_id)
                    leaf_ids.append(node_id)
        if not leaf_ids:
            for st in steps:
                for raw_pid in st.get("premises") or ():
                    pid = str(raw_pid)
                    if pid in by_id and pid not in seen_leaves:
                        seen_leaves.add(pid)
                        leaf_ids.append(pid)

        for pid in (g.get('proof') or {}).get('applicability_leaves',[]):
            if pid in by_id and pid not in leaf_ids:
                leaf_ids.append(pid)
        grounded_premises: list[dict[str, Any]] = []
        for pid in leaf_ids:
            rec = by_id[pid]
            ev = rec.get("evidence") if isinstance(rec.get("evidence"), Mapping) else {}
            grounded_premises.append({
                "claim_id": pid,
                "kind": rec.get("kind"),
                "grade": rec.get("grade"),
                "value": rec.get("value"),
                "unit": rec.get("unit"),
                "unit_provenance": rec.get("unit_provenance"),
                "value_provenance": rec.get("value_provenance"),
                "entity": rec.get("entity"),
                "predicate": rec.get("predicate"),
                "document_id": ev.get("document_id"),
                "quote": ev.get("quote"),
            })
        rel = g.get("reliability") if isinstance(g.get("reliability"), Mapping) else {}
        witnesses.append({
            "goal_id": g.get("goal_id"),
            "grade": rel.get("grade"),
            "conclusion_value": conc.get("value"),
            "conclusion_unit": conc.get("unit"),
            "grounded_premises": grounded_premises,
        })
    return witnesses


_MAX_INLINE_QUOTE_LEN = 120


def _supporting_leaf_records(vp: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any]]]:
    """Return ordered, deduplicated (claim_id, evidence_check_record) pairs supporting all goals."""
    by_id: dict[str, Mapping[str, Any]] = {}
    for rec in vp.get("evidence_checks") or ():
        if isinstance(rec, Mapping) and rec.get("claim_id") is not None:
            by_id[str(rec["claim_id"])] = rec

    out: list[tuple[str, Mapping[str, Any]]] = []
    seen: set[str] = set()
    for g in vp.get("goals") or ():
        if not isinstance(g, Mapping):
            continue
        proof = g.get("proof") if isinstance(g.get("proof"), Mapping) else {}
        candidates: list[str] = []
        for key in ("operand_leaves", "applicability_leaves"):
            for pid in proof.get(key) or ():
                candidates.append(str(pid))
        if not candidates:
            for st in g.get("verified_steps") or ():
                if isinstance(st, Mapping):
                    for pid in st.get("premises") or ():
                        candidates.append(str(pid))
        for pid in candidates:
            if pid in by_id and pid not in seen:
                seen.add(pid)
                out.append((pid, by_id[pid]))
    return out


def _with_cited_rules(vp: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any]]]:
    """Attach to each reading the rule that says how to treat what the sources do not mention."""
    rules = {str(r.get("claim_id")): r.get("evidence") or {} for r in vp.get("evidence_checks") or () if isinstance(r, Mapping)}
    steps = [step for goal in vp.get("goals") or () for step in goal.get("verified_steps") or ()]
    out = []
    for pid, record in _supporting_leaf_records(vp):
        rule = rules.get(str(record.get("default_rule_id")))
        # The rule that uses a datum does not say what silence about it means. It cannot be its own authority,
        # and quoting the same passage twice, or a part of it, does not make two rules.
        own = rule and any(all(rule.get("document_id") == r.get("document_id") and str(rule.get("quote")) in str(r.get("quote"))
                               for r in (rules.get(str(source), {}) for source in step.get("rule_sources") or ()))
                           for step in steps if pid in {*map(str, step.get("premises") or ()),
                                                      *(str(c.get("fact_id")) for c in step.get("applicability") or ())})
        if rule and not own:
            record = {**record, "cited_rule": dict(quote=str(rule.get("quote") or "").strip(), document_id=rule.get("document_id"))}
        out.append((pid, record))
    return out


def _extract_quote_concept_pairs(vp: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Collect ordered quote -> concept pairs (with full quotes and values) for human verification."""
    pairs_out: list[dict[str, Any]] = []
    for pid, rec in _supporting_leaf_records(vp):
        ev = rec.get("evidence") if isinstance(rec.get("evidence"), Mapping) else {}
        quote = str(ev.get("quote") or "").strip()
        if not quote and rec.get("boolean_basis") != "not_mentioned":
            continue
        concept = rec.get("concept") or rec.get("predicate")
        entry: dict[str, Any] = {
            "claim_id": pid,
            "quote": quote,
            "concept": str(concept) if concept is not None else "",
            "entity": rec.get("entity"),
            "value": rec.get("value"),
            "unit": rec.get("unit"),
            "kind": rec.get("kind"),
            "document_id": ev.get("document_id"),
        }
        if rec.get("boolean_basis") is not None:
            entry["boolean_basis"] = rec.get("boolean_basis")
        pairs_out.append(entry)
    return pairs_out


def _summarize_premise_grounding(vp: Mapping[str, Any]) -> str:
    """Build a truthful per-premise summary from structured Gate checks (no hardcoded claims)."""
    verified_num_with_unit = 0
    verified_num_no_unit = 0
    verified_literal_text = 0
    inferred_or_shared_units = 0
    interpreted_by_model = 0

    for _, rec in _supporting_leaf_records(vp):
        kind = str(rec.get("kind") or "")
        if kind not in ("literal", "interpreted"):
            continue
        up = rec.get("unit_provenance")
        u_origin = str(up.get("origin") or "") if isinstance(up, Mapping) else str(up or "")
        checks = set(rec.get("checks_passed") or ())
        has_inferred_or_shared_unit = (
            u_origin in ("inferred", "shared", "quoted")
            or "unit_inferred" in checks
            or "shared_unit_span_bound" in checks
        )
        is_verified_literal = (
            rec.get("grade") == "A"
            or (rec.get("value_fixed_by_source") is True and not has_inferred_or_shared_unit)
        )
        if is_verified_literal:
            val = rec.get("value")
            unit = rec.get("unit")
            has_unit = unit is not None and str(unit).strip() != ""
            is_num = isinstance(val, (int, float, Decimal)) and not isinstance(val, bool)
            if is_num and has_unit:
                verified_num_with_unit += 1
            elif is_num:
                verified_num_no_unit += 1
            else:
                verified_literal_text += 1
        else:
            if has_inferred_or_shared_unit:
                inferred_or_shared_units += 1
            if kind == "interpreted" and rec.get("reclassified_by_gate") is None:
                interpreted_by_model += 1

    parts: list[str] = []
    if verified_num_with_unit:
        parts.append(
            "1 número y unidad comprobados en la fuente"
            if verified_num_with_unit == 1
            else f"{verified_num_with_unit} números y unidades comprobados en la fuente"
        )
    if verified_num_no_unit:
        parts.append(
            "1 número sin unidad comprobado en la fuente"
            if verified_num_no_unit == 1
            else f"{verified_num_no_unit} números sin unidad comprobados en la fuente"
        )
    if verified_literal_text:
        parts.append(
            "1 texto literal comprobado en la fuente"
            if verified_literal_text == 1
            else f"{verified_literal_text} textos literales comprobados en la fuente"
        )
    if inferred_or_shared_units:
        parts.append(
            "1 unidad deducida o compartida por el modelo"
            if inferred_or_shared_units == 1
            else f"{inferred_or_shared_units} unidades deducidas o compartidas por el modelo"
        )
    if interpreted_by_model:
        parts.append(
            "1 criterio interpretado por el modelo"
            if interpreted_by_model == 1
            else f"{interpreted_by_model} criterios interpretados por el modelo"
        )
    if not parts:
        return "Significado asignado por el modelo."
    verified_total = verified_num_with_unit + verified_num_no_unit + verified_literal_text
    if verified_total == 0 and inferred_or_shared_units == 0 and interpreted_by_model > 0:
        return f"{parts[0]} (sin datos literales comprobados en la fuente). Significado asignado por el modelo."
    return "; ".join(parts) + ". Significado asignado por el modelo."


def _format_review_disclosure(vp: Mapping[str, Any], semantic_review: str, review_context: str) -> str:
    review_text = {
        "no_objection": "Revisión semántica sin objeciones",
        "flagged": "Revisión semántica con objeciones",
        "failed": "Revisión semántica fallida",
        "not_assessed": "Revisión semántica no realizada",
    }.get(semantic_review, f"Revisión semántica: {semantic_review}")
    context_text = {
        "isolated": "en llamada aislada sin historial (isolated)",
        "shared": "en la misma conversación (shared)",
        "unknown": "en contexto no determinado (unknown)",
    }.get(review_context, f"en contexto {review_context}")
    base = _summarize_premise_grounding(vp)
    if semantic_review == "not_assessed":
        return f"{base} {review_text}."
    return f"{base} {review_text} {context_text}."


def _format_pair_value(value: Any, unit: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    unit_s = str(unit).strip() if unit is not None else ""
    return f"{value} {unit_s}".strip()


def _format_quote_concept_pairs(pairs: Sequence[Mapping[str, Any]]) -> str:
    items: list[str] = []
    for p in pairs:
        q = str(p.get("quote") or "").strip()
        c = str(p.get("concept") or "").strip()
        if not c:
            continue
        val_str = _format_pair_value(p.get("value"), p.get("unit"))
        pid = str(p.get("claim_id") or "")
        doc = str(p.get("document_id") or "").strip()
        if not q:
            ref_label = f"{pid} ({doc})" if pid and doc else (pid or doc or "sin cita")
            items.append(f"[{ref_label}, sin cita en la fuente] -> {c} = {val_str}")
        elif len(q) > _MAX_INLINE_QUOTE_LEN:
            ref_label = f"{pid} ({doc})" if pid and doc else (pid or doc)
            items.append(f"[{ref_label}, cita completa en quote_concept_pairs] -> {c} = {val_str}")
        else:
            items.append(f"«{q}» -> {c} = {val_str}")
    if not items:
        return ""
    return " Pares cita -> concepto: " + "; ".join(items) + "."


def _extract_unmentioned_assumptions(vp: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Collect all supporting premises declared as boolean_basis='not_mentioned'."""
    by_id: dict[str, Mapping[str, Any]] = {}
    for rec in vp.get("evidence_checks") or ():
        if isinstance(rec, Mapping) and rec.get("claim_id") is not None:
            by_id[str(rec["claim_id"])] = rec

    assumptions: list[dict[str, Any]] = []
    for pid, rec in _supporting_leaf_records(vp):
        if rec.get("boolean_basis") != "not_mentioned":
            continue
        ev = rec.get("evidence") if isinstance(rec.get("evidence"), Mapping) else {}
        rule_id = rec.get("default_rule_id")
        rule_rec = by_id.get(str(rule_id)) if rule_id is not None else None
        rule_ev = rule_rec.get("evidence") if isinstance(rule_rec, Mapping) and isinstance(rule_rec.get("evidence"), Mapping) else {}
        assumptions.append({
            "claim_id": pid,
            "concept": str(rec.get("concept") or rec.get("predicate") or ""),
            "entity": rec.get("entity"),
            "assumed_value": rec.get("value"),
            "document_id": ev.get("document_id"),
            "default_rule_id": str(rule_id) if rule_id is not None else None,
            "default_rule_document_id": rule_ev.get("document_id") if rule_rec is not None else None,
            "default_rule_quote": str(rule_ev.get("quote") or "") if rule_rec is not None else None,
            "rule_check_scope": "quote_exists_in_source_only" if rule_id is not None else "no_rule_cited",
        })
    return assumptions


def _format_unmentioned_assumptions(assumptions: Sequence[Mapping[str, Any]]) -> str:
    if not assumptions:
        return ""
    items: list[str] = []
    for a in assumptions:
        concept = str(a.get("concept") or a.get("claim_id") or "")
        val_str = _format_pair_value(a.get("assumed_value"), None)
        doc = str(a.get("document_id") or "").strip()
        where = f"no mencionado en {doc}" if doc else "no mencionado en la fuente"
        rule_id = a.get("default_rule_id")
        if rule_id:
            items.append(
                f"{concept} = {val_str} ({where}; regla citada [{rule_id}]: "
                "Gate comprueba que la cita existe en la fuente, no que autorice la suposición)"
            )
        else:
            items.append(f"{concept} = {val_str} ({where}; sin regla que lo autorice)")
    return " Resultado condicionado a suposiciones por datos no mencionados: " + "; ".join(items) + "."


_LEVEL_SUMMARY = {
    "demonstrated": "Demostrado con estas fuentes: Gate ha comprobado los datos, el cálculo y la comparación.",
    "cited": "Coherente con las fuentes citadas: Gate ha comprobado las citas y el cálculo. La lectura y la fórmula son del modelo.",
    "inferred": "Depende de deducciones del modelo: Gate ha comprobado las citas y el cálculo, no que las deducciones sean correctas.",
    "unconfirmed": "Pendiente de confirmar: el modelo no ha encontrado en los documentos los datos que se indican.",
    "open": "Sin comprobar: queda algo que las fuentes no resuelven.",
}
_NOT_EXAMINED_SUMMARY = " No examinado: si a los documentos les falta alguna regla o algún dato importante."


def format_assurance(assurance: Mapping[str, Any]) -> str:
    """One sentence for the level, then every item that sets it. No defect has a sentence of its own."""
    if assurance["contradicted"]:
        head = "Demostrado con estas fuentes: contradicen la respuesta."
    else:
        head = _LEVEL_SUMMARY[assurance["level"]]
    items: list[str] = []
    for item in assurance["pending"]:
        if item["link"] == "comparison":
            text = (f"Gate llega a otro resultado ({_format_pair_value(item.get('derived'), item.get('derived_unit'))} "
                    f"frente a {_format_pair_value(item.get('asserted'), item.get('asserted_unit'))})")
        elif item["link"] == "reading":
            text = f"{item.get('concept')} = {_format_pair_value(item.get('value'), item.get('unit'))}"
            if item["reason"] == "not_mentioned":
                text += " (la fuente no lo menciona)"
            elif item["reason"] == "not_examined":
                text += f" (la fuente dice que no se ha examinado: «{item['quote']}»)"
            elif item["reason"] == "unsettled":
                text += f" (la fuente no lo deja claro, «{item['quote']}»: {item['note']})"
            elif item["reason"] == "owner_unclear":
                text += f" (el modelo lo atribuye a {item['entity']}; la frase no lo dice)"
            elif item["reason"] == "other_value":
                text += f" (la fuente también dice «{item['quote']}»: {item['note']})"
            elif item["reason"] == "event_unclear":
                text += f" (el modelo lo sitúa en «{item['event']}»; la frase no lo dice)"
            elif item["reason"] == "unit_inferred":
                text += (f" (el modelo lee la unidad en «{item['unit_quote']}»)" if item.get("unit_quote")
                         else " (la unidad la ha deducido el modelo)")
            elif item["reason"] == "scale_undeclared":
                text += (f" (la fuente da la cifra «{item['left_out']['quote']}» y la respuesta no lo dice)" if item.get("left_out")
                         else " (la respuesta no dice esa escala; la supone el modelo)")
            elif item["reason"] == "unit_undeclared":
                text += " (la respuesta no dice esa unidad)"
            elif item["reason"] == "unit_left_out":
                text += " (la respuesta lleva una unidad o una escala que el modelo no ha declarado, y Gate no la ha comparado)"
            elif item["reason"] == "sign_unclear":
                text += " (en la fuente está entre paréntesis, que puede significar negativo)"
            elif item.get("note"):
                text += f" ({item['note']})"
        elif item["reason"] == "parts_missing":
            text = f"a la suma le falta «{item['quote']}»: {item['note']}"
        elif item["reason"] in ("objection", "input_missing"):
            text = f"{'la revisión objeta' if item['reason'] == 'objection' else 'falta un dato'}: {item['note']}"
        elif item["reason"] in ("rule_missing", "incomplete"):
            what = "falta una regla" if item["reason"] == "rule_missing" else "falta completar un dato"
            text = f"{what} para «{item['quote']}»: {item['note']}"
        else:
            text = item.get("note") or f"{item.get('operation')} (fórmula sin regla citada)"
        items.append(text.rstrip("."))
    unused = "; ".join(f"«{row['quote']}»" for row in assurance.get("unused") or ())
    scales = dict.fromkeys(f"«{i['scale']['quote']}» como × {i['scale']['factor']}" for i in assurance["items"] if i.get("scale"))
    units = dict.fromkeys(f"«{i['unit_quote']}» como {i['unit']}" for i in assurance["items"] if i["reason"] != "unit_inferred" and i.get("unit_quote"))
    ruled: dict[str, list[str]] = {}
    for item in assurance["items"]:
        if item["reason"] == "absent_by_rule":
            ruled.setdefault(item["cited_rule"]["quote"], []).append(str(item.get("concept")))
    rules = "".join(f" Ausente según la regla «{quote}»: {', '.join(names)}." for quote, names in ruled.items())
    same = dict.fromkeys(f"{i.get('concept')}" + (f" («{i['quote']}»)" if i.get("quote") else "")
                         for i in assurance["items"] if i["reason"] == "same_answer")
    rules += f" Gate ha repetido la cuenta con el otro valor y la respuesta no cambia: {'; '.join(same)}." if same else ""
    return (head + rules + (f" Unidad leída por el modelo: {'; '.join(units)}." if units else "") + (f" Escala leída por el modelo: {'; '.join(scales)}." if scales else "") + (" De ello depende: " + "; ".join(items) + "." if items else "")
            + (f" Consta, pero ninguna regla lo usa: {unused}." if unused else "") + _NOT_EXAMINED_SUMMARY)


def _build_human_summary(
    *,
    disposition: str,
    escalation_category: str | None,
    reasons: Sequence[str],
    vp: Mapping[str, Any],
    capacity_advisories: Sequence[Mapping[str, Any]],
    contradiction_witnesses: Sequence[Mapping[str, Any]] = (),
    assurance: Mapping[str, Any] | None = None,
) -> str:
    """Translate technical decision/verification codes into plain-language explanation."""
    if escalation_category == "capacity_limit":
        codes = [str(a.get("code") or "") for a in capacity_advisories if a.get("code")]
        suffix = f" ({', '.join(codes)})" if codes else ""
        return (
            f"No se emitió veredicto probatorio porque el verificador alcanzó un límite de capacidad configurado{suffix}. "
            "Revisa `capacity_advisory` / `capacity_remediation` para ampliar tokens, tiempo o alcance de fuentes."
        )
    if escalation_category == "infrastructure_error":
        return (
            "No se emitió veredicto probatorio porque el proveedor LLM no respondió o devolvió error de red/servicio."
        )
    if escalation_category == "planner_defect":
        issue_codes: list[str] = []
        for iss in [*vp.get("issues", ()), *vp.get("source_issues", ())]:
            c = str(iss.get("code") or "")
            if c and c not in issue_codes:
                issue_codes.append(c)
        for g in vp.get("goals", ()):
            for iss in g.get("issues", ()):
                c = str(iss.get("code") or "")
                if c and c not in issue_codes:
                    issue_codes.append(c)
        if any(c in ("EVENT_VALUE_MISMATCH", "VALUE_NOT_IN_EVIDENCE", "ENTITY_VALUE_CLAUSE_MISMATCH") for c in issue_codes):
            why = "el planificador no pudo vincular literalmente la cifra o atributo con la cláusula fuente citada"
        elif "INCOMPATIBLE_TARGET_DIMENSIONS" in issue_codes or "MISSING_COMPARISON_UNIT" in issue_codes:
            why = "el planificador propuso unidades o dimensiones incompatibles entre la meta y el cálculo"
        elif "FORMAL_TARGET_MISMATCH" in issue_codes or "IDENTITY_CHANGES_PROPOSITION" in issue_codes:
            why = "la derivación propuesta alteró sujeto, predicado o alcance respecto a la meta formal"
        else:
            why = "el planificador emitió una propuesta formal incompleta o inválida"
        code_hint = f" [{', '.join(issue_codes[:3])}]" if issue_codes else ""
        return (
            f"Escalado interno del verificador{code_hint}: {why}. "
            "Esto NO significa que la afirmación sea verdadera ni falsa; requiere reformulación o revisión humana."
        )
    if escalation_category == "insufficient_evidence":
        return (
            "Evidencia insuficiente o no concluyente en las fuentes aportadas para confirmar o refutar formalmente la afirmación."
        )
    if escalation_category == "confidence_threshold":
        return (
            "Los límites formales de confianza/incertidumbre no superaron el umbral configurado para aceptar el resultado."
        )
    if escalation_category == "unmentioned_assumptions":
        return (
            "Escalado por política: el resultado depende de criterios no mencionados en la fuente "
            "asumidos por el modelo (revisa `unmentioned_assumptions`)."
        )
    if escalation_category == "policy_requirement":
        return (
            f"No autorizado por la política de aplicación ({', '.join(reasons) or 'criterio de política no satisfecho'})."
        )
    if disposition in ("INFORM", "PASS"):
        if assurance is None:
            return "Verificación formal completada en modo informativo."
        base = format_assurance(assurance)
        if not any(i["reason"] in ("contradicted", "disagreement", "different_currency") for i in assurance["items"]):
            return base
        snippets: list[str] = []
        for gp in (gp for w in contradiction_witnesses for gp in w.get("grounded_premises") or ()):
            q = str(gp.get("quote") or "").strip()
            val_str = _format_pair_value(gp.get("value"), gp.get("unit")) if gp.get("value") is not None else ""
            quoted = f"«{q[:140] + '...' if len(q) > 140 else q}»" if q else ""
            if val_str or quoted:
                snippets.append(f"{val_str} ({quoted})" if val_str and quoted else val_str or quoted)
        return f"{base} Premisas citadas: {'; '.join(snippets[:2])}." if snippets else base
    return f"Resultado '{disposition}' ({', '.join(reasons)})."


def answer_resolution(vp, disposition, progress, state):
    """Separate the submitted assertion from a qualified, independently reproduced alternative."""
    response = dict(status='review_required', candidate=None, automatically_substituted=False)
    goals = vp.get('goals',[])
    if (disposition!='INFORM' or vp.get('derivation_status')!='valid'
            or vp.get('semantic_review')!='no_objection' or len(goals)!=1
            or vp.get('unmet_inputs') and state and state['response_kind'] in ('answer','question')):
        return response
    g = goals[0]
    response['submitted'] = g['target']
    response['precision'] = g.get('precision')
    if state and state['response_kind']=='question' and g.get('proof_verdict')=='derived':
        response['status']='derived'
        return response
    if g['formal_comparison']=='satisfied':
        response['status']='supported'
        return response
    if g['formal_comparison']!='contradicted':
        return response
    response['status']='refuted'
    if (not state or state['response_kind']!='answer' or not progress
            or progress['answer_goals']!=[g['goal_id']] or g['target']['conditions']
            or g['target']['polarity']!=1):
        return response
    checks = progress['checks']
    repeated = (not vp.get('unmet_inputs') and all(c['status']=='rechecked' for c in progress.get('repair_checks',[]))
                and any(c['kind']=='result' and c['current_id']==g['goal_id'] for c in checks)
                and all(c['status']=='rechecked' for c in checks))
    response['candidate'] = dict(conclusion=g['conclusion'], grade=(g.get('reliability') or {}).get('grade'),
                                 assumptions=g['assumptions'], reproduced=repeated, review_required=True)
    response['status'] = ('rounding_review' if (g.get('precision') or {}).get('relation')=='compatible_if_rounded'
                          else 'reproduced_discrepancy' if repeated else 'unconfirmed_discrepancy')
    return response


def decide(context: ContextBundle, task: TaskSpec | None, verification: VerificationReceipt, *,
           previous_result: GateResult | None = None, unit_registry=STANDARD_UNITS,
           action_policy: ActionPolicy | None = None, operation: Mapping[str,Any] | None = None,
           infrastructure: bool = False,
           capacity_limit: bool = False,
           capacity_advisories: Sequence[Mapping[str, Any]] = (),
           min_confidence_lower: float | None = None,
           max_uncertainty_width: float | None = None,
           escalate_on_unmentioned_assumptions: bool = False) -> DecisionReceipt:
    eff_min_lower = action_policy.min_confidence_lower if (action_policy is not None and action_policy.min_confidence_lower is not None) else _validate_threshold('min_confidence_lower', min_confidence_lower)
    eff_max_width = action_policy.max_uncertainty_width if (action_policy is not None and action_policy.max_uncertainty_width is not None) else _validate_threshold('max_uncertainty_width', max_uncertainty_width)
    eff_escalate_unmentioned = bool(
        escalate_on_unmentioned_assumptions
        or (action_policy is not None and action_policy.escalate_on_unmentioned_assumptions)
    )

    vp=verification.payload;goals=vp.get('goals',[]);reasons=[]
    coverage=(task.payload.get('claim_coverage') if task is not None else None) or {}
    active_iv=vp.get('empirical_confidence_interval') or vp.get('confidence_interval')
    disposition='INFORM';authorized=False;scope='report';escalation_category=None
    dependencies_current=verification.depends_on(context) and (task is None or verification.depends_on(task))
    state=context.payload.get('continuity')
    progress=vp.get('objective_progress')
    flagged=vp.get('semantic_review')=='flagged'
    if state and not progress:
        progress=dict(key=state['key'],turn=state['turn'],status='open',answer_goals=[],
                      checks=[dict(obligation_id=i['obligation_id'],kind=i['kind'],category=i['category'],status='open',current_id=None)
                              for i in state['prior']])
    if not dependencies_current:
        disposition='ESCALATE';escalation_category='stale_snapshot';reasons.append('VERIFICATION_SNAPSHOT_NOT_CURRENT')
    elif infrastructure:
        disposition='ESCALATE';escalation_category='infrastructure_error';reasons.append('PROVIDER_ERROR')
    elif capacity_limit:
        disposition='ESCALATE';escalation_category='capacity_limit';reasons.append('CAPACITY_LIMIT_EXCEEDED')
    elif vp.get('semantic_review')=='failed' or flagged and (action_policy is not None or vp['derivation_status']!='valid'):
        disposition='ESCALATE';escalation_category='planner_defect';reasons.append('SEMANTIC_REVIEW_UNRESOLVED')
    elif vp['derivation_status']=='incomplete':
        has_missing_premises = any(bool(g.get('missing_premises')) for g in goals)
        has_goal_issues = any(bool(g.get('issues')) for g in goals) or bool(vp.get('issues'))
        if (vp.get('source_issues') or (has_goal_issues and not has_missing_premises)
                or any(g.get('proof_verdict')=='unverified' for g in goals)):
            disposition='ESCALATE';escalation_category='planner_defect';reasons.append('PLANNER_OR_FORMAL_DEFECT')
        else:
            disposition='ESCALATE';escalation_category='insufficient_evidence';reasons.append('INSUFFICIENT_EVIDENCE_IN_CORPUS')
            for g in goals:
                for mp in (g.get('missing_premises') or ()):
                    if not isinstance(mp, Mapping):
                        continue
                    if mp.get('role') == 'pending_formal_obligations':
                        for ob in (mp.get('obligations') or ()):
                            if isinstance(ob, Mapping):
                                for code in (ob.get('reasons') or ()):
                                    cs = str(code)
                                    if cs and cs not in reasons:
                                        reasons.append(cs)
                    elif mp.get('role') == 'formal_obligation':
                        for code in str(mp.get('description') or '').split(';'):
                            cs = code.strip()
                            if cs and cs not in reasons:
                                reasons.append(cs)
    elif vp['derivation_status']!='valid':
        disposition='ESCALATE';escalation_category='planner_defect';reasons.append('PLANNER_OR_FORMAL_DEFECT')
    elif action_policy is not None and vp.get('unmet_inputs') and state and state['response_kind'] in ('answer','question'):
        disposition='ESCALATE'
        escalation_category='insufficient_evidence'
        reasons.append('UNMET_SOURCE_REQUIREMENTS')
    elif not flagged and not vp.get('unmet_inputs') and state and progress['status']!='fulfilled' and all(g['formal_comparison']=='satisfied' for g in goals):
        disposition='ESCALATE';escalation_category='objective_unresolved';reasons.append('OPEN_PROOF_OBLIGATIONS')
    elif action_policy is None:
        threshold_breaches=[]
        if active_iv is not None:
            has_contradiction=any(g.get('formal_comparison')=='contradicted' for g in goals)
            directional_certainty=(round(1.0-float(active_iv['upper']),6) if has_contradiction else float(active_iv['lower']))
            if eff_min_lower is not None and directional_certainty<eff_min_lower:
                threshold_breaches.append('CONFIDENCE_LOWER_BELOW_THRESHOLD')
            if eff_max_width is not None and float(active_iv['width'])>eff_max_width:
                threshold_breaches.append('UNCERTAINTY_WIDTH_ABOVE_THRESHOLD')
        if threshold_breaches:
            disposition='ESCALATE';escalation_category='confidence_threshold';reasons.extend(threshold_breaches)
        else:
            reasons.append('INFORMATION_ONLY_NO_ACTION_POLICY')
    else:
        scope='action'
        non_conf_reasons=[]
        conf_reasons=[]
        if action_policy.context_digest!=context.content_digest:non_conf_reasons.append('POLICY_SNAPSHOT_MISMATCH')
        if not action_policy.accept_model_interpretation:non_conf_reasons.append('MODEL_INTERPRETATION_NOT_ACCEPTED')
        if not operation or operation.get('operation_id')!=action_policy.operation_id or digest(operation.get('payload'))!=action_policy.payload_digest:
            non_conf_reasons.append('ACTION_PAYLOAD_NOT_BOUND_TO_POLICY')
        if not goals or any(g['formal_comparison']!='satisfied' for g in goals):non_conf_reasons.append('ACTION_REQUIRES_ALL_GOALS_SATISFIED')
        if any(not g.get('reliability') or not grade_at_least(g['reliability']['grade'],action_policy.pass_min_grade) for g in goals):
            non_conf_reasons.append('EXECUTION_GRADE_BELOW_POLICY')
        if any(g.get('target',{}).get('conditions') for g in goals):
            non_conf_reasons.append('CONDITIONAL_PROOF_REQUIRES_DISCHARGE')
        if action_policy.require_full_claim_coverage and not coverage.get('complete',False):
            non_conf_reasons.append('CLAIM_COVERAGE_INCOMPLETE')
        if active_iv is not None:
            if eff_min_lower is not None and float(active_iv['lower'])<eff_min_lower:
                conf_reasons.append('CONFIDENCE_LOWER_BELOW_THRESHOLD')
            if eff_max_width is not None and float(active_iv['width'])>eff_max_width:
                conf_reasons.append('UNCERTAINTY_WIDTH_ABOVE_THRESHOLD')
        reasons=[*non_conf_reasons,*conf_reasons]
        authorized=not reasons;disposition='PASS' if authorized else 'ESCALATE'
        if authorized:reasons.append('EXPLICIT_ACTION_POLICY_SATISFIED')
        else:escalation_category='policy_requirement' if non_conf_reasons else 'confidence_threshold'
    witnesses = _extract_contradiction_witnesses(vp)
    quote_concept_pairs = _extract_quote_concept_pairs(vp)
    unmentioned_assumptions = _extract_unmentioned_assumptions(vp)
    if eff_escalate_unmentioned and unmentioned_assumptions and disposition in ('INFORM', 'PASS'):
        disposition = 'ESCALATE'
        authorized = False
        escalation_category = 'unmentioned_assumptions'
        reasons.append('UNMENTIONED_ASSUMPTIONS_REQUIRE_REVIEW')
    is_question = bool(state and state['response_kind'] == 'question')
    unmet = (vp.get('unmet_inputs') or ()) if state and state['response_kind'] in ('answer','question') else ()
    assurance = (build_assurance(goals, _with_cited_rules(vp), challenged=vp.get('challenged') or (), unused=vp.get('unused') or (),
                                 without_effect=vp.get('readings_without_effect') or (),
                                 objections=(vp.get('review_findings') or ()) if flagged else (),
                                 unmet=unmet,
                                 is_question=is_question)
                 if disposition in ('INFORM', 'PASS') and vp['derivation_status'] == 'valid' else None)
    semantic_review_val = vp.get('semantic_review', 'not_assessed')
    review_context_val = vp.get('review_context', 'unknown')
    if review_context_val not in ('isolated', 'shared', 'unknown'):
        review_context_val = 'unknown'
    payload=dict(disposition=disposition,escalation_category=escalation_category,authorized=authorized,scope=scope,reasons=reasons,
                 confidence_interval=vp.get('confidence_interval'),
                 empirical_confidence_interval=vp.get('empirical_confidence_interval'),
                 confidence_thresholds=dict(min_confidence_lower=eff_min_lower,max_uncertainty_width=eff_max_width),
                 policy=action_policy.__dict__ if action_policy else None,
                 operation_digest=digest(operation) if operation is not None else None,
                 context_digest=context.content_digest,verification_digest=verification.content_digest,
                 interpretation='model_proposed' if task is not None else 'not_available',
                 capacity_advisory=[dict(item) for item in capacity_advisories],
                 contradiction_witnesses=witnesses,
                 quote_concept_pairs=quote_concept_pairs,
                 unmentioned_assumptions=unmentioned_assumptions,
                 conditioned_on_assumptions=bool(unmentioned_assumptions),
                 assurance=assurance,
                 human_summary=_build_human_summary(
                     disposition=disposition,
                     escalation_category=escalation_category,
                     reasons=reasons,
                     vp=vp,
                     capacity_advisories=capacity_advisories,
                     contradiction_witnesses=witnesses,
                     assurance=assurance,
                 ),
                 claim_coverage=dict(complete=coverage.get('complete'),coverage_ratio=coverage.get('coverage_ratio'),
                                     uncovered_spans=[sp['text'] for sp in coverage.get('uncovered_spans',[])]) if coverage else None,
                 presentation=('Formal result for the model-structured goals and explicit premises; original-language interpretation is not certified by the core'
                               + (f"; parts of the claim not covered by any goal: {[sp['text'] for sp in coverage.get('uncovered_spans',[])]}" if coverage.get('uncovered_spans') else '')))
    interpretations = sorted({item for g in vp.get('goals', []) for item in g.get('assumptions', [])
                              if isinstance(item, str) and item.startswith(('unit_inferred_by_model:', 'unit_shared_by_model:', 'unit_quoted_by_model:', 'compound_unit_interpreted_by_model:'))})
    if is_question and disposition=='INFORM':
        payload['human_summary'] = ('Cálculo de la pregunta original bajo las premisas citadas. No hay un valor afirmado que contrastar. '
                                    + payload['human_summary'])
    payload['semantic_review']=semantic_review_val
    payload['review_context']=review_context_val
    if disposition in ('INFORM', 'PASS'):
        payload['human_summary'] += " " + _format_review_disclosure(vp, semantic_review_val, review_context_val)
        payload['human_summary'] += _format_unmentioned_assumptions(unmentioned_assumptions)
        payload['human_summary'] += _format_quote_concept_pairs(quote_concept_pairs)
    elif unmentioned_assumptions:
        payload['human_summary'] += _format_unmentioned_assumptions(unmentioned_assumptions)
    payload['claim_assessment']=('review_required' if unmet or vp.get('semantic_review') in ('failed','flagged')
                                 else 'partial' if not coverage.get('complete') else 'all_spans_covered')
    payload['proof_verdicts'] = [
        dict(goal_id=g.get('goal_id'), verdict=g.get('proof_verdict','unverified'),
             hypotheses=(g.get('target') or {}).get('conditions', [])) for g in goals
    ]
    # Keep a disputed assertion distinct from the independently derived value.
    payload['response_status'] = 'review_required'
    payload['discrepancies'] = []
    if disposition == 'INFORM' and vp['derivation_status'] == 'valid' and goals:
        payload['discrepancies'] = [
            dict(goal_id=g.get('goal_id'), asserted=(g.get('target') or {}).get('value'), derived=g.get('conclusion'),
                 grade=(g.get('reliability') or {}).get('grade'))
            for g in goals if g['formal_comparison']=='contradicted' and g.get('conclusion')]
        # The claim made to the reader is the level of the whole chain, not the comparison alone.
        payload['response_status'] = 'refuted' if assurance['contradicted'] else assurance['level']
    if state:
        payload['objective_progress']=progress
    payload['answer_resolution']=answer_resolution(vp,disposition,progress,state)
    conclusion, check = offer_conclusion(previous_result, context, verification, payload, unit_registry)
    payload['gate_conclusion'] = conclusion
    payload['conclusion_check'] = check
    if state:
        payload['objective_resolution'] = resolve_objective(previous_result, context, verification, payload, unit_registry)
    retained = prior_answer_for_review(previous_result,context,verification,payload)
    if retained:
        payload['prior_answer_for_review'] = retained
        payload['human_summary'] += (
            " Se refutó el motivo de la abstención. Se conserva el cálculo anterior para revisión humana. "
            "Este turno no volvió a demostrar el cálculo.")
    if conclusion:
        answer = conclusion['answer']
        quantity = f"{answer['value']} {answer.get('unit') or ''}".strip()
        payload['human_summary'] += (
            f" Deltoryx obtuvo {quantity} en dos derivaciones de la misma pregunta "
            f"(grado {conclusion['grade']}). La conclusión depende de las fuentes y su interpretación. "
            "Requiere revisión humana.")
    payload['unit_interpretations'] = interpretations
    if interpretations:
        payload['human_summary'] += " Unidades interpretadas por el modelo: " + ", ".join(interpretations) + "."
    return DecisionReceipt.create(payload,producer=dict(component='decision_policy',version='policy-3'),
                                   parents=[context,verification]+([task] if task else []))


def decision_is_current(decision: DecisionReceipt, context: ContextBundle, verification: VerificationReceipt,
                        operation: Mapping[str,Any] | None = None,
                        action_policy: ActionPolicy | None = None) -> bool:
    p=decision.payload
    if p['authorized'] and (action_policy is None or p['policy']!=action_policy.__dict__):
        return False
    return (verification.depends_on(context) and decision.depends_on(context) and decision.depends_on(verification)
            and p['context_digest']==context.content_digest and p['verification_digest']==verification.content_digest
            and p['operation_digest']==(digest(operation) if operation is not None else None))
