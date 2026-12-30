"""Check references, local quantity spans and competing bindings.
The model owns semantic labels and inferred units.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
import re
from typing import Any, Mapping, Sequence
import unicodedata

from ..semantic.models import EvidenceRef, SourceDocument
from .fidelity import (
    FidelityFinding,
    _date_marker_present,
    _extract_typed_v4_quantity_details,
    base_quantities_equivalent,
    check_clause_boundary_completeness,
    enclosing_sentence,
)
from .normalizers import normalize_date_token, normalize_separator_number
from .operations import CANONICAL_WEEKDAYS_EN, CANONICAL_WEEKDAYS_ES, normalize_weekday
from .spans import locate_quote
from .vocabulary import STANDARD_UNITS, Unit, UnitRegistry, UnmappedProposal, label_key

_FORBIDDEN_SOURCE_IDS: frozenset[str] = frozenset({
    "claim",
    "afirmacion",
    "afirmación",
    "user_claim",
    "hypothesis",
    "system_clock",
    "clock",
    "today",
    "hoy",
    "now",
    "external",
    "none",
    "null",
})

_FUNCTION_STOPWORDS: frozenset[str] = frozenset({
    # Spanish function words
    "el", "la", "los", "las", "un", "una", "unos", "unas", "lo", "al", "del",
    "de", "a", "en", "por", "para", "con", "sin", "sobre", "entre", "hacia", "hasta", "desde",
    "su", "sus", "mi", "mis", "tu", "tus", "nuestro", "nuestra", "nuestros", "nuestras",
    "este", "esta", "estos", "estas", "ese", "esa", "esos", "esas", "aquel", "aquella",
    "le", "les", "se", "me", "te", "nos", "ella", "ellas", "ellos", "yo",
    "y", "e", "o", "u", "pero", "que", "como", "cuando", "donde",
    "es", "son", "fue", "fueron", "era", "eran", "ser", "esta", "estan", "estuvo", "ha", "han",
    # English function words
    "the", "an", "of", "in", "on", "at", "to", "for", "with", "without", "by", "from", "into", "onto",
    "his", "her", "their", "its", "my", "our", "your", "this", "that", "these", "those",
    "she", "he", "they", "it", "we", "you", "me", "him", "them",
    "and", "or", "but", "while", "whereas", "as", "when", "where",
    "is", "are", "was", "were", "be", "been", "being", "has", "have", "had",
})

_ANAPHORIC_ANCHOR_TOKENS: frozenset[str] = frozenset({
    "eso", "ello", "esto", "aquello", "entonces", "that", "it", "this", "then",
})

_CARDINAL_WORDS: dict[str, int] = {
    # Spanish 0..30 + round numbers (exclude bare indefinite articles 'un'/'una' except in unit phrases)
    "cero": 0, "uno": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5,
    "seis": 6, "siete": 7, "ocho": 8, "nueve": 9, "diez": 10, "once": 11, "doce": 12,
    "trece": 13, "catorce": 14, "quince": 15, "dieciseis": 16, "diecisiete": 17,
    "dieciocho": 18, "diecinueve": 19, "veinte": 20, "veintiuno": 21, "veintidos": 22,
    "veintitres": 23, "veinticuatro": 24, "veinticinco": 25, "veintiseis": 26,
    "veintisiete": 27, "veintiocho": 28, "veintinueve": 29, "treinta": 30,
    "cuarenta": 40, "cincuenta": 50, "sesenta": 60, "setenta": 70, "ochenta": 80,
    "noventa": 90, "cien": 100, "ciento": 100, "mil": 1000,
    # English 0..30 + round numbers
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
    "hundred": 100, "thousand": 1000,
}

_UNIT_ARTICLE_ONE_RE = re.compile(
    r"\b(?:un|una)\s+(?:dia|dias|semana|semanas|mes|meses|ano|anos|hora|horas)\b",
    re.IGNORECASE,
)

_EXPLICIT_ANCHOR_ES_RE = re.compile(
    r"\b(?:antes|despu[eé]s|previo|previa|posterior|a\s+partir)\s+(?:de(?:l)?|a)\s+(?P<anchor>[^.,;!?]+)",
    re.IGNORECASE,
)

_EXPLICIT_ANCHOR_EN_RE = re.compile(
    r"\b(?:before|after|prior\s+to|following|from)\s+(?P<anchor>[^.,;!?]+)",
    re.IGNORECASE,
)

_CLAUSE_NUM_RE = re.compile(
    r"(?<![0-9.,])[-+]?(?:\d{1,3}(?:[.\s\u00a0\u202f\u2009\u2007]\d{3})+,\d+|\d{1,3}(?:[\u00a0\u202f\u2009\u2007]\d{3})+(?:\.\d+)?|\d+(?:,\d{3})+(?:\.\d+)?|\d{1,3}(?:\.\d{3})+|\d+,\d{1,2}|\d+(?:\.\d+)?)(?![0-9.,])"
)
_ASCII_SPACE_GROUPED_CLAUSE_NUM_RE = re.compile(
    r"(?<![0-9.,])[-+]?\d{1,3}(?: \d{3})+(?:\.\d+)?(?![0-9.,])"
)

_LEGAL_SUFFIX_SPLIT_RE = re.compile(r"^(?:S\.?\s*A\.?|S\.?\s*L\.?|Inc\.?|LLC|Ltd\.?)\b", re.IGNORECASE)

_WEEKDAY_TOKEN_FIND_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]+")


def _fold_accents(text: str) -> str:
    norm = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in norm if unicodedata.category(ch) != "Mn")


def _content_tokens(text: str) -> tuple[str, ...]:
    folded = _fold_accents(text or "").casefold()
    raw_tokens = re.findall(r"[a-z0-9]+", folded)
    return tuple(tok for tok in raw_tokens if tok not in _FUNCTION_STOPWORDS and len(tok) >= 2)


def _all_word_tokens(text: str) -> tuple[str, ...]:
    folded = _fold_accents(text or "").casefold()
    return tuple(re.findall(r"[a-z0-9]+", folded))


_BARELY_NUMERIC_TAIL_RE = re.compile(
    r"^\s*(?:[-+$€£]?\d|(?:USD|EUR|GBP|CAD)\s+\d)",
    re.IGNORECASE,
)
_CLAUSE_VERB_RE = re.compile(
    r"\b(?:is|was|are|were|be|has|have|had|contains?|weigh(?:s|ed)?|measur(?:es?|ed)|earns?|earned|"
    r"es|fue|son|eran|tiene|tienen|pesa|mide|gana)\b",
    re.IGNORECASE,
)


def _is_coordinated_value_fragment(fragment: str) -> bool:
    """Keep '11.2 m and 13.4 m' or '$500 and $600' in one clause when the tail has no own verb/subject."""
    s = (fragment or "").strip()
    if not s or not any(ch.isdigit() for ch in s):
        return False
    if _CLAUSE_VERB_RE.search(s):
        return False
    if not _BARELY_NUMERIC_TAIL_RE.match(s):
        return False
    alpha_words = [w for w in re.findall(r"[a-zA-ZÀ-ÿ]+", s) if w.lower() not in _FUNCTION_STOPWORDS]
    return len(alpha_words) <= 2


def _split_clauses(text: str) -> list[str]:
    """Split prose into elementary clauses without breaking inside formatted numbers, legal suffixes, or coordinated values."""
    if not text or not text.strip():
        return []
    # First split on sentence boundaries (. ! ? ; \n) while preserving decimal dots and legal abbreviations like S.A./S.L.
    n = len(text)
    segments: list[str] = []
    start = 0
    for i, ch in enumerate(text):
        if ch in ";!?\n":
            seg = text[start:i].strip()
            if seg:
                segments.append(seg)
            start = i + 1
        elif ch == ".":
            prev_ch = text[i - 1] if i > 0 else ""
            next_ch = text[i + 1] if i + 1 < n else ""
            if prev_ch.isdigit() and next_ch.isdigit():
                continue
            # Keep short abbreviations such as S.A. / S.L. / p.a. intact when followed without space or inside word
            if next_ch.isalpha():
                continue
            seg = text[start:i].strip()
            if seg:
                segments.append(seg)
            start = i + 1
        elif ch == ",":
            prev_ch = text[i - 1] if i > 0 else ""
            next_ch = text[i + 1] if i + 1 < n else ""
            if prev_ch.isdigit() and next_ch.isdigit():
                continue
            tail = text[i + 1 :].lstrip()
            if _LEGAL_SUFFIX_SPLIT_RE.match(tail):
                continue
            seg = text[start:i].strip()
            if seg:
                segments.append(seg)
            start = i + 1
    tail_seg = text[start:].strip()
    if tail_seg:
        segments.append(tail_seg)

    # Second pass: split coordinating clause conjunctions (y / e / pero / mientras / aunque / and / but / while / whereas),
    # keeping coordinated numeric values like '11.2 m and 13.4 m' attached to their clause.
    clauses: list[str] = []
    conj_pat = re.compile(r"(\s+(?:y|e|pero|mientras|aunque|and|but|while|whereas)\s+)", re.IGNORECASE)
    for seg in segments:
        pieces = conj_pat.split(seg)
        cur = pieces[0].strip()
        i = 1
        while i + 1 < len(pieces):
            sep = pieces[i]
            nxt = pieces[i + 1].strip()
            if _is_coordinated_value_fragment(nxt) and cur:
                cur = f"{cur}{sep}{nxt}"
            else:
                if cur:
                    clauses.append(cur)
                cur = nxt
            i += 2
        if cur:
            clauses.append(cur)
    return clauses


def _preceding_block_header_tokens(doc_text: str, span_start: int) -> set[str]:
    """Return content tokens from an immediately preceding colon-terminated list/table header line."""
    if not doc_text or span_start <= 0:
        return set()
    prefix = doc_text[:span_start]
    prev_lines = prefix.splitlines()
    if prev_lines and not prefix.endswith("\n"):
        prev_lines = prev_lines[:-1]
    for raw_line in reversed(prev_lines[-10:]):
        line = raw_line.strip()
        if not line:
            continue
        if line.endswith(":"):
            return set(_content_tokens(line))
        if len(line) > 260:
            break
    return set()


def _locate_span_in_doc(doc_text: str, quote: str) -> tuple[int, int, str] | None:
    q = (quote or "").strip()
    if not q:
        return None
    idx = doc_text.find(q)
    if idx >= 0:
        return idx, idx + len(q), doc_text[idx : idx + len(q)]
    span = locate_quote(doc_text, q, min_chars=min(4, len(q)))
    if span is not None:
        st, en = span
        return st, en, doc_text[st:en]
    tokens = [re.escape(tok) for tok in q.split()]
    if tokens:
        m = re.search(r"\s+".join(tokens), doc_text, flags=re.IGNORECASE)
        if m:
            return m.start(), m.end(), m.group(0)
    return None


def _extract_clause_numbers(clause_text: str) -> list[tuple[Decimal, str]]:
    """Extract `(absolute_or_signed_decimal, raw_token)` values from digits and small cardinal words."""
    found: list[tuple[Decimal, str]] = []
    for m in _CLAUSE_NUM_RE.finditer(clause_text):
        raw = m.group(0)
        norm = normalize_separator_number(raw)
        if norm is not None:
            try:
                found.append((Decimal(norm), raw))
            except InvalidOperation:
                pass
        # Also support European thousands dot notation (e.g. '1.250' -> 1250) when no comma is present
        unsigned = raw.lstrip("+-")
        if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", unsigned):
            sign = -1 if raw.startswith("-") else 1
            try:
                found.append((Decimal(unsigned.replace(".", "")) * sign, raw))
            except InvalidOperation:
                pass
    # Also emit ASCII-space 3-digit grouped numbers (e.g. 'platelets of 167 000' -> 167000)
    seen_vals = {(v, r) for v, r in found}
    for m in _ASCII_SPACE_GROUPED_CLAUSE_NUM_RE.finditer(clause_text):
        raw = m.group(0)
        norm = normalize_separator_number(raw)
        if norm is None:
            continue
        try:
            entry = (Decimal(norm), raw)
        except InvalidOperation:
            continue
        if entry not in seen_vals:
            found.append(entry)
            seen_vals.add(entry)
    # Small cardinal words (e.g. 'dos' -> 2, 'two' -> 2, 'un día' -> 1)
    folded = _fold_accents(clause_text).casefold()
    for m in re.finditer(r"\b[a-z]+\b", folded):
        word = m.group(0)
        if word in _CARDINAL_WORDS:
            found.append((Decimal(_CARDINAL_WORDS[word]), word))
    for m in _UNIT_ARTICLE_ONE_RE.finditer(folded):
        found.append((Decimal(1), m.group(0)))
    return found


def _extract_clause_weekdays(clause_text: str) -> list[tuple[int, str, str]]:
    """Return `[(index_0_to_6, canonical_es, matched_token)]` for weekday words in *clause_text*."""
    out: list[tuple[int, str, str]] = []
    for m in _WEEKDAY_TOKEN_FIND_RE.finditer(clause_text):
        tok = m.group(0)
        if len(tok) <= 3:
            # Skip short abbreviations in free prose to avoid 'mar' / 'sat' / 'sun' false positives
            continue
        norm = normalize_weekday(tok)
        if norm is not None:
            out.append((norm[0], norm[1], tok))
    return out


def _extract_explicit_anchor_phrase(clause_text: str) -> dict[str, Any] | None:
    """Extract an explicit relative-anchor phrase (e.g. 'su cumpleaños') from a clause."""
    for pat in (_EXPLICIT_ANCHOR_ES_RE, _EXPLICIT_ANCHOR_EN_RE):
        m = pat.search(clause_text or "")
        if not m:
            continue
        raw_anchor = m.group("anchor").strip(" .,:;\"'")
        tokens = tuple(t for t in _content_tokens(raw_anchor) if t not in _ANAPHORIC_ANCHOR_TOKENS)
        if not tokens:
            return None
        return {"phrase": raw_anchor, "tokens": tokens}
    return None


def _quantity_spans(text: str, registry: UnitRegistry):
    """Include cardinal words immediately followed by registered unit tokens."""
    details, occupied = _extract_typed_v4_quantity_details(text, registry)
    words = list(re.finditer(r"[^\W\d_]+", text))
    for first, second in zip(words, words[1:]):
        number = _CARDINAL_WORDS.get(_fold_accents(first.group()).casefold())
        if number is None or not text[first.end():second.start()].isspace():
            continue
        if any(lo < second.end() and hi > first.start() for lo, hi in occupied):
            continue
        try:
            unit = registry.lookup(second.group())
        except UnmappedProposal:
            continue
        factor = Decimal(unit.factor)
        details.append((Decimal(number)*factor, registry.base(unit.dimension),
                        (first.start(), second.end()), unit.name, factor))
    return details


_RATE_PERIOD_PATTERNS: dict[str, re.Pattern[str]] = {
    "day": re.compile(
        r"\b(?:daily|per\s+day|a\s+day|each\s+day|every\s+day|"
        r"(?:in|over)\s+(?:the\s+)?(?:past\s+|last\s+)?24\s*(?:h|hr|hrs|hour|hours)|"
        r"24[-\s]?(?:h|hr|hrs|hour|hours))\b",
        re.IGNORECASE,
    ),
    "hour": re.compile(
        r"\b(?:hourly|per\s+hour|an\s+hour|each\s+hour|every\s+hour|"
        r"(?:in|over)\s+(?:the\s+)?(?:past\s+|last\s+)?(?:1|one)\s*(?:h|hr|hour))\b",
        re.IGNORECASE,
    ),
    "minute": re.compile(
        r"\b(?:per\s+minute|a\s+minute|each\s+minute|every\s+minute)\b",
        re.IGNORECASE,
    ),
    "second": re.compile(
        r"\b(?:per\s+second|a\s+second|each\s+second|every\s+second)\b",
        re.IGNORECASE,
    ),
    "year": re.compile(
        r"\b(?:annual|annually|yearly|per\s+year|per\s+annum|a\s+year|each\s+year|p\.?a\.?)\b",
        re.IGNORECASE,
    ),
    "month": re.compile(
        r"\b(?:monthly|per\s+month|a\s+month|each\s+month)\b",
        re.IGNORECASE,
    ),
}

_PERIOD_ALIASES: dict[str, str] = {
    "day": "day",
    "days": "day",
    "d": "day",
    "hr": "hour",
    "h": "hour",
    "hour": "hour",
    "hrs": "hour",
    "hours": "hour",
    "min": "minute",
    "minute": "minute",
    "minutes": "minute",
    "s": "second",
    "sec": "second",
    "second": "second",
    "seconds": "second",
    "yr": "year",
    "yrs": "year",
    "year": "year",
    "years": "year",
    "month": "month",
    "months": "month",
}

_CUBIC_MM_UNIT_RE = re.compile(
    r"(?:mm\^?3|mm³|cubic\s*m(?:m|illimeters?))",
    re.IGNORECASE,
)


def _parse_periodic_rate_unit(unit_name: str, registry: UnitRegistry) -> tuple[Unit, str] | None:
    """Split an explicit periodic rate unit into its numerator Unit and period key."""
    match = re.fullmatch(
        r"([^/]+)/(days?|d|hr|hrs|h|hours?|minutes?|min|seconds?|sec|s|years?|yrs?|months?)", unit_name
    ) or re.fullmatch(r"(.+)_per_(days?|hours?|minutes?|seconds?|years?|months?)", unit_name)
    if not match:
        return None
    period_key = _PERIOD_ALIASES.get(match.group(2).lower())
    if period_key is None:
        return None
    try:
        num_unit = registry.lookup(match.group(1))
    except (UnmappedProposal, ValueError):
        return None
    return num_unit, period_key


def _find_matching_clauses_for_value(
    clauses: Sequence[str],
    value: Any,
    unit: str | None,
    unit_registry: UnitRegistry,
    provenance: list[str] | None = None,
    direction: str | None = None,
    diagnostics: dict[str, Any] | None = None,
) -> tuple[list[str], str | None]:
    """Locate the elementary clause(s) within *clauses* supporting *value* and check value/unit presence."""
    # 1. Weekday value
    w_norm = normalize_weekday(value) if isinstance(value, str) else None
    if w_norm is not None:
        w_idx = w_norm[0]
        matched = [
            cl for cl in clauses
            if any(cw_idx == w_idx for cw_idx, _, _ in _extract_clause_weekdays(cl))
        ]
        if not matched:
            return [], "VALUE_NOT_IN_EVIDENCE"
        return matched, None

    # 2. ISO date value
    if isinstance(value, str) and re.fullmatch(r"\d{4}(?:-\d{2}(?:-\d{2})?)?", value.strip()):
        matched = [cl for cl in clauses if _date_marker_present(value, cl)]
        if not matched:
            return [], "VALUE_NOT_IN_EVIDENCE"
        return matched, None

    # 3. Numeric value (with optional unit)
    num_dec: Decimal | None = None
    if not isinstance(value, bool):
        try:
            num_dec = Decimal(str(value).strip())
        except (InvalidOperation, ValueError):
            num_dec = None

    if num_dec is not None and num_dec.is_finite():
        abs_target = abs(num_dec)
        # Validate unit in UnitRegistry first if supplied
        target_dim: str | None = None
        target_base_val: Decimal | None = None
        if unit:
            try:
                u_obj = unit_registry.lookup(unit)
                target_dim = u_obj.dimension
                target_base_val = abs_target * Decimal(u_obj.factor)
            except UnmappedProposal:
                return [], f"UNKNOWN_UNIT:{unit}"

        matched_clauses: list[str] = []
        sign_mismatch_seen = False
        unit_mismatch_seen = False
        opaque_unit_mismatch_seen = False
        non_opaque_unit_mismatch_seen = False
        for cl in clauses:
            cl_nums = _extract_clause_numbers(cl)
            raw_match = any(abs(n) == abs_target for n, _ in cl_nums)
            typed_details = _quantity_spans(cl, unit_registry)

            # Only a span containing this magnitude can constrain its unit.
            # Ignore standalone labels and unrelated quantities in the same clause.
            bound = [
                detail for detail in typed_details
                if detail[3] != "__compound__" and any(
                    abs(number) == abs_target
                    for number, _ in _extract_clause_numbers(cl[slice(*detail[2])])
                )
            ]
            if unit is None:
                if bound:
                    unit_mismatch_seen = True
                elif raw_match:
                    matched_clauses.append(cl)
                continue

            equivalent = [
                (src, mag) for mag, base, _, src, _ in typed_details
                if (
                    unit_registry.lookup(base).dimension == target_dim
                    or (src != "__compound__" and unit_registry.lookup(src).dimension == target_dim)
                )
                and base_quantities_equivalent(
                    abs(mag), target_base_val, raw_target_dec=abs_target,
                    target_unit_factor=Decimal(u_obj.factor), same_unit=(src == u_obj.name),
                )
            ]
            if equivalent:
                # Compare signs in base units even when the numeric magnitudes differ.
                equivalent = [src for src, mag in equivalent
                              if mag == 0 or (mag < 0) == (num_dec < 0)
                              or (mag > 0 and num_dec < 0 and _negative_direction(direction))]
                if not equivalent:
                    sign_mismatch_seen = True
                    continue
                if provenance is not None:
                    provenance.append("explicit" if u_obj.name in equivalent else "converted")
                matched_clauses.append(cl)
            elif bound:
                rate_info = _parse_periodic_rate_unit(u_obj.name, unit_registry)
                if rate_info is not None and _RATE_PERIOD_PATTERNS[rate_info[1]].search(cl):
                    num_u, _ = rate_info
                    if hasattr(unit_registry, "exact_factor"):
                        num_fac_frac = unit_registry.exact_factor(num_u)
                        num_fac = Decimal(num_fac_frac.numerator) / Decimal(num_fac_frac.denominator)
                    else:
                        num_fac = Decimal(num_u.factor)
                    num_target_base = abs_target * num_fac
                    rate_eq = [
                        (src, mag) for mag, base, _, src, _ in typed_details
                        if unit_registry.lookup(base).dimension == num_u.dimension
                        and base_quantities_equivalent(
                            abs(mag), num_target_base, raw_target_dec=abs_target,
                            target_unit_factor=num_fac, same_unit=(src == num_u.name),
                        )
                    ]
                    if rate_eq:
                        rate_eq_ok = [
                            src for src, mag in rate_eq
                            if mag == 0 or (mag < 0) == (num_dec < 0)
                            or (mag > 0 and num_dec < 0 and _negative_direction(direction))
                        ]
                        if not rate_eq_ok:
                            sign_mismatch_seen = True
                            continue
                        if provenance is not None:
                            provenance.append("explicit" if num_u.name in rate_eq_ok else "converted")
                        matched_clauses.append(cl)
                        continue
                if target_dim == "count_per_volume" and u_obj.name == "1/uL":
                    cubic_eq = [
                        (src, mag) for mag, _, span_idx, src, src_factor in typed_details
                        if src == "uL"
                        and _CUBIC_MM_UNIT_RE.search(cl[slice(*span_idx)])
                        and base_quantities_equivalent(
                            abs(mag / Decimal(src_factor)), abs_target,
                            raw_target_dec=abs_target,
                            target_unit_factor=Decimal(1), same_unit=True,
                        )
                    ]
                    if cubic_eq:
                        cubic_ok = [
                            src for src, mag in cubic_eq
                            if mag == 0 or (mag < 0) == (num_dec < 0)
                            or (mag > 0 and num_dec < 0 and _negative_direction(direction))
                        ]
                        if not cubic_ok:
                            sign_mismatch_seen = True
                            continue
                        if provenance is not None:
                            provenance.append("inferred")
                        matched_clauses.append(cl)
                        continue
                # General compositional rate check: e.g. '50 EUR per seat' / '50 EUR/seat' or '25 mg per dose'
                if getattr(unit_registry, "compositional", False) and "/" in u_obj.name:
                    num_part, den_part = u_obj.name.split("/", 1)
                    num_u = unit_registry.resolve_optional(num_part.strip())
                    den_raw = den_part.strip()
                    if num_u is not None and den_raw and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,23}", den_raw):
                        den_stem = den_raw[:-1] if (len(den_raw) >= 4 and den_raw.endswith("s") and not den_raw.endswith(("ss", "us", "is"))) else den_raw
                        den_pat = re.compile(
                            r"(?:\bper\s+|/\s*)" + re.escape(den_stem) + r"s?(?![A-Za-z0-9_])",
                            re.IGNORECASE,
                        )
                        num_fac_frac = unit_registry.exact_factor(num_u) if hasattr(unit_registry, "exact_factor") else None
                        num_fac = (
                            Decimal(num_fac_frac.numerator) / Decimal(num_fac_frac.denominator)
                            if num_fac_frac is not None else Decimal(num_u.factor)
                        )
                        num_target_base = abs_target * num_fac
                        comp_rate_eq = [
                            (src, mag, span_idx) for mag, base, span_idx, src, _ in typed_details
                            if unit_registry.lookup(base).dimension == num_u.dimension
                            and base_quantities_equivalent(
                                abs(mag), num_target_base, raw_target_dec=abs_target,
                                target_unit_factor=num_fac, same_unit=(src == num_u.name),
                            )
                            and den_pat.match(cl[span_idx[1]:].lstrip())
                        ]
                        if comp_rate_eq:
                            comp_ok = [
                                src for src, mag, _ in comp_rate_eq
                                if mag == 0 or (mag < 0) == (num_dec < 0)
                                or (mag > 0 and num_dec < 0 and _negative_direction(direction))
                            ]
                            if not comp_ok:
                                sign_mismatch_seen = True
                                continue
                            if provenance is not None:
                                provenance.append("explicit" if num_u.name in comp_ok else "converted")
                            matched_clauses.append(cl)
                            continue
                unit_mismatch_seen = True
                if bound and all(unit_registry.lookup(src).dimension.startswith("opaque:") for _, _, _, src, _ in bound):
                    opaque_unit_mismatch_seen = True
                else:
                    non_opaque_unit_mismatch_seen = True
            elif raw_match:
                if provenance is not None:
                    provenance.append("inferred")
                matched_clauses.append(cl)

        if matched_clauses:
            return matched_clauses, None
        if sign_mismatch_seen:
            return [], "DIRECTION_SIGN_MISMATCH"
        if unit_mismatch_seen:
            if diagnostics is not None and opaque_unit_mismatch_seen and not non_opaque_unit_mismatch_seen:
                diagnostics["opaque_source_unit"] = True
            return [], "UNIT_MISMATCH_WITH_EVIDENCE" if unit else "EXPLICIT_UNIT_DROPPED"
        return [], "VALUE_NOT_IN_EVIDENCE"

    # 4. Boolean or generic text value
    if isinstance(value, bool):
        return list(clauses), None
    tokens = _content_tokens(str(value or ""))
    if not tokens:
        return list(clauses), None
    matched = [
        cl for cl in clauses
        if set(tokens) <= set(_all_word_tokens(cl))
    ]
    if not matched:
        return [], "VALUE_NOT_IN_EVIDENCE"
    return matched, None


def _negative_direction(direction: str | None) -> bool:
    return _fold_accents(str(direction or "").strip()).casefold() in {
        "before", "antes", "backward", "atras", "minus", "menos", "decrease", "disminucion"
    }


def _check_direction_and_sign(
    value: Any,
    direction: str | None,
    val_clauses: Sequence[str],
) -> str | None:
    """Verify sign/direction consistency against the matched evidence clause(s)."""
    num_dec: Decimal | None = None
    if not isinstance(value, bool) and value is not None:
        try:
            d = Decimal(str(value).strip())
            if d.is_finite():
                num_dec = d
        except (InvalidOperation, ValueError):
            num_dec = None

    dir_norm = _fold_accents(str(direction or "").strip()).casefold()
    pos_dirs = {"after", "despues", "forward", "adelante", "plus", "mas", "increase", "aumento"}

    if num_dec is not None:
        if _negative_direction(direction) and num_dec > 0:
            return "DIRECTION_SIGN_MISMATCH"
        if dir_norm in pos_dirs and num_dec < 0:
            return "DIRECTION_SIGN_MISMATCH"

    # A model-declared direction may turn a positive duration into an offset.
    # An explicit negative number cannot silently become a positive one.
    if num_dec is not None and num_dec != 0:
        signs = {n < 0 for clause in val_clauses for n, _ in _extract_clause_numbers(clause)
                 if abs(n) == abs(num_dec)}
        if signs == {True} and num_dec > 0:
            return "DIRECTION_SIGN_MISMATCH"
        if signs == {False} and num_dec < 0 and not _negative_direction(direction):
            return "DIRECTION_SIGN_MISMATCH"

    return None


@dataclass(frozen=True)
class PremiseGroundingResult:
    """Deterministic verification result for one extracted premise."""

    claim_id: str
    grounded: bool
    evidence_ref: EvidenceRef | None
    defects: tuple[FidelityFinding, ...] = ()
    checks_passed: tuple[str, ...] = ()
    normalized_value: Any = None
    normalized_unit: str | None = None
    matched_clauses: tuple[str, ...] = ()
    explicit_anchor: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "grounded": self.grounded,
            "evidence": (
                {
                    "document_id": self.evidence_ref.document_id,
                    "revision": self.evidence_ref.revision,
                    "start": self.evidence_ref.start,
                    "end": self.evidence_ref.end,
                    "quote": self.evidence_ref.quote,
                }
                if self.evidence_ref is not None
                else None
            ),
            "defects": [
                {"code": d.code, "message": d.message, "field": d.field, "detail": d.detail}
                for d in self.defects
            ],
            "checks_passed": list(self.checks_passed),
            "normalized_value": self.normalized_value,
            "normalized_unit": self.normalized_unit,
            "matched_clauses": list(self.matched_clauses),
            "explicit_anchor": dict(self.explicit_anchor) if self.explicit_anchor else None,
        }


_ENTITY_SKIP_CAPS = _FUNCTION_STOPWORDS | frozenset({
    "usd", "eur", "gbp", "cad", "mg", "kg", "cm", "mm", "ml", "dl", "bp", "bmi",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "lunes", "martes", "miercoles", "jueves", "viernes", "sabado", "domingo",
    "section", "article", "clause", "item", "table", "note", "notes",
})


def _entity_tag_tokens(text: str) -> set[str]:
    """Include content words plus single-char designators (e.g. 'Q' in 'Batch Q', 'C' in 'Class C')."""
    base = set(_content_tokens(text))
    for m in re.finditer(r"\b([A-Za-z0-9]+)[_\s]+([A-Za-z0-9])\b", _fold_accents(text or "")):
        tag = m.group(2).casefold()
        if tag not in _FUNCTION_STOPWORDS:
            base.add(tag)
    return base


def _named_entity_phrases(
    clause_text: str,
    allowed_tokens: set[str],
    *,
    allow_initial_single: bool = False,
) -> list[tuple[str, ...]]:
    """Extract capitalized entity phrases not in *allowed_tokens* without falsely flagging sentence-case openers."""
    phrases: list[tuple[str, ...]] = []
    stripped = (clause_text or "").lstrip(" \t-*•")
    offset_adjust = len(clause_text or "") - len(stripped)
    for m in re.finditer(
        r"\b[A-ZÁÉÍÓÚÜÑ][A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9_-]*(?:\s+[A-ZÁÉÍÓÚÜÑ][A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9_-]*)*\b",
        clause_text or "",
    ):
        words = m.group().split()
        is_initial_single = (
            m.start() <= offset_adjust
            and len(words) == 1
            and not (len(words[0]) >= 2 and words[0].isupper())
        )
        if is_initial_single and not allow_initial_single:
            continue
        toks = tuple(_fold_accents(w).casefold() for w in words if _fold_accents(w).casefold() not in _ENTITY_SKIP_CAPS)
        if not toks:
            continue
        if any(t not in allowed_tokens for t in toks):
            phrases.append(toks)
    return phrases


def _verify_entity_and_event_labels(
    raw_premise: Mapping[str, Any],
    doc: SourceDocument,
    documents: Mapping[str, SourceDocument],
    diff_files: Sequence[str] | None,
    start: int,
    sent_text: str,
    val_clauses: Sequence[str],
    checks_passed: list[str],
    defects: list[FidelityFinding],
) -> None:
    own = set(_content_tokens(doc.document_id))
    for file in diff_files or ():
        own.update(_content_tokens(file))
    headers = _preceding_block_header_tokens(doc.text, start)
    if ":" in sent_text:
        headers.update(_all_word_tokens(sent_text.split(":", 1)[0]))
    local = own | headers
    for clause in val_clauses:
        local.update(_all_word_tokens(clause))
    doc_clauses = _split_clauses(doc.text)
    other_clauses = [cl for cl in doc_clauses if cl not in val_clauses]
    for field in ("entity", "event"):
        label = str(raw_premise.get(field) or (raw_premise.get("subject") if field == "entity" else "") or "").strip()
        tokens = set(_content_tokens(label))
        if not tokens:
            continue
        tag_tokens = _entity_tag_tokens(label) if field == "entity" else tokens
        local_match = tokens <= local and (
            field != "entity"
            or not (tag_tokens - tokens)
            or (tag_tokens - tokens) <= local
            or not _named_entity_phrases(" ".join(val_clauses), tag_tokens | own | headers)
        )
        if local_match:
            checks_passed.append(field + "_source_overlap")
            continue
        foreign = field == "entity" and any(
            (ids := set(_content_tokens(other)) - own) and ids <= tokens and not ids <= local
            for other in documents if other != doc.document_id
        )
        if field == "entity":
            in_other_any = any(tokens <= set(_all_word_tokens(cl)) for cl in other_clauses)
            allowed = tag_tokens | own | headers
            # Whose value it is stays the model's reading. Only another name in the value's own clause disproves it.
            competing = in_other_any and any(_named_entity_phrases(vc, allowed) for vc in val_clauses)
            if in_other_any and not competing:
                # A single capitalized word that opens the clause may be a name or an ordinary word.
                # It is ordinary if the document also writes it in lower case. Otherwise the owner is unclear.
                openers = {w for vc in val_clauses for phrase in
                           _named_entity_phrases(vc, allowed, allow_initial_single=True) for w in phrase}
                unclear = label[:1].isupper() and any(
                    not re.search(rf"\b{re.escape(w)}\b", _fold_accents(doc.text)) for w in openers)
                checks_passed.append("owner_unclear" if unclear else "owner_declared_by_model")
        else:
            competing = any(
                tokens <= set(_all_word_tokens(cl))
                for cl in other_clauses if any(ch.isdigit() for ch in cl)
            )
        if foreign or competing:
            defects.append(FidelityFinding(
                code="ENTITY_VALUE_CLAUSE_MISMATCH" if field == "entity" else "EVENT_VALUE_CLAUSE_MISMATCH",
                message=f"{field} {label!r} identifies a competing source or quantity clause.",
                field=field, detail={field: label, "matched_clauses": val_clauses},
            ))
        else:
            checks_passed.append(field + "_interpreted")


def verify_premise_grounding(
    raw_premise: Mapping[str, Any],
    documents: Mapping[str, SourceDocument],
    *,
    unit_registry: UnitRegistry = STANDARD_UNITS,
    claim_text: str | None = None,
    diff_files: Sequence[str] | None = None,
) -> PremiseGroundingResult:
    """Verify literal span grounding and elementary-clause semantic correspondence for one premise."""
    cid = str(raw_premise.get("claim_id") or "premise")
    doc_id = str(raw_premise.get("document_id") or raw_premise.get("doc_id") or "").strip()
    quote = str(raw_premise.get("quote") or raw_premise.get("verbatim_quote") or "").strip()

    if not doc_id or not quote:
        return PremiseGroundingResult(
            claim_id=cid,
            grounded=False,
            evidence_ref=None,
            defects=(
                FidelityFinding(
                    code="MISSING_SOURCE_REFERENCE",
                    message="Premise must cite a non-empty corpus document_id and verbatim quote.",
                    field="evidence",
                    detail={"document_id": doc_id, "has_quote": bool(quote)},
                ),
            ),
        )

    if _fold_accents(doc_id.casefold()) in _FORBIDDEN_SOURCE_IDS:
        return PremiseGroundingResult(
            claim_id=cid,
            grounded=False,
            evidence_ref=None,
            defects=(
                FidelityFinding(
                    code="FORBIDDEN_NON_CORPUS_SOURCE",
                    message=f"Source '{doc_id}' is not an admissible corpus document (claim/clock cannot serve as premise).",
                    field="document_id",
                    detail={"document_id": doc_id},
                ),
            ),
        )

    doc = documents.get(doc_id)
    if doc is None:
        return PremiseGroundingResult(
            claim_id=cid,
            grounded=False,
            evidence_ref=None,
            defects=(
                FidelityFinding(
                    code="UNKNOWN_SOURCE_DOCUMENT",
                    message=f"Document '{doc_id}' does not exist in the supplied corpus.",
                    field="document_id",
                    detail={"document_id": doc_id, "available_documents": sorted(documents)},
                ),
            ),
        )

    raw_rev = raw_premise.get("revision")
    if raw_rev is not None and str(raw_rev).strip() not in ("", "rev-0") and str(raw_rev).strip() != doc.revision:
        return PremiseGroundingResult(
            claim_id=cid,
            grounded=False,
            evidence_ref=None,
            defects=(
                FidelityFinding(
                    code="STALE_DOCUMENT_REVISION",
                    message=f"Premise cites revision '{raw_rev}', but active revision of '{doc_id}' is '{doc.revision}'.",
                    field="revision",
                    detail={"cited_revision": str(raw_rev), "active_revision": doc.revision},
                ),
            ),
        )

    offset = raw_premise.get("_reference_start")
    span = ((offset, offset + len(quote), quote)
            if isinstance(offset, int) and offset >= 0 and doc.text.startswith(quote, offset)
            else _locate_span_in_doc(doc.text, quote))
    if span is None:
        return PremiseGroundingResult(
            claim_id=cid,
            grounded=False,
            evidence_ref=None,
            defects=(
                FidelityFinding(
                    code="QUOTE_NOT_FOUND_IN_SOURCE",
                    message=f"Cited quote {quote!r} was not found verbatim in document '{doc_id}'.",
                    field="quote",
                    detail={"document_id": doc_id, "quote": quote},
                ),
            ),
        )

    start, end, exact_slice = span
    ref = EvidenceRef(
        document_id=doc.document_id,
        revision=doc.revision,
        start=start,
        end=end,
        quote=exact_slice,
    )

    defects: list[FidelityFinding] = []
    checks_passed: list[str] = ["source_document_and_revision", "verbatim_span_bound"]

    cond_status = str(raw_premise.get("condition_status") or "unconditional")
    boundary_findings = check_clause_boundary_completeness(
        doc.text, ref, check_conditional=(cond_status == "unconditional")
    )
    if boundary_findings:
        defects.extend(boundary_findings)
    else:
        checks_passed.append("clause_boundary_complete")

    # Normalize value and unit if applicable
    raw_val = raw_premise.get("value")
    raw_unit = raw_premise.get("unit")
    norm_val = raw_val
    norm_unit: str | None = str(raw_unit).strip() if isinstance(raw_unit, str) and raw_unit.strip() else None

    if isinstance(raw_val, Mapping) and "value" in raw_val:
        if norm_unit is None and raw_val.get("unit"):
            norm_unit = str(raw_val.get("unit")).strip()
        raw_val = raw_val.get("value")
        norm_val = raw_val

    w_norm = normalize_weekday(raw_val) if isinstance(raw_val, str) else None
    if w_norm is not None:
        norm_val = w_norm[1] if w_norm[2] == "es" else CANONICAL_WEEKDAYS_EN[w_norm[0]]
        norm_unit = None  # Weekday values do not carry a UnitRegistry dimension
    elif isinstance(raw_val, str):
        d_norm = normalize_date_token(raw_val)
        if d_norm is not None and re.fullmatch(r"\d{4}-\d{2}-\d{2}", d_norm):
            norm_val = d_norm
        else:
            sep = normalize_separator_number(raw_val)
            if sep is not None:
                try:
                    d_dec = Decimal(sep)
                    norm_val = int(d_dec) if d_dec == d_dec.to_integral_value() else float(d_dec)
                except (InvalidOperation, ValueError):
                    pass

    if norm_unit is not None:
        try:
            norm_unit = unit_registry.lookup(norm_unit).name
        except UnmappedProposal:
            defects.append(
                FidelityFinding(
                    code=f"UNKNOWN_UNIT:{norm_unit}",
                    message=f"Premise unit '{norm_unit}' is not declared in UnitRegistry.",
                    field="unit",
                    detail={"unit": norm_unit},
                )
            )

    # Split matched quote (or enclosing sentence if quote is a tiny subclause without context) into clauses
    _, _, sent_text = enclosing_sentence(doc.text, start, end)
    quote_clauses = _split_clauses(exact_slice)
    if not quote_clauses:
        quote_clauses = [exact_slice]

    origins: list[str] = []
    val_diag: dict[str, Any] = {}
    val_clauses, val_err = _find_matching_clauses_for_value(
        quote_clauses, norm_val, norm_unit, unit_registry, origins, raw_premise.get("direction"), val_diag
    )
    # A short quote must not sever a number from an adjacent unit.
    if not val_err and isinstance(norm_val, (int, float)) and not isinstance(norm_val, bool):
        line_start = doc.text.rfind("\n", 0, start) + 1
        line_end = doc.text.find("\n", end)
        surrounding = doc.text[line_start:line_end if line_end >= 0 else None]
        if surrounding != exact_slice:
            details = _quantity_spans(surrounding, unit_registry)
            for _, _, (lo, hi), src, _ in details:
                lo += line_start
                hi += line_start
                if src == "__compound__" or not (lo < start < hi or lo < end < hi):
                    continue
                overlap = doc.text[max(lo, start):min(hi, end)]
                if any(abs(n) == abs(Decimal(str(norm_val))) for n, _ in _extract_clause_numbers(overlap)):
                    val_err = "TRUNCATED_QUANTITY_REFERENCE"
                    break
    if val_err is not None:
        detail: dict[str, Any] = {"value": norm_val, "unit": norm_unit, "quote": exact_slice}
        if val_diag.get("opaque_source_unit"):
            detail["opaque_source_unit"] = True
        defects.append(
            FidelityFinding(
                code=val_err,
                message=f"Premise value {norm_val!r} (unit={norm_unit!r}) could not be verified in cited quote {exact_slice!r}.",
                field="value",
                detail=detail,
            )
        )
        val_clauses = list(quote_clauses)
    else:
        checks_passed.append("value_correspondence")
        if origins:
            origin = "inferred" if "inferred" in origins else "converted" if "converted" in origins else "explicit"
            checks_passed.append("unit_" + origin)

    # Sign / direction correspondence against the matched value clause(s)
    direction = raw_premise.get("direction")
    dir_err = _check_direction_and_sign(norm_val, direction, val_clauses)
    if dir_err is not None:
        defects.append(
            FidelityFinding(
                code=dir_err,
                message=(
                    f"Premise value/direction ({norm_val!r}, direction={direction!r}) contradicts directional cues in "
                    f"matched clause {val_clauses!r}."
                ),
                field="direction",
                detail={"value": norm_val, "direction": direction, "matched_clauses": val_clauses},
            )
        )
    else:
        checks_passed.append("direction_sign_correspondence")
        if direction:
            checks_passed.append("direction_interpreted")

    # Labels belong to the planner. Reject positive evidence of a swap,
    # never require its internal role names to occur in the source.
    _verify_entity_and_event_labels(
        raw_premise, doc, documents, diff_files, start, sent_text, val_clauses, checks_passed, defects
    )

    explicit_anchor = None
    for vc in val_clauses:
        cand_anchor = _extract_explicit_anchor_phrase(vc)
        if cand_anchor is not None:
            explicit_anchor = cand_anchor
            break

    # Validate internal anchor_reference if declared on an offset premise
    anchor_ref_decl = str(raw_premise.get("anchor_reference") or "").strip()
    if explicit_anchor is not None and anchor_ref_decl:
        decl_tokens = set(_content_tokens(anchor_ref_decl)) - _ANAPHORIC_ANCHOR_TOKENS
        exp_tokens = set(explicit_anchor["tokens"])
        if decl_tokens and exp_tokens and not (decl_tokens & exp_tokens):
            defects.append(
                FidelityFinding(
                    code="ANCHOR_MISMATCH",
                    message=(
                        f"Declared anchor_reference '{anchor_ref_decl}' conflicts with explicit anchor "
                        f"'{explicit_anchor['phrase']}' in cited clause."
                    ),
                    field="anchor_reference",
                    detail={"declared_anchor": anchor_ref_decl, "explicit_anchor": explicit_anchor["phrase"]},
                )
            )

    return PremiseGroundingResult(
        claim_id=cid,
        grounded=(len(defects) == 0),
        evidence_ref=ref,
        defects=tuple(defects),
        checks_passed=tuple(dict.fromkeys(checks_passed)),
        normalized_value=norm_val,
        normalized_unit=norm_unit,
        matched_clauses=tuple(val_clauses),
        explicit_anchor=explicit_anchor,
    )


def verify_step_anchor_correspondence(
    step_id: str,
    anchor_grounding: PremiseGroundingResult,
    anchor_raw: Mapping[str, Any],
    offset_grounding: PremiseGroundingResult,
    offset_raw: Mapping[str, Any],
) -> list[FidelityFinding]:
    """Verify that the anchor premise wired into a relative-offset step matches the offset's explicit anchor."""
    findings: list[FidelityFinding] = []
    anchor_texts = " ".join(
        part
        for part in (
            str(anchor_raw.get("entity") or anchor_raw.get("subject") or ""),
            str(anchor_raw.get("event") or ""),
            str(anchor_raw.get("predicate") or ""),
            " ".join(anchor_grounding.matched_clauses),
        )
        if part
    )
    anchor_tokens = set(_content_tokens(anchor_texts))

    exp_anchor = offset_grounding.explicit_anchor
    if exp_anchor is not None:
        exp_tokens = set(exp_anchor["tokens"])
        if exp_tokens and not (exp_tokens & anchor_tokens):
            findings.append(
                FidelityFinding(
                    code="ANCHOR_MISMATCH",
                    message=(
                        f"Step '{step_id}' uses anchor {anchor_grounding.matched_clauses!r} "
                        f"(value={anchor_grounding.normalized_value!r}), but offset clause requires anchor "
                        f"'{exp_anchor['phrase']}'."
                    ),
                    field="anchor",
                    detail={
                        "step_id": step_id,
                        "explicit_anchor_in_quote": exp_anchor["phrase"],
                        "used_anchor_clauses": list(anchor_grounding.matched_clauses),
                        "used_anchor_value": anchor_grounding.normalized_value,
                        "offset_clauses": list(offset_grounding.matched_clauses),
                    },
                )
            )
            return findings

    decl_ref = str(offset_raw.get("anchor_reference") or "").strip()
    if decl_ref:
        decl_tokens = set(_content_tokens(decl_ref)) - _ANAPHORIC_ANCHOR_TOKENS
        if decl_tokens and anchor_tokens and not (decl_tokens & anchor_tokens):
            findings.append(
                FidelityFinding(
                    code="ANCHOR_MISMATCH",
                    message=(
                        f"Step '{step_id}' declares anchor_reference '{decl_ref}', which does not match "
                        f"selected anchor premise {anchor_grounding.matched_clauses!r}."
                    ),
                    field="anchor",
                    detail={
                        "step_id": step_id,
                        "declared_anchor_reference": decl_ref,
                        "used_anchor_clauses": list(anchor_grounding.matched_clauses),
                        "used_anchor_value": anchor_grounding.normalized_value,
                    },
                )
            )
    return findings


def verify_claim_target_correspondence(
    claim_text: str,
    claim_target: Mapping[str, Any],
    *,
    unit_registry: UnitRegistry = STANDARD_UNITS,
) -> list[FidelityFinding]:
    """Ensure the structured `claim_target` faithfully reflects the consumer's `original_claim`."""
    findings: list[FidelityFinding] = []
    if not isinstance(claim_target, Mapping) or "value" not in claim_target:
        findings.append(
            FidelityFinding(
                code="MISSING_CLAIM_TARGET",
                message="Proposal must extract a structured 'claim_target' with 'value'.",
                field="claim_target",
            )
        )
        return findings

    val = claim_target.get("value")
    unit = claim_target.get("unit")
    clauses = [claim_text]

    if isinstance(val, str):
        w_norm = normalize_weekday(val)
        if w_norm is not None:
            idx = w_norm[0]
            if not any(cw_idx == idx for cw_idx, _, _ in _extract_clause_weekdays(claim_text)):
                findings.append(
                    FidelityFinding(
                        code="CLAIM_TARGET_MISMATCH_WITH_CLAIM_TEXT",
                        message=f"claim_target weekday {val!r} does not appear in original claim {claim_text!r}.",
                        field="claim_target.value",
                        detail={"claim_target_value": val, "claim_text": claim_text},
                    )
                )
            return findings

    _, val_err = _find_matching_clauses_for_value(
        clauses, val, str(unit).strip() if isinstance(unit, str) and unit.strip() else None, unit_registry
    )
    if val_err is not None:
        findings.append(
            FidelityFinding(
                code="CLAIM_TARGET_MISMATCH_WITH_CLAIM_TEXT",
                message=f"claim_target ({val!r}, unit={unit!r}) does not match original claim {claim_text!r}.",
                field="claim_target",
                detail={"claim_target": dict(claim_target), "reason": val_err},
            )
        )
    return findings


def diagnose_alternate_anchors(
    documents: Mapping[str, SourceDocument],
    *,
    offset_days: int,
    used_anchor_weekday: str,
    used_anchor_clauses: Sequence[str],
    offset_clauses: Sequence[str],
    claimed_value: Any,
    explicit_anchor_phrase: str | None = None,
) -> list[dict[str, Any]]:
    """Identify other weekday mentions in the corpus that could mislead if chosen as anchor."""
    claimed_norm = normalize_weekday(claimed_value)
    used_norm = normalize_weekday(used_anchor_weekday)
    if claimed_norm is None or used_norm is None:
        return []
    claimed_idx = claimed_norm[0]
    used_clauses_folded = {_fold_accents(c).casefold() for c in used_anchor_clauses}

    diagnostics: list[dict[str, Any]] = []
    for doc_id, doc in sorted(documents.items()):
        for clause in _split_clauses(doc.text):
            if _fold_accents(clause).casefold() in used_clauses_folded:
                continue
            for w_idx, w_es, raw_tok in _extract_clause_weekdays(clause):
                if (w_idx + offset_days) % 7 == claimed_idx and w_idx != used_norm[0]:
                    anchor_hint = (
                        f"'{explicit_anchor_phrase}'"
                        if explicit_anchor_phrase
                        else f"la cláusula {list(used_anchor_clauses)!r}"
                    )
                    diagnostics.append({
                        "document_id": doc_id,
                        "incorrect_anchor_weekday": w_es,
                        "incorrect_anchor_clause": clause,
                        "offset_days": offset_days,
                        "would_yield_weekday": CANONICAL_WEEKDAYS_ES[(w_idx + offset_days) % 7],
                        "correct_anchor_weekday": used_norm[1],
                        "correct_anchor_clauses": list(used_anchor_clauses),
                        "explicit_anchor_phrase": explicit_anchor_phrase,
                        "offset_clauses": list(offset_clauses),
                        "explanation": (
                            f"Aunque '{w_es}' (en «{clause}») con desplazamiento {offset_days:+d} daría "
                            f"'{CANONICAL_WEEKDAYS_ES[claimed_idx]}', es un ancla incorrecta porque el desplazamiento "
                            f"relativo en «{offset_clauses[0] if offset_clauses else ''}» está anclado a {anchor_hint} "
                            f"('{used_norm[1]}'), cuyo cálculo exacto es '{CANONICAL_WEEKDAYS_ES[(used_norm[0] + offset_days) % 7]}'."
                        ),
                    })
    return diagnostics
