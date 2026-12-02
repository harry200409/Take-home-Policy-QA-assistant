"""Document metadata, product detection and edition selection.

These rules are deterministic on purpose: the small local LLM never has to decide
which edition applies, it is only told the result.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Any

TODAY = date(2026, 12, 1)  # the task says every question is asked on 1 Dec 2026
UIN_TAIL = re.compile(r"V(\d{2})(\d{2})(\d{2})$")

# Regulation text: "come into force from the date of publication in the Gazette or
# 1st April 2024, whichever is later". Master Circular: dated 29 May 2024, immediate effect.
REGULATION_EFFECTIVE = date(2024, 4, 1)
MASTER_CIRCULAR_EFFECTIVE = date(2024, 5, 29)

PRODUCT_PATTERNS = {
    "caresupreme": r"care\s*supreme",
    "supremecare": r"supreme\s*care|go\s*digit|\bdigit\b",
    "myoptimasecure": r"optima|hdfc",
    "reassure2.0": r"re[\s-]*assure|niva|bupa",
    "superstar": r"super\s*star",
    "assure": r"(?<![a-z])assure\b",
}
INSURER_PATTERNS = {
    "carehealth": r"care\s*health",
    "godigit": r"go\s*digit|\bdigit\b",
    "hdfcergo": r"hdfc",
    "nivabupa": r"niva|bupa",
    "starhealth": r"star\s*health",
}
_MONTHS = (
    "january|jan|february|feb|march|mar|april|apr|may|june|jun|july|jul|"
    "august|aug|september|sept|sep|october|oct|november|nov|december|dec"
)
MONTH_NUM = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}


@dataclass(frozen=True)
class DocMeta:
    doc: str
    insurer: str
    product: str
    is_regulator: bool
    version: int | None
    fy_start: int | None

    @property
    def product_key(self) -> str:
        return f"{self.insurer}_{self.product}".casefold()

    @property
    def in_force_from(self) -> date | None:
        return date(self.fy_start, 4, 1) if self.fy_start else None


@dataclass
class Scope:
    allowed_docs: set[str] | None
    notes: list[str]


def parse_doc_meta(doc: str) -> DocMeta:
    stem = doc.rsplit(".", 1)[0]
    parts = stem.split("_")
    if parts[0].upper() == "IRDAI":
        return DocMeta(doc, "IRDAI", parts[1] if len(parts) > 1 else "", True, None, None)
    insurer = parts[0]
    product = parts[1] if len(parts) > 1 else stem
    version = fy_start = None
    match = UIN_TAIL.search(parts[-1])
    if match:
        version, fy_start = int(match.group(1)), 2000 + int(match.group(2))
    return DocMeta(doc, insurer, product, False, version, fy_start)


def _month(name: str) -> int:
    return MONTH_NUM[name.casefold()[:3]]


def _month_range(year: int, month: int) -> tuple[date, date]:
    nxt = date(year + (month == 12), month % 12 + 1, 1)
    return date(year, month, 1), date.fromordinal(nxt.toordinal() - 1)


def extract_date_ranges(text: str) -> list[tuple[date, date]]:
    """Dates mentioned in the text as (start, end) ranges, using dd/mm/yyyy order."""
    text = text.casefold()
    found: list[tuple[date, date]] = []

    def take(pattern: str, build) -> None:
        nonlocal text
        for match in list(re.finditer(pattern, text)):
            try:
                found.append(build(match))
            except ValueError:
                pass
        text = re.sub(pattern, " ", text)

    take(r"\b(20\d{2})-(\d{2})-(\d{2})\b",
         lambda m: (date(int(m[1]), int(m[2]), int(m[3])),) * 2)
    take(r"\b(\d{1,2})[/.\-](\d{1,2})[/.\-](20\d{2})\b",
         lambda m: (date(int(m[3]), int(m[2]), int(m[1])),) * 2)
    take(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTHS})\b\.?,?\s+(20\d{{2}})\b",
         lambda m: (date(int(m[3]), _month(m[2]), int(m[1])),) * 2)
    take(rf"\b({_MONTHS})\b\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(20\d{{2}})\b",
         lambda m: (date(int(m[3]), _month(m[1]), int(m[2])),) * 2)
    take(rf"\b({_MONTHS})\b\.?,?\s+(20\d{{2}})\b",
         lambda m: _month_range(int(m[2]), _month(m[1])))
    take(r"\bfy\s*(20\d{2})\s*[-\u2013/]\s*\d{2,4}\b",
         lambda m: (date(int(m[1]), 4, 1), date(int(m[1]) + 1, 3, 31)))
    take(r"\b(20[12]\d)\b", lambda m: (date(int(m[1]), 1, 1), date(int(m[1]), 12, 31)))
    return [(s, min(e, TODAY)) for s, e in found if s <= TODAY]


def detect_products(text: str, metas: list[DocMeta]) -> set[str]:
    text = text.casefold()
    by_insurer: dict[str, set[str]] = {}
    for meta in metas:
        if not meta.is_regulator:
            by_insurer.setdefault(meta.insurer.casefold(), set()).add(meta.product_key)
    products = {
        meta.product_key
        for meta in metas
        if not meta.is_regulator
        and re.search(PRODUCT_PATTERNS.get(meta.product.casefold(), r"(?!x)x"), text)
    }
    for insurer, pattern in INSURER_PATTERNS.items():
        keys = by_insurer.get(insurer, set())
        if keys and re.search(pattern, text) and not (keys & products):
            products |= keys
    return products


def editions_in_force(editions: list[DocMeta], span: tuple[date, date]) -> list[DocMeta]:
    editions = sorted(editions, key=lambda m: m.fy_start or 0)
    if len(editions) == 1:
        return editions
    start, end = span
    chosen = []
    for i, edition in enumerate(editions):
        frm = edition.in_force_from if i else date.min
        to = editions[i + 1].in_force_from if i + 1 < len(editions) else date.max
        if frm <= end and start < to:
            chosen.append(edition)
    return chosen or editions[-1:]


def resolve_scope(question_text: str, metas: list[DocMeta]) -> Scope:
    products = detect_products(question_text, metas)
    if not products:
        return Scope(None, [])

    ranges = extract_date_ranges(question_text)
    span = max(ranges, key=lambda r: r[0]) if ranges else None
    allowed = {m.doc for m in metas if m.is_regulator}
    notes: list[str] = []

    for key in sorted(products):
        editions = [m for m in metas if m.product_key == key]
        if len(editions) > 1 and span is None:
            picked = sorted(editions, key=lambda m: m.fy_start or 0)
            notes.append(
                f"{editions[0].insurer} {editions[0].product} has {len(editions)} editions and "
                "no purchase/renewal date was given. Say which edition each statement comes "
                "from, and say if the editions differ."
            )
        elif len(editions) > 1:
            picked = editions_in_force(editions, span)
            which = f"{span[0]:%d %b %Y}" + ("" if span[0] == span[1] else f" to {span[1]:%d %b %Y}")
            notes.append(
                f"Customer bought/last renewed around {which}. Edition in use: "
                + ", ".join(f"{m.doc} (version {m.version}, filed FY {m.fy_start}-{str(m.fy_start + 1)[2:]})"
                            for m in picked)
                + ". Use only that edition for policy terms."
            )
        else:
            picked = editions
        allowed |= {m.doc for m in picked}

    notes.append(
        "IRDAI Insurance Products Regulations 2024 apply from 1 April 2024 (or the Gazette date if "
        "later); the IRDAI Master Circular is dated 29 May 2024 and applies immediately."
    )
    if span:
        if span[1] < REGULATION_EFFECTIVE:
            notes.append(
                "The customer's purchase/renewal was before 1 April 2024: a regulation that conflicts "
                "with the wording applies from the policy's first renewal after that date."
            )
        else:
            notes.append(
                "The customer's purchase/renewal was on or after 1 April 2024, so a conflicting "
                "IRDAI regulation already prevails over the policy wording."
            )
    return Scope(allowed, notes)
