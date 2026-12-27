"""Forecasts and background knowledge written on the command line.

An item is ``EVENT = VALUE``: ``rain = 0.7``, ``rain & wind = 40%``, ``A => B = 0.9``,
``yes = 0.55..0.60`` (bid and ask), ``home = odds 2.10``.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from dutchbook.logic import (
    Formula,
    FormulaSyntaxError,
    at_most_one,
    exactly_one,
    parse,
)
from dutchbook.spec import ForecastSet, Spec, make_set, parse_quote

# the last "=" (or "==") that belongs neither to an arrow "=>" / "<=>" nor to "<=" / ">="
_EQUALS = re.compile(r"(?<![<>=])={1,2}(?![>=])")
_QUOTE_PAIRS = {'"': '"', "'": "'", "“": "”", "„": "“", "‘": "’", "«": "»", "`": "`"}
EXAMPLE = "'rain = 0.7'"


def strip_quotes(text: str) -> str:
    """Remove one pair of surrounding quote characters, which some shells pass on."""
    s = text.strip()
    if len(s) >= 2 and _QUOTE_PAIRS.get(s[0]) == s[-1]:
        return s[1:-1].strip()
    return s


def join_tokens(tokens: Sequence[str]) -> list[str]:
    """Undo word splitting around a free-standing ``=`` (``rain = 0.7`` typed without quotes)."""
    out: list[str] = []
    glue = False
    for token in tokens:
        starts = _EQUALS.match(token.strip()) is not None
        if out and (glue or starts):
            out[-1] = f"{out[-1]} {token}"
        else:
            out.append(token)
        glue = token.strip().endswith("=") and not token.strip().endswith(("<=", ">="))
    return out


def looks_like_item(text: str) -> bool:
    return _EQUALS.search(text) is not None


def parse_item(text: str) -> tuple[str, Formula, tuple[float, float]]:
    """Split ``EVENT = VALUE`` into the event as typed, its formula, and bid and ask."""
    item = strip_quotes(text)
    signs = list(_EQUALS.finditer(item))
    if not signs:
        raise ValueError(f"'{item}': no probability given; write {EXAMPLE}")
    event = strip_quotes(item[: signs[-1].start()])
    value = item[signs[-1].end() :].strip()
    if not event or not value:
        what = "event" if not event else "probability"
        raise ValueError(f"'{item}': the {what} is missing; write {EXAMPLE}")
    if re.search(r"\bgiven\b", event):
        raise ValueError(
            f"'{item}': conditional forecasts are not supported here; state the joint event "
            "instead (P(A & B) = P(A) x P(B given A)), or use check_conditional_coherence in Python"
        )
    if re.match(r"[Pp]r?\s*\(", event):
        raise ValueError(f"'{item}': write the event alone, without P(...): {EXAMPLE}")
    try:
        formula = parse(event)
        quote = parse_quote(value)
    except ValueError as exc:
        raise ValueError(f"'{item}': {exc}") from exc
    return event, formula, quote


def parse_items(tokens: Sequence[str]) -> tuple[Spec, ForecastSet]:
    """Specification and forecast set of command-line items; the ids are the events as typed."""
    rows: dict[str, tuple[float, float, float]] = {}
    formulas: list[Formula] = []
    for token in join_tokens(tokens):
        event, formula, (bid, ask) = parse_item(token)
        ident, k = event, 2
        while ident in rows:  # the same event twice, e.g. two venues
            ident, k = f"{event} ({k})", k + 1
        rows[ident] = (bid, ask, 1.0)
        formulas.append(formula)
    return Spec(tuple(rows), tuple(formulas)), make_set("forecasts", list(rows), rows)


def parse_given(
    always: Sequence[str] = (), one: Sequence[str] = (), most: Sequence[str] = ()
) -> tuple[Formula, ...]:
    """Knowledge from ``--given``, ``--exactly-one`` and ``--at-most-one``."""
    out: list[Formula] = []
    for text in always:
        out.append(_knowledge("--given", text))
    for option, name, texts in (
        ("--exactly-one", "exactly_one", one),
        ("--at-most-one", "at_most_one", most),
    ):
        for text in texts:
            # the arguments may themselves contain commas inside parentheses: let the parser split
            parsed = _knowledge(option, text, f"{name}(%s)")
            args = getattr(parsed, "args", ())
            out.append((exactly_one if name == "exactly_one" else at_most_one)(args))
    return tuple(out)


def _knowledge(option: str, text: str, wrap: str = "%s") -> Formula:
    plain = strip_quotes(text)
    try:
        return parse(wrap % plain)
    except FormulaSyntaxError as exc:
        hint = "; separate the events with commas" if "%s)" in wrap else ""
        raise ValueError(f"{option} '{plain}': {exc}{hint}") from exc
