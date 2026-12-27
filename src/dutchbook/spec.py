"""Input files: formula specifications (TOML) and forecast tables (CSV).

A specification names the formulas that forecasts refer to::

    title = "Linda"

    [atoms]                      # optional human-readable descriptions
    F = "Linda is a feminist"
    B = "Linda is a bank teller"

    [formulas]
    bank_teller = "B"
    feminist_bank_teller = "F & B"

    [knowledge]                  # optional: what holds in every world
    always = ["B -> F"]
    exactly_one = [["A", "B", "C"]]
    at_most_one = [["D", "E"]]

A forecast table has the columns ``id`` and ``forecast`` and, optionally, ``group`` to
audit several forecast sets (forecasters, questions, dates) from one file::

    group,id,forecast
    typical,bank_teller,0.05
    typical,feminist_bank_teller,0.30

Prices with a spread use the columns ``bid`` and ``ask`` instead of ``forecast``; one of the
two may stay empty. A ``weight`` column holds the confidence in each forecast for the repair.
"""

from __future__ import annotations

import csv
import io
import tomllib
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from dutchbook.logic import Formula, at_most_one, exactly_one, parse
from dutchbook.quotes import Quotes, crossed_quote, price_from_decimal_odds
from dutchbook.suggest import closest, did_you_mean, read_text

DEFAULT_GROUP = "forecasts"
COLUMNS = ("group", "id", "forecast", "bid", "ask", "weight")
TABLES = ("title", "atoms", "formulas", "knowledge")
KNOWLEDGE_KEYS = ("always", "exactly_one", "at_most_one")


@dataclass(frozen=True)
class Spec:
    """Named formulas, with optional descriptions of the atoms and background knowledge."""

    ids: tuple[str, ...]
    formulas: tuple[Formula, ...]
    title: str = ""
    atoms: dict[str, str] = field(default_factory=dict)
    given: tuple[Formula, ...] = ()

    def formula(self, ident: str) -> Formula:
        try:
            return self.formulas[self.ids.index(ident)]
        except ValueError:
            raise KeyError(f"unknown formula id {ident!r}") from None


@dataclass(frozen=True)
class ForecastSet:
    """The forecasts of one group, aligned with a subset of the specification.

    ``values`` holds point forecasts (``nan`` where a spread was quoted). ``quotes`` is set
    when at least one event has a spread, ``weights`` when a ``weight`` column is present.
    """

    group: str
    ids: tuple[str, ...]
    values: np.ndarray
    quotes: Quotes | None = None
    weights: np.ndarray | None = None


def load_spec(path: str | Path) -> Spec:
    """Read a TOML specification; every formula string is parsed and validated."""
    text = read_text(path)
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"{path}: invalid TOML: {exc}") from exc
    for key in data:
        if key not in TABLES and (hit := closest(key, TABLES, 0.8)):
            raise ValueError(f"{path}: unknown table [{key}]; did you mean [{hit}]?")
    raw = data.get("formulas")
    if not isinstance(raw, dict) or not raw:
        raise ValueError(
            f'{path}: missing or empty [formulas] table; add lines such as  both = "A & B"'
        )
    formulas = [_formula(path, f"formula {ident!r}", text) for ident, text in raw.items()]
    atoms = _descriptions(path, data.get("atoms", {}))
    given = _knowledge(path, data.get("knowledge") or {})
    ids = tuple(str(ident) for ident in raw)
    return Spec(ids, tuple(formulas), str(data.get("title", "")), atoms, given)


def _descriptions(path: str | Path, table: Any) -> dict[str, str]:
    """Descriptions of the ``[atoms]`` table."""
    if not isinstance(table, Mapping) or any(isinstance(v, (dict, list)) for v in table.values()):
        raise ValueError(
            f'{path}: [atoms] must be a table with lines such as  rain = "It rains on Saturday"'
        )
    return {str(k): str(v) for k, v in table.items()}


def _formula(path: str | Path, where: str, text: Any) -> Formula:
    if not isinstance(text, str):
        raise ValueError(f"{path}: {where} must be a string")
    try:
        return parse(text)
    except ValueError as exc:
        raise ValueError(f"{path}: {where}: {exc}") from exc


def _knowledge(path: str | Path, table: Any) -> tuple[Formula, ...]:
    """Formulas of the ``[knowledge]`` table."""
    if not isinstance(table, Mapping):
        raise ValueError(f"{path}: [knowledge] must be a table")
    out: list[Formula] = []
    for key, value in table.items():
        if key not in KNOWLEDGE_KEYS:
            raise ValueError(f"{path}: [knowledge] {key!r}{did_you_mean(key, KNOWLEDGE_KEYS)}")
        where = f"[knowledge] {key}"
        if key == "always":
            items = [value] if isinstance(value, str) else value
            if not isinstance(items, list):
                raise ValueError(f'{path}: {where} must be a list, e.g. ["B -> A"]')
            out += [_formula(path, where, text) for text in items]
            continue
        if not isinstance(value, list) or not value:
            raise ValueError(f'{path}: {where} must be a list of lists, e.g. [["A", "B", "C"]]')
        sets = value if all(isinstance(v, list) for v in value) else [value]
        build = exactly_one if key == "exactly_one" else at_most_one
        for names in sets:
            if not names:
                raise ValueError(f"{path}: {where} contains an empty list")
            out.append(build([_formula(path, where, text) for text in names]))
    return tuple(out)


def parse_probability(text: str) -> float:
    """``0.3``, ``30%`` or ``.3`` to a float in [0, 1]."""
    s = text.strip()
    try:
        value = float(s[:-1]) / 100.0 if s.endswith("%") else float(s)
    except ValueError:
        hint = f"use a decimal point: {s.replace(',', '.')}" if "," in s else "write 0.4 or 40%"
        raise ValueError(f"could not convert {text!r} to a probability; {hint}") from None
    if not np.isfinite(value) or not 0.0 <= value <= 1.0:
        percent = np.isfinite(value) and 1.0 < value <= 100.0 and not s.endswith("%")
        hint = f"; write {s}% for a percentage" if percent else ""
        raise ValueError(f"probability {text!r} is outside [0, 1]{hint}")
    return value


def parse_price(text: str) -> float:
    """A probability, or decimal odds written ``odds 2.10`` (price ``1 / 2.10``)."""
    s = text.strip()
    if s[:4].lower() != "odds":
        return parse_probability(s)
    try:
        odds = float(s[4:])
    except ValueError:
        raise ValueError(f"could not read the odds in {text!r}; write odds 2.10") from None
    return price_from_decimal_odds(odds)


def parse_quote(text: str) -> tuple[float, float]:
    """Bid and ask from ``0.7``, ``0.55..0.60``, ``..0.60`` (ask only) or ``0.55..`` (bid only).

    ``odds 2.10`` is an ask of ``1 / 2.10`` without a bid. A missing side is ``nan``.
    """
    s = text.strip()
    if ".." not in s:
        price = parse_price(s)
        return (np.nan, price) if s[:4].lower() == "odds" else (price, price)
    low, high = s.split("..", 1)
    bid = parse_price(low) if low.strip() else np.nan
    ask = parse_price(high) if high.strip() else np.nan
    if np.isnan(bid) and np.isnan(ask):
        raise ValueError(f"{text!r} has neither a bid nor an ask; write 0.55..0.60")
    if bid > ask:
        raise ValueError(crossed_quote(bid, ask))
    return bid, ask


def _table(path: str | Path) -> tuple[list[str], Iterator[tuple[int, dict[str, str]]]]:
    """Normalised header and the non-empty rows with their line numbers.

    Commas, semicolons and tabs separate columns. A row with more cells than the header is an
    error: a decimal comma in a comma-separated file (``rain,0,7``) would otherwise read as 0.
    """
    text = read_text(path)
    first = next((line for line in text.splitlines() if line.strip()), "")
    delimiter = max(",;\t", key=first.count)
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    header = [cell.strip().lower() for cell in next((r for r in reader if any(r)), [])]
    for name in header:
        if name and header.count(name) > 1:
            raise ValueError(f"{path}: the column {name!r} appears more than once")

    fix = (
        "write decimals with a point (0.7) or separate the columns with semicolons"
        if delimiter == ","
        else "check the separators"
    )

    def rows() -> Iterator[tuple[int, dict[str, str]]]:
        for cells in reader:
            values = [cell.strip() for cell in cells]
            if not any(values):
                continue
            where = f"{path}:{reader.line_num}"
            if len(values) > len(header):
                raise ValueError(
                    f"{where}: {len(values)} cells, but the header has {len(header)}; {fix}"
                )
            for name, value in zip(header, values, strict=False):
                if value and not name:
                    raise ValueError(f"{where}: the value {value!r} has no column name; {fix}")
            yield reader.line_num, dict(zip(header, values, strict=False))

    return header, rows()


def read_forecasts(path: str | Path, spec: Spec) -> list[ForecastSet]:
    """Read a forecast table and align each group with the specification.

    Only the formulas a group actually forecast are audited, in specification order.
    """
    header, table = _table(path)
    for name in header:
        hit = closest(name, [c for c in COLUMNS if c not in header], 0.8)
        if name not in COLUMNS and hit:
            raise ValueError(f"{path}: unknown column {name!r}; did you mean {hit!r}?")
    if "id" not in header or not {"forecast", "bid", "ask"} & set(header):
        found = ", ".join(name for name in header if name) or "an empty file"
        raise ValueError(
            f"{path}: needs the columns id and forecast (or bid and ask); found {found}"
        )
    groups: dict[str, dict[str, tuple[float, float, float]]] = {}
    for line, row in table:
        where = f"{path}:{line}"
        ident = row.get("id", "")
        if ident not in spec.ids:
            raise ValueError(
                f"{where}: id {ident!r} is not defined in the specification"
                + did_you_mean(ident, spec.ids)
            )
        group = row.get("group", "") or DEFAULT_GROUP
        try:
            entry = (*_row_quote(row), _row_weight(row, "weight" in header))
        except ValueError as exc:
            raise ValueError(f"{where}: {ident}: {exc}") from exc
        bucket = groups.setdefault(group, {})
        if ident in bucket:
            raise ValueError(f"{where}: duplicate forecast for {ident!r} in {group!r}")
        bucket[ident] = entry
    if not groups:
        raise ValueError(f"{path}: no forecasts found below the header")
    return [
        make_set(group, [i for i in spec.ids if i in rows], rows, "weight" in header)
        for group, rows in groups.items()
    ]


def make_set(
    group: str,
    ids: Sequence[str],
    rows: Mapping[str, tuple[float, float, float]],
    weighted: bool = False,
) -> ForecastSet:
    """Forecast set from ``id -> (bid, ask, weight)``."""
    data = np.array([rows[i] for i in ids], dtype=float).reshape(len(ids), 3)
    quotes = Quotes(data[:, 0], data[:, 1])
    values = np.where(quotes.bid == quotes.ask, quotes.bid, np.nan)
    return ForecastSet(
        group,
        tuple(ids),
        values,
        None if quotes.point else quotes,
        data[:, 2] if weighted else None,
    )


def _row_quote(row: Mapping[str, str]) -> tuple[float, float]:
    point, bid, ask = (row.get(c, "") for c in ("forecast", "bid", "ask"))
    if point:
        if bid or ask:
            raise ValueError("give either a forecast or a bid and an ask, not both")
        return parse_quote(point)
    if not bid and not ask:
        raise ValueError("no forecast given")
    low = parse_price(bid) if bid else np.nan
    high = parse_price(ask) if ask else np.nan
    if low > high:
        raise ValueError(crossed_quote(low, high))
    return low, high


def _row_weight(row: Mapping[str, str], weighted: bool) -> float:
    text = row.get("weight", "")
    if not weighted or not text:
        return 1.0
    try:
        weight = float(text)
    except ValueError:
        raise ValueError(f"could not read the weight {text!r}; write a positive number") from None
    if not np.isfinite(weight) or weight <= 0:
        raise ValueError(f"the weight {text!r} must be a positive number")
    return weight
