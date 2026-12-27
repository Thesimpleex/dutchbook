"""The commands behind the command line interface."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, replace
from importlib import resources
from pathlib import Path
from typing import Any, Literal
from urllib.error import URLError
from urllib.parse import urlsplit

import numpy as np
from rich.console import Console
from rich.text import Text

from dutchbook.audit import ENUMERATION_ATOMS, Audit, Repair, audit, repair
from dutchbook.batch import box_distances
from dutchbook.cli import STDOUT
from dutchbook.coherence import DEFAULT_TOL, find_dutch_book
from dutchbook.conflict import Conflict, conflicts, minimal_conflict
from dutchbook.extension import ExtensionBounds, extension_bounds
from dutchbook.inline import parse_given, parse_items
from dutchbook.logic import (
    Atom,
    Formula,
    WorldSpace,
    as_formula,
    collect_atoms,
    parse,
    world_space,
)
from dutchbook.projection import box_gap, euclidean_projection
from dutchbook.quotes import IncoherentForecastsError, find_quote_book
from dutchbook.render import (
    count,
    fixed,
    gain,
    group_table,
    header_line,
    make_console,
    render_audit,
    render_bounds,
    render_bounds_table,
    render_knowledge,
    render_quotes,
    render_repair,
    render_repaired,
    simple_table,
    stake_bound,
)
from dutchbook.spec import ForecastSet, Spec, load_spec, read_forecasts
from dutchbook.suggest import closest, did_you_mean, looks_like_a_typo
from dutchbook.tighten import CoherentQuotes, coherent_quotes

DEMOS = ("weekend", "election", "market")


def run(args: argparse.Namespace) -> int:
    """Dispatch a parsed command line; returns the exit code."""
    handler = {
        "check": cmd_check,
        "demo": cmd_demo,
        "init": cmd_init,
        "audit": cmd_audit,
        "repair": cmd_repair,
        "bounds": cmd_bounds,
        "forecastbench": cmd_forecastbench,
    }[args.command]
    stdout_json = getattr(args, "json", None) == STDOUT
    return handler(args, make_console(getattr(args, "width", None), quiet=stdout_json))


# --- shared pieces ---------------------------------------------------------------------------


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _plain(value: Any) -> Any:
    """JSON-safe copy: numpy scalars become Python numbers and ``nan`` becomes ``null``."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _emit(target: str | None, payload: dict[str, Any]) -> None:
    """Write ``payload`` for ``--json``: to standard output or to a file."""
    if target is None:
        return
    ascii_only = target == STDOUT  # a redirected output need not be able to encode the rest
    text = json.dumps(_plain(payload), indent=2, allow_nan=False, ensure_ascii=ascii_only) + "\n"
    if target == STDOUT:
        sys.stdout.write(text)
    else:
        _write_text(Path(target), text)


@dataclass(frozen=True)
class Job:
    """The forecast sets of one command with their specification and knowledge."""

    spec: Spec
    sets: list[ForecastSet]
    source: str
    notes: tuple[str, ...] = ()

    @property
    def given(self) -> tuple[Formula, ...]:
        return self.spec.given

    def formulas(self, s: ForecastSet) -> list[Formula]:
        return [self.spec.formula(i) for i in s.ids]

    def labels(self, s: ForecastSet) -> list[str]:
        return [str(f) for f in self.formulas(s)]


def _load(args: argparse.Namespace) -> Job:
    spec = load_spec(args.spec)
    sets = read_forecasts(args.forecasts, spec)
    if args.group is not None:
        names = [s.group for s in sets]
        if args.group not in names:
            raise ValueError(
                f"no forecast set named {args.group!r}" + did_you_mean(args.group, names)
            )
        sets = [s for s in sets if s.group == args.group]
    return _job(spec, sets, args.forecasts.name, args)


def _job(spec: Spec, sets: list[ForecastSet], source: str, args: argparse.Namespace) -> Job:
    """Add the knowledge given as options and point out event names that look misspelt."""
    extra = parse_given(args.given, args.exactly_one, args.at_most_one)
    spec = replace(spec, given=(*spec.given, *extra))
    notes = _name_notes(spec)
    for note in notes:
        print(f"dutchbook: note: {note}", file=sys.stderr)
    return Job(spec, sets, source, tuple(notes))


def _name_notes(spec: Spec) -> list[str]:
    """Events that may be misspelt: a new name is a new event, which can hide a conflict.

    Two events that both have a forecast of their own are different on purpose.
    """
    forecast = collect_atoms(spec.formulas)
    own = {f.name for f in spec.formulas if isinstance(f, Atom)}
    names = collect_atoms([*spec.formulas, *spec.given])
    uses = Counter(a for f in (*spec.formulas, *spec.given) for a in f.atoms())
    notes, unlisted = [], []

    def similar(name: str, other: str) -> bool:
        return not {name, other} <= own and looks_like_a_typo(name, other)

    for k, name in enumerate(names):
        if name in spec.atoms:
            continue
        if name not in forecast:
            hit = closest(name, [*forecast, *spec.atoms])
            hint = f"; did you mean '{hit}'?" if hit else ""
            notes.append(
                f"event '{name}' occurs in the background knowledge but in no forecast{hint}"
            )
        elif hit := next((a for a in spec.atoms if similar(name, a)), None):
            notes.append(f"event '{name}' is not listed in [atoms]; did you mean '{hit}'?")
        elif spec.atoms:
            unlisted.append(f"'{name}'")
        else:  # the rarer spelling is the suspect one; of two equally rare ones, the later
            rank = (-uses[name], k)
            earlier = (a for i, a in enumerate(names) if (-uses[a], i) < rank)
            suspects = (
                a
                for a in earlier
                if similar(name, a) and (uses[name] == 1 or a.lower() == name.lower())
            )
            if hit := next(suspects, None):
                notes.append(
                    f"'{name}' and '{hit}' are treated as different events; if they are the same, "
                    "correct the spelling"
                )
    if unlisted:
        shown = ", ".join(unlisted[:5]) + (f" and {len(unlisted) - 5} more" * (len(unlisted) > 5))
        what = "event" if len(unlisted) == 1 else "events"
        verb = "is" if len(unlisted) == 1 else "are"
        notes.append(f"{what} {shown} {verb} not listed in [atoms]; check the spelling")
    return notes


def _audit_one(job: Job, s: ForecastSet, stake_norm: Any, method: Any) -> Audit:
    return audit(
        job.formulas(s),
        None if s.quotes is not None else s.values,
        labels=job.labels(s),
        stake_norm=stake_norm,
        method=method,
        given=job.given,
        quotes=s.quotes,
    )


def _conflict_of(job: Job, s: ForecastSet) -> Conflict:
    return minimal_conflict(
        job.formulas(s),
        None if s.quotes is not None else s.values,
        given=job.given,
        quotes=s.quotes,
    )


def _repair_one(job: Job, s: ForecastSet, divergence: Any, method: Any) -> Repair:
    return repair(
        job.formulas(s),
        s.values,
        labels=job.labels(s),
        divergence=divergence,
        method=method,
        given=job.given,
        weights=s.weights,
    )


def _tighten(job: Job, s: ForecastSet) -> CoherentQuotes:
    assert s.quotes is not None
    return coherent_quotes(job.formulas(s), s.quotes, given=job.given, widen=True)


# --- machine-readable results ----------------------------------------------------------------


def _side(s: ForecastSet) -> dict[str, Any]:
    if s.quotes is None:
        return {}
    pairs = zip(s.ids, s.quotes.bid, s.quotes.ask, strict=True)
    return {"quotes": {i: {"bid": b, "ask": a} for i, b, a in pairs}}


def _audit_json(
    job: Job, s: ForecastSet, a: Audit, conflict: Conflict, stake_norm: str, scale: float
) -> dict[str, Any]:
    spec, ids = job.spec, s.ids
    return {
        "group": s.group,
        "coherent": a.coherent,
        "stake_norm": stake_norm,
        "guaranteed_profit": a.book.profit * scale,
        "distances": a.distances,
        "all_worlds_listed": a.exhaustive,
        "forecasts": dict(zip(ids, a.forecasts, strict=True)),
        **_side(s),
        "conflict": {
            "ids": [ids[j] for j in conflict],
            "profit_per_unit_stake": conflict.profit,
        },
        "orders": [
            {
                "id": ids[o.index],
                "formula": str(spec.formula(ids[o.index])),
                "side": o.side,
                "price": o.price,
                "stake": o.stake,
            }
            for o in a.book.orders(a.forecasts, list(ids), scale)
        ],
        "payoffs": [
            {"world": a.space.describe_world(w), "net_payoff": float(a.book.payoffs[w] * scale)}
            for w in range(a.space.W.shape[0])
        ],
    }


def _certificate_json(s: ForecastSet, rep: Repair) -> dict[str, Any]:
    c = rep.certificate
    out: dict[str, Any] = {
        "group": s.group,
        "divergence": rep.divergence,
        "scoring": c.scoring,
        "guaranteed_improvement": c.divergence,
        "min_improvement": rep.guaranteed_improvement,
        "duality_gap": c.gap,
        "holds": c.holds,
        "all_worlds_listed": rep.exhaustive,
    }
    if c.weights is not None:
        out["scoring"] = "weighted brier"
        out["weights"] = dict(zip(s.ids, c.weights, strict=True))
    out["worlds"] = [
        {
            "world": rep.space.describe_world(w),
            "score_before": c.score_before[w],
            "score_after": c.score_after[w],
            "improvement": c.improvement[w],
        }
        for w in range(rep.space.W.shape[0])
    ]
    return out


def _tight_json(s: ForecastSet, t: CoherentQuotes) -> dict[str, Any]:
    pairs = zip(s.ids, t.bid, t.ask, strict=True)
    return {
        **_side(s),
        "coherent_quotes": {i: {"bid": b, "ask": a} for i, b, a in pairs},
        "widening": t.widening,
    }


# --- check, demo, init -----------------------------------------------------------------------


def cmd_check(args: argparse.Namespace, console: Console) -> int:
    if not args.items:
        raise ValueError(
            'nothing to check; give at least one forecast, e.g. dutchbook check "rain = 0.7" '
            '"rain & wind = 0.8"'
        )
    spec, forecasts = parse_items(args.items)
    job = _job(spec, [forecasts], "command line", args)
    header_line(console, "dutchbook check", [count(len(forecasts.ids), "forecast")])
    return _full_check(job, args, console)


def _full_check(job: Job, args: argparse.Namespace, console: Console) -> int:
    """Audit of a single forecast set, followed by its repaired values."""
    s = job.sets[0]
    result = _audit_one(job, s, args.stake_norm, args.method)
    conflict = _conflict_of(job, s)
    render_knowledge(console, job.given)
    render_audit(
        console,
        result,
        args.stake_norm,
        scale=args.stake,
        descriptions=job.spec.atoms,
        conflict=conflict,
    )
    entry = _audit_json(job, s, result, conflict, args.stake_norm, args.stake)
    if s.quotes is None:
        rep = _repair_one(job, s, "brier", args.method)
        if not result.coherent:
            render_repaired(console, rep)
        entry["repaired"] = dict(zip(s.ids, rep.repaired, strict=True))
        entry["guaranteed_brier_improvement"] = rep.certificate.divergence
    else:
        tight = _tighten(job, s)
        render_quotes(console, result.labels, tight)
        entry.update(_tight_json(s, tight))
    payload = {
        "source": job.source,
        "notes": job.notes,
        "stake_norm": args.stake_norm,
        "scale": args.stake,
        "given": [f.ascii() for f in job.given],
        "groups": [entry],
    }
    _emit(getattr(args, "json", None), payload)
    return 0 if result.coherent else 1


def cmd_demo(args: argparse.Namespace, console: Console) -> int:
    if args.name not in DEMOS:
        raise ValueError(f"no example named {args.name!r}" + did_you_mean(args.name, DEMOS))
    folder = resources.files("dutchbook") / "examples"
    with (
        resources.as_file(folder / f"{args.name}.toml") as spec_path,
        resources.as_file(folder / f"{args.name}.csv") as data_path,
    ):
        spec = load_spec(spec_path)
        sets = read_forecasts(data_path, spec)
    job = Job(spec, sets, f"{args.name} example")
    header_line(console, f"dutchbook demo {args.name}", [spec.title])
    console.print("hypothetical numbers", style="dim")
    settings = argparse.Namespace(stake_norm="l1", stake=1.0, method="auto", json=None)
    _full_check(job, settings, console)
    console.print()
    note = " (without the weights, which need a file)" if sets[0].weights is not None else ""
    console.print(f"The same from the command line{note}", style="bold")
    console.print(f"  {_as_command(job)}", soft_wrap=True, markup=False)
    others = ", ".join(f"dutchbook demo {n}" for n in DEMOS if n != args.name)
    console.print(f"more examples: {others}", style="dim")
    return 0


def _as_command(job: Job) -> str:
    """A ``dutchbook check`` line equivalent to a job (weights cannot be typed inline)."""
    s = job.sets[0]
    words = ["dutchbook check"]
    for j, f in enumerate(job.formulas(s)):
        if s.quotes is None:
            value = f"{s.values[j]:g}"
        else:
            value = f"{s.quotes.bid[j]:g}..{s.quotes.ask[j]:g}"
        words.append(f'"{f.ascii()} = {value}"')
    words += [f'--given "{f.ascii()}"' for f in job.given]
    return " ".join(words)


STARTER_CSV = """\
id,forecast
rain,0.70
wind,0.40
both,0.55
"""
STARTER_TOML = """\
# Which event does each id in forecasts.csv refer to?
# Operators: & (and), | (or), ~ (not), -> (implies), <-> (iff).
title = "My forecasts"

[atoms]                       # optional: a description of each event
rain = "It rains on Saturday"
wind = "The wind exceeds 40 km/h on Saturday"

[formulas]                    # id = "formula"
rain = "rain"
wind = "wind"
both = "rain & wind"

# Optional: what is certain. Remove the # in front of the lines you need.
# [knowledge]
# always = ["wind -> rain"]
# exactly_one = [["A", "B", "C"]]
# at_most_one = [["D", "E"]]

# Further columns for forecasts.csv:
#   group      several forecast sets in one file
#   weight     confidence in a forecast; larger weights move less in a repair
#   bid, ask   a price with a spread instead of a single forecast
"""


def cmd_init(args: argparse.Namespace, console: Console) -> int:
    files = {
        args.folder / "forecasts.csv": STARTER_CSV,
        args.folder / "events.toml": STARTER_TOML,
    }
    taken = [str(path) for path in files if path.exists()]
    if taken and not args.force:
        raise ValueError(
            f"{' and '.join(taken)} already exist{'s' if len(taken) == 1 else ''}; "
            "choose another folder or add --force to overwrite"
        )
    for path, text in files.items():
        _write_text(path, text)
        console.print(f"wrote {path}", markup=False)
    data, spec = (_shell(path) for path in files)
    console.print("\nNext", style="bold")
    console.print(f"  dutchbook audit {data} --spec {spec}", soft_wrap=True, markup=False)
    console.print(f"  dutchbook repair {data} --spec {spec}", soft_wrap=True, markup=False)
    return 0


def _shell(path: Path) -> str:
    text = str(path)
    return f'"{text}"' if " " in text else text


# --- audit -----------------------------------------------------------------------------------


Shapes = list[tuple[WorldSpace, list[int]]]


def _by_shape(job: Job) -> Shapes | None:
    """Worlds and member positions of the sets that forecast the same events.

    ``None`` when some set has too many events to list its worlds.
    """
    groups: dict[tuple[str, ...], list[int]] = {}
    for k, s in enumerate(job.sets):
        groups.setdefault(s.ids, []).append(k)
    out = []
    for members in groups.values():
        fs = job.formulas(job.sets[members[0]])
        if len(collect_atoms([*fs, *job.given])) > ENUMERATION_ATOMS:
            return None
        out.append((world_space(fs, given=job.given), members))
    return out


def _boxes(job: Job, members: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    sets = [job.sets[k] for k in members]
    lower = np.array([s.values if s.quotes is None else s.quotes.lower for s in sets])
    upper = np.array([s.values if s.quotes is None else s.quotes.upper for s in sets])
    return lower, upper


@dataclass(frozen=True)
class Row:
    """One line of the overview of forecast sets."""

    group: str
    forecasts: int
    profit: float
    distance: float
    quoted: bool


def _distances(
    job: Job, shapes: Shapes, norms: Sequence[Literal["linf", "l1"]]
) -> list[dict[str, float]]:
    """Distances of every set to coherence: stacked LPs, and Wolfe's algorithm for ℓ2."""
    out: list[dict[str, float]] = [{} for _ in job.sets]
    for space, members in shapes:
        lower, upper = _boxes(job, members)
        for norm in norms:
            values, _ = box_distances(space.W, lower, upper, norm)
            for k, v in zip(members, values, strict=True):
                out[k][norm] = float(v)
        for k, lo, hi in zip(members, lower, upper, strict=True):
            point = bool((lo == hi).all())
            gap = (
                euclidean_projection(space.W, lo).point - lo
                if point
                else box_gap(space.W, lo, hi)[1]
            )
            out[k]["l2"] = float(np.linalg.norm(gap))
    return out


def _audit_all(job: Job, shapes: Shapes, stake_norm: Any) -> list[Audit]:
    """Full audits of many sets that share their worlds and distance programs."""
    distances = _distances(job, shapes, ("linf", "l1"))
    out: dict[int, Audit] = {}
    for space, members in shapes:
        labels = tuple(str(f) for f in space.formulas)
        for k in members:
            s = job.sets[k]
            book = (
                find_dutch_book(space.W, s.values, stake_norm)
                if s.quotes is None
                else find_quote_book(space.W, s.quotes, stake_norm)
            )
            out[k] = Audit(space, labels, s.values, book, distances[k], quotes=s.quotes)
    return [out[k] for k in range(len(job.sets))]


def _all_conflicts(job: Job, shapes: Shapes | None) -> list[Conflict]:
    if shapes is None:
        return [_conflict_of(job, s) for s in job.sets]
    out: dict[int, Conflict] = {}
    for space, members in shapes:
        found = conflicts(space.W, *_boxes(job, members))
        out.update({k: Conflict(ix, p) for k, (ix, p) in zip(members, found, strict=True)})
    return [out[k] for k in range(len(job.sets))]


def cmd_audit(args: argparse.Namespace, console: Console) -> int:
    job = _load(args)
    several = len(job.sets) > 1
    shapes = _by_shape(job) if several and args.method != "column-generation" else None
    results: list[Audit] = []
    if shapes is not None and args.json is None and args.html is None:
        norm: Literal["linf", "l1"] = "l1" if args.stake_norm == "linf" else "linf"
        dists = _distances(job, shapes, () if args.stake_norm == "l2" else (norm,))
        key = "l2" if args.stake_norm == "l2" else norm
        rows = [
            Row(
                s.group,
                len(s.ids),
                d[key] if d[key] > DEFAULT_TOL else 0.0,
                d["l2"],
                s.quotes is not None,
            )
            for s, d in zip(job.sets, dists, strict=True)
        ]
    else:
        if shapes is not None:
            results = _audit_all(job, shapes, args.stake_norm)
        else:
            results = [_audit_one(job, s, args.stake_norm, args.method) for s in job.sets]
        rows = [
            Row(s.group, len(s.ids), a.book.profit, a.distances["l2"], s.quotes is not None)
            for s, a in zip(job.sets, results, strict=True)
        ]
    profits = np.round([r.profit for r in rows], 10)  # ties go to the first set in the file
    k = int(np.argmax(profits))
    worst_set = job.sets[k]
    worst = results[k] if results else _audit_one(job, worst_set, args.stake_norm, args.method)
    found = _all_conflicts(job, shapes) if args.json is not None and several else None
    conflict = found[k] if found else _conflict_of(job, worst_set)

    header_line(console, "dutchbook audit", [args.forecasts.name, *_counts(job, worst)])
    render_knowledge(console, job.given)
    if several:
        order = np.argsort(-profits, kind="stable")
        console.print()
        console.print(_summary_table([rows[i] for i in order], args.stake))
        bad = sum(r.profit > 0 for r in rows)
        note = f"{bad} of {len(rows)} forecast sets are incoherent"
        console.print(note + ("; the worst one in detail:" if bad else ""), style="dim")
    render_audit(
        console,
        worst,
        args.stake_norm,
        scale=args.stake,
        descriptions=job.spec.atoms,
        group=worst_set.group if several else None,
        conflict=conflict,
    )
    if args.html:
        from dutchbook.report import audit_report_html

        page = audit_report_html(
            [(s.group, a) for s, a in zip(job.sets, results, strict=True)],
            title=job.spec.title or "Coherence audit",
            source=args.forecasts.name,
            descriptions=job.spec.atoms,
            stake_norm_text=stake_bound(args.stake_norm, args.stake),
            scale=args.stake,
            conflict=conflict,
        )
        _write_text(args.html, page)
        console.print(f"\nHTML report written to {args.html}", style="dim", soft_wrap=True)
    if args.json is not None:
        entries = [
            _audit_json(job, s, a, c, args.stake_norm, args.stake)
            for s, a, c in zip(job.sets, results, found or [conflict], strict=True)
        ]
        payload = {
            "source": args.forecasts.name,
            "notes": job.notes,
            "stake_norm": args.stake_norm,
            "scale": args.stake,
            "given": [f.ascii() for f in job.given],
            "groups": entries,
        }
        _emit(args.json, payload)
    return 1 if any(r.profit > 0 for r in rows) else 0


def _counts(job: Job, a: Audit | Repair) -> list[str]:
    if len(job.sets) > 1:
        return [count(len(job.sets), "forecast set")]
    out = [count(len(a.labels), "forecast"), count(len(a.space.atoms), "basic event")]
    if a.exhaustive:
        out.append(count(a.space.W.shape[0], "world"))
    return out


def _summary_table(rows: Sequence[Row], scale: float) -> Any:
    table = group_table()
    table.add_column("Forecasts", justify="right", no_wrap=True)
    table.add_column("Status", no_wrap=True)
    table.add_column("Guaranteed\nprofit", justify="right", no_wrap=True)
    table.add_column("Euclidean\ndistance", justify="right", no_wrap=True)
    for r in rows:
        bad = r.profit > 0
        good = "no Dutch book" if r.quoted else "coherent"
        status = Text("incoherent", "red") if bad else Text(good, "green")
        cells = (fixed(r.profit * scale), fixed(r.distance if bad else 0.0))
        table.add_row(r.group, str(r.forecasts), status, *cells)
    return table


# --- repair ----------------------------------------------------------------------------------


def cmd_repair(args: argparse.Namespace, console: Console) -> int:
    job = _load(args)
    if args.divergence == "kl" and any(s.quotes is not None for s in job.sets):
        raise ValueError("--divergence kl needs single forecasts, not a bid and an ask")
    done: list[tuple[ForecastSet, Repair | CoherentQuotes]] = []
    for s in job.sets:
        if s.quotes is None:
            done.append((s, _repair_one(job, s, args.divergence, args.method)))
        else:
            done.append((s, _tighten(job, s)))
    points = [(s, r) for s, r in done if isinstance(r, Repair)]
    spreads = [(s, t) for s, t in done if isinstance(t, CoherentQuotes)]
    kind = "Brier projection" if args.divergence == "brier" else "KL projection"
    if len(done) > 1:
        info = [count(len(done), "forecast set")]
    else:
        info = _counts(job, points[0][1]) if points else [count(len(done[0][0].ids), "quote")]
    kinds = ([kind] if points else []) + (["tightest quotes"] if spreads else [])
    header_line(console, "dutchbook repair", [args.forecasts.name, *kinds, *info])
    render_knowledge(console, job.given)
    if points:
        _repair_points(job, points, console, len(done) > 1)
    if spreads:
        _repair_spreads(job, spreads, console, len(done) > 1)
    if args.out:
        _write_repaired(args.out, done)
        console.print(f"\nRepaired forecasts written to {args.out}", style="dim", soft_wrap=True)
    if args.certificate:
        entries = [_certificate_json(s, r) for s, r in points]
        entries += [{"group": s.group, **_tight_json(s, t)} for s, t in spreads]
        _write_text(args.certificate, json.dumps(_plain(entries), indent=2) + "\n")
        gap = "" if args.out else "\n"
        console.print(
            f"{gap}Certificate written to {args.certificate}", style="dim", soft_wrap=True
        )
    if args.json is not None:
        groups = []
        for s, r in done:
            if isinstance(r, Repair):
                entry = _certificate_json(s, r)
                entry["forecasts"] = dict(zip(s.ids, s.values, strict=True))
                entry["repaired"] = dict(zip(s.ids, r.repaired, strict=True))
            else:
                entry = {"group": s.group, **_tight_json(s, r)}
            groups.append(entry)
        payload = {
            "source": args.forecasts.name,
            "notes": job.notes,
            "divergence": args.divergence,
            "given": [f.ascii() for f in job.given],
            "groups": groups,
        }
        _emit(args.json, payload)
    return 0


def _repair_points(
    job: Job, points: Sequence[tuple[ForecastSet, Repair]], console: Console, several: bool
) -> None:
    ranked = sorted(points, key=lambda r: -r[1].certificate.divergence)
    if several:
        table = group_table()
        table.add_column("D(p, q)", justify="right", no_wrap=True)
        table.add_column("Min improvement", justify="right", no_wrap=True)
        table.add_column("Dominance")
        for s, rep in ranked:
            c = rep.certificate
            ok = Text("holds", "green") if c.holds else Text("VIOLATED", "bold red")
            table.add_row(
                s.group, gain(c.divergence), gain(max(rep.guaranteed_improvement, 0.0)), ok
            )
        console.print()
        console.print(table)
    worst_set, worst = ranked[0]
    render_repair(
        console,
        worst,
        descriptions=job.spec.atoms,
        group=worst_set.group if several else None,
    )


def _repair_spreads(
    job: Job,
    spreads: Sequence[tuple[ForecastSet, CoherentQuotes]],
    console: Console,
    several: bool,
) -> None:
    ranked = sorted(spreads, key=lambda r: -r[1].widening)
    if several:
        table = group_table()
        table.add_column("Widening needed", justify="right", no_wrap=True)
        for s, t in ranked:
            table.add_row(s.group, fixed(t.widening, 4))
        console.print()
        console.print(table)
    worst_set, worst = ranked[0]
    if several:
        console.print(f"\n{worst_set.group}", style="dim")
    render_quotes(console, job.labels(worst_set), worst)


def _write_repaired(
    path: Path, done: Sequence[tuple[ForecastSet, Repair | CoherentQuotes]]
) -> None:
    """Repaired forecasts in the input format, so that they can be audited again."""
    spread = any(isinstance(r, CoherentQuotes) for _, r in done)
    weighted = any(s.weights is not None for s, _ in done)
    columns = ["group", "id", "forecast"]
    columns += ["bid", "ask"] if spread else []
    columns += ["weight"] if weighted else []
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(columns)
        for s, r in done:
            for j, ident in enumerate(s.ids):
                row = {"group": s.group, "id": ident}
                if isinstance(r, Repair):
                    row["forecast"] = f"{r.repaired[j]:.10g}"
                else:
                    row["bid"], row["ask"] = f"{r.bid[j]:.10g}", f"{r.ask[j]:.10g}"
                if s.weights is not None:
                    row["weight"] = f"{s.weights[j]:.10g}"
                writer.writerow([row.get(c, "") for c in columns])


# --- bounds ----------------------------------------------------------------------------------


def _target(spec: Spec, text: str) -> Formula:
    """The formula to bound: an id of the specification or a formula over its events."""
    known = [*collect_atoms([*spec.formulas, *spec.given]), *spec.atoms]
    if text in spec.ids and text not in known:
        return spec.formula(text)
    try:
        target = parse(text)
    except ValueError as exc:
        raise ValueError(f"--formula: {exc}") from exc
    for name in target.atoms():
        if name not in known:
            raise ValueError(
                f"--formula: event '{name}' occurs in no forecast"
                + did_you_mean(name, [*dict.fromkeys(known), *spec.ids])
            )
    return target


def cmd_bounds(args: argparse.Namespace, console: Console) -> int:
    job = _load(args)
    target = _target(job.spec, args.formula)
    found: list[tuple[ForecastSet, ExtensionBounds | IncoherentForecastsError]] = []
    for s in job.sets:
        values = None if s.quotes is not None else s.values
        try:
            interval = extension_bounds(
                job.formulas(s), values, target, given=job.given, quotes=s.quotes
            )
            found.append((s, interval))
        except IncoherentForecastsError as exc:
            found.append((s, exc))
    broken = [(s, b) for s, b in found if isinstance(b, IncoherentForecastsError)]
    if len(found) == 1:
        s, only = found[0]
        if isinstance(only, IncoherentForecastsError):
            console.print(Text(f"INCOHERENT  {only}", style="bold red"))
        else:
            header_line(
                console, "dutchbook bounds", [args.forecasts.name, count(len(s.ids), "forecast")]
            )
            render_knowledge(console, job.given)
            render_bounds(console, args.formula, only, s.ids)
    else:
        header_line(
            console, "dutchbook bounds", [args.forecasts.name, f"{len(found)} forecast sets"]
        )
        render_knowledge(console, job.given)
        render_bounds_table(console, str(as_formula(target)), [(s.group, b) for s, b in found])
    groups = []
    for s, b in found:
        bad = isinstance(b, IncoherentForecastsError)
        groups.append(
            {
                "group": s.group,
                "coherent": not bad,
                "lower": None if isinstance(b, IncoherentForecastsError) else b.lower,
                "upper": None if isinstance(b, IncoherentForecastsError) else b.upper,
                "distance": b.distance if isinstance(b, IncoherentForecastsError) else 0.0,
            }
        )
    payload = {
        "source": args.forecasts.name,
        "notes": job.notes,
        "formula": target.ascii(),
        "given": [f.ascii() for f in job.given],
        "groups": groups,
    }
    _emit(args.json, payload)
    return 1 if broken else 0


# --- forecastbench ---------------------------------------------------------------------------


def _status(console: Console, message: str) -> AbstractContextManager[Any]:
    """A spinner on interactive terminals, nothing when output is piped."""
    if console.quiet or not sys.stdout.isatty():
        return nullcontext()
    return console.status(message)


def _snapshot(raw: Path, update: bool, console: Console) -> dict[str, Any]:
    """The snapshot on disk; fetched if there is none or ``update`` asks for the published one."""
    from rich.progress import (
        BarColumn,
        DownloadColumn,
        Progress,
        TextColumn,
        TransferSpeedColumn,
    )

    from dutchbook import forecastbench

    archive = raw / forecastbench.SNAPSHOT_NAME
    earlier = forecastbench.describe_snapshot(raw) if archive.exists() else {}
    if earlier and not update:
        return earlier
    host = urlsplit(forecastbench.SNAPSHOT_URL).netloc

    def progress(done: int, total: int) -> None:
        if done == 0:
            size = f", {total / 1e6:.0f} MB," if total else ""
            _announce(f"downloading the ForecastBench snapshot{size} from {host} to {raw}")
        bar.update(task, completed=done, total=total or None)

    with Progress(
        TextColumn("downloading ForecastBench snapshot"),
        BarColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
        console=console,
        transient=True,
    ) as bar:
        task = bar.add_task("dl", total=None)
        try:
            manifest = forecastbench.download_snapshot(raw, progress=progress, update=update)
        except URLError as exc:
            hint = (
                f"run without --update to use the snapshot in {raw}"
                if earlier
                else f"{raw} has no snapshot yet, so the first run needs a connection"
            )
            raise OSError(f"no connection to {host} ({exc.reason}); {hint}") from exc
    if earlier.get("sha256") == manifest["sha256"]:
        _announce(f"the snapshot in {raw} is the one offered online")
    elif earlier:
        for path in raw.glob(archive.name.replace(".", "-*.", 1)):
            if forecastbench.file_sha256(path) == earlier["sha256"]:
                _announce(f"the earlier snapshot is kept as {path}")
    return manifest


def _announce(message: str) -> None:
    print(f"dutchbook: {message}", file=sys.stderr, flush=True)


def cmd_forecastbench(args: argparse.Namespace, console: Console) -> int:
    from dutchbook import benchmark, forecastbench

    raw = args.raw_dir
    target = raw / forecastbench.SNAPSHOT_NAME
    if args.no_download and not target.exists():
        raise FileNotFoundError(f"{target}: file not found; run without --no-download to fetch it")
    manifest = _snapshot(raw, args.update, console)
    with _status(console, "reading combination tuples"):
        table = forecastbench.load_tuples(raw, args.cache_dir)
    rounds = list(table.rounds)
    selected = rounds if args.round_date is None else [args.round_date]
    for r in selected:
        if r not in rounds:
            raise ValueError(
                f"round {r!r} has no combination questions; available: {', '.join(rounds)}"
            )
    mask = np.isin(table.round_idx, [rounds.index(r) for r in selected])
    sub = table.select(mask)
    round_label = f"round {selected[0]}" if len(selected) == 1 else f"{len(selected)} rounds"
    variants = [v for v in benchmark.variants(sub) if v]
    variant = None if args.all_variants else _variant(args.variant, variants, round_label)
    with _status(console, "computing exact Dutch books and projections (cached per round)"):
        metrics = benchmark.cached_metrics(
            table, selected, args.cache_dir, forecastbench.snapshot_digest(raw), args.workers
        )
    sub_metrics = metrics.select(mask)
    rows = benchmark.model_rows(sub, sub_metrics)
    listed = _listed_rows(rows, variant, args.min_tuples)
    overall = benchmark.overall_summary(sub, sub_metrics)
    date = forecastbench.snapshot_date(manifest)
    header_line(
        console,
        "dutchbook forecastbench",
        [
            round_label,
            f"snapshot {date or manifest['sha256'][:8]}",
            f"{overall['n_tuples']:,} tuples",
            f"{overall['n_models']} configurations",
        ],
    )
    console.print()
    console.print(
        Text.assemble(
            ("Caveat  ", "bold yellow"),
            "each joint cell was elicited in a separate prompt, so part of the incoherence is an "
            "elicitation artefact; the renormalised column rescales the four cells to sum to one.",
        ),
        width=min(console.width, 100),
    )
    note = ""
    if not args.all_variants and variant != (args.variant or DEFAULT_VARIANT):
        what = repr(variant) if variant else "every configuration"
        note = f"this snapshot has no {DEFAULT_VARIANT!r} forecasts; the table lists {what}"
        others = ", ".join(v for v in variants if v != variant)
        console.print(
            Text.assemble(("\nVariant  ", "bold yellow"), f"{note}. Others: {others or 'none'}."),
            width=min(console.width, 100),
        )
    console.print()
    console.print(_leaderboard_table(listed[: args.top], variant, console.width))
    scope = variant or "all variants"
    shown = min(len(listed), args.top)
    console.print(
        f"{shown} of {len(listed)} configurations, most coherent first ({scope}, "
        f"{args.min_tuples}+ tuples)\nprofit: guaranteed gain per unit of total stake\n"
        "Brier: mean score of the resolved tuples, lower is better",
        style="dim",
    )
    if args.html:
        from dutchbook.report import forecastbench_report_html

        _write_text(args.html, forecastbench_report_html(overall, listed, manifest))
        console.print(f"\nHTML report written to {args.html}", style="dim", soft_wrap=True)
    _emit(
        args.json,
        {
            "rounds": selected,
            "snapshot": manifest,
            "variant": variant,
            "variants": variants,
            "notes": [note] if note else [],
            "overall": overall,
            "configurations": listed,
        },
    )
    return 0


DEFAULT_VARIANT = "zero shot"


def _variant(asked: str | None, found: Sequence[str], where: str) -> str | None:
    """The prompt variant to list: the one asked for, or the default or what comes closest.

    ``None`` stands for every configuration, if none of them names a variant.
    """
    if asked is None:
        close = [v for v in found if v.startswith(DEFAULT_VARIANT)]
        return DEFAULT_VARIANT if DEFAULT_VARIANT in found else next(iter([*close, *found]), None)
    if asked not in found:
        raise ValueError(
            f"this snapshot has no variant {asked!r} in {where}; "
            f"available: {', '.join(found) or 'none'}"
        )
    return asked


def _listed_rows(
    rows: list[dict[str, Any]], variant: str | None, min_tuples: int
) -> list[dict[str, Any]]:
    keep = [
        r
        for r in rows
        if r["kind"] == "model"
        and r["share_independence_constructed"] < 0.9
        and variant in (None, r["variant"])
    ]
    listed = [r for r in keep if r["n_tuples"] >= min_tuples]
    if not listed:
        most = max((int(r["n_tuples"]) for r in keep), default=0)
        raise ValueError(
            f"no configuration has {min_tuples:,} tuples, the largest has {most:,}; "
            "choose a smaller --min-tuples"
        )
    return sorted(listed, key=lambda r: r["mean_arbitrage"])


def _leaderboard_table(rows: Sequence[dict[str, Any]], variant: str | None, width: int) -> Any:
    """Leaderboard; a variant common to all rows leaves the names where there is no room for it."""
    table = simple_table()
    table.add_column("Model configuration", overflow="fold")
    for head in (
        "Tuples",
        "Profit\n≥ 5%",
        "Mean\nprofit",
        "Renor-\nmalised",
        "Brier\nstated",
        "Brier\nrepaired",
    ):
        table.add_column(head, justify="right", no_wrap=True)
    longest = max((len(str(r["model"])) for r in rows), default=0)
    narrow = width < max(100, longest + 54)
    suffix = f" ({variant})" if variant and narrow else ""
    for r in rows:
        has = "brier_raw" in r
        table.add_row(
            str(r["model"]).removesuffix(suffix),
            f"{int(r['n_tuples']):,}",
            f"{100 * r['share_arbitrage_ge_5pct']:.0f}%",
            Text(f"{r['mean_arbitrage']:.3f}", style="bold"),
            f"{r['mean_arbitrage_after_renorm']:.3f}",
            f"{r['brier_raw']:.3f}" if has else "n/a",
            Text(f"{r['brier_projected']:.3f}", style="green") if has else "n/a",
        )
    return table
