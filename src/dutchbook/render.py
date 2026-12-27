"""Terminal rendering of audits, repairs and extension bounds with ``rich``."""

from __future__ import annotations

import math
import os
import sys
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np
from rich import box
from rich.console import Console
from rich.padding import Padding
from rich.table import Table
from rich.text import Text

from dutchbook.audit import Audit, Repair
from dutchbook.coherence import DEFAULT_TOL, Order
from dutchbook.conflict import Conflict
from dutchbook.extension import ExtensionBounds
from dutchbook.logic import Formula, collect_atoms
from dutchbook.quotes import IncoherentForecastsError, Quotes
from dutchbook.tighten import CoherentQuotes

_BOUNDED = {"l1": "total stake", "linf": "each stake", "l2": "Euclidean stake norm"}
_UNIT = {
    "l1": "per unit of total stake",
    "linf": "with every stake at most 1",
    "l2": "per unit of Euclidean stake norm",
}
_DISTANCE_NAME = {"linf": "sup-norm", "l1": "ℓ1", "l2": "Euclidean"}
_PRICED_BY = {"l1": "linf", "linf": "l1", "l2": "l2"}
"""The distance to coherence that equals the profit for a bound on the stakes."""


class _Console(Console):
    def on_broken_pipe(self) -> None:
        """Go on without output when the reader (``head``, ``less``) has gone.

        Files are still written and the exit status still tells the result.
        """
        self.quiet = True
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())

    def print(self, *objects: Any, **kwargs: Any) -> None:
        try:
            super().print(*objects, **kwargs)
        except BrokenPipeError:  # rich before 13.8 has no hook for this
            self.on_broken_pipe()


def make_console(width: int | None = None, quiet: bool = False) -> Console:
    """Console that prints text as it is: ``[x]`` and ``:x:`` in names are not markup.

    Output that goes to a file or a pipe is the same on Windows as elsewhere; rich would take it
    for an old Windows console there, which has one column less.
    """
    legacy = None if sys.stdout.isatty() else False
    return _Console(
        highlight=False, width=width, quiet=quiet, markup=False, emoji=False, legacy_windows=legacy
    )


def simple_table() -> Table:
    return Table(box=box.SIMPLE_HEAD, pad_edge=False, show_edge=False, header_style="bold")


def group_table() -> Table:
    """Table with one row per forecast set."""
    table = simple_table()
    table.add_column("Forecast set", overflow="fold", min_width=20)
    return table


def count(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def stake_bound(stake_norm: str, scale: float = 1.0) -> str:
    """The bound on the bettor's stakes in words, e.g. ``total stake at most 100``."""
    return f"{_BOUNDED[stake_norm]} at most {scale:g}"


def price(p: float, digits: int = 4) -> str:
    """Probability with at most ``digits`` decimals, trailing zeros trimmed (keeps two)."""
    s = f"{p:.{digits}f}".rstrip("0")
    return s + "0" * max(0, 2 - (len(s) - s.index(".") - 1))


def fixed(x: float, digits: int = 3) -> str:
    """Fixed-point text that does not depend on solver noise.

    A value too small for ``digits`` decimals gets two significant digits instead of a zero.
    """
    x = round(float(x), 10)
    if 1e-9 <= abs(x) < 10**-digits:
        return np.format_float_positional(x, precision=2, fractional=False, trim="-")
    return f"{x if abs(x) >= 1e-9 else 0.0:.{digits}f}"


def gain(x: float) -> str:
    """Improvement of a score with four decimals, or two significant digits when it is tiny."""
    x = float(x)
    return f"{x:.1e}" if 0 < x < 1e-4 else fixed(x, 4)


def side_price(p: float) -> str:
    """Price of one side of a quote; a dash when the side is not quoted."""
    return "-" if np.isnan(p) else price(p)


def signed(x: float, digits: int = 3) -> str:
    if abs(x) < 0.5 * 10**-digits:
        return f"{0.0:.{digits}f}"
    return f"{round(float(x), 10):+.{digits}f}"


def header_line(console: Console, title: str, parts: Sequence[str]) -> None:
    """Title and facts on one line; on a narrow terminal the line breaks between facts."""
    line = Text(title, style="bold")
    for part in parts:
        if line.cell_len + 5 + len(part) > console.width:
            console.print(line)
            line = Text(part, style="dim")
        else:
            line.append(f"  ·  {part}", style="dim")
    console.print(line)


def atom_legend(console: Console, descriptions: dict[str, str], atoms: Sequence[str]) -> None:
    """Print ``atom  description`` lines, truncated to the console width."""
    shown = [(a, descriptions[a]) for a in atoms if a in descriptions]
    if not shown:
        return
    console.print("Events", style="bold")
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold")
    grid.add_column()
    for atom, text in shown:
        grid.add_row(atom, text)
    console.print(Padding(grid, (0, 0, 0, 2), expand=False))


def orders_table(orders: Sequence[Order]) -> Table:
    table = simple_table()
    table.add_column("#", justify="right", no_wrap=True, style="dim")
    table.add_column("Side", no_wrap=True)
    table.add_column("Contract on", overflow="fold")
    table.add_column("Price", justify="right", no_wrap=True)
    table.add_column("Stake", justify="right", no_wrap=True)
    table.add_column("Cash now", justify="right", no_wrap=True)
    for k, o in enumerate(orders, start=1):
        side = Text(o.side, style="green" if o.side == "BUY" else "red")
        cash = -o.cost
        table.add_row(str(k), side, o.label, price(o.price), fixed(o.stake), signed(cash))
    return table


def world_names(audit: Audit, orders: Sequence[Order]) -> dict[int, str]:
    """Rows of the worlds to list, with their names.

    When only some worlds were generated, a name mentions just the events of the bets, and
    worlds that agree on those are listed once: every bet pays the same in them.
    """
    space = audit.space
    if audit.exhaustive:
        return {w: space.describe_world(w) for w in range(space.W.shape[0])}
    used = set(collect_atoms([space.formulas[o.index] for o in orders]))
    on = [k for k, a in enumerate(space.atoms) if a in used]
    short = replace(
        space, atoms=tuple(space.atoms[k] for k in on), assignments=space.assignments[:, on]
    )
    names: dict[str, int] = {}
    for w in range(space.W.shape[0]):
        names.setdefault(short.describe_world(w), w)
    return {w: name for name, w in names.items()}


def payoff_digits(profit: float) -> int:
    """Decimals that show a guaranteed profit with at least two significant digits."""
    return 3 if profit >= 1e-3 or profit < 1e-9 else 1 - math.floor(math.log10(profit))


def payoff_table(
    audit: Audit, orders: Sequence[Order], scale: float, width: int | None = None
) -> Table:
    """Net payoff in every distinct world, per bet as well when that fits into ``width``."""
    book, space = audit.book, audit.space
    table = simple_table()
    table.add_column("World", overflow="fold")
    names = world_names(audit, orders)
    digits = payoff_digits(book.profit * scale)
    longest = max(len(name) for name in names.values())
    room = 14 + (6 + digits) * len(orders) + min(longest, 26)
    per_bet = len(orders) <= 6 and (width is None or room <= width)
    if per_bet:
        for k in range(len(orders)):
            table.add_column(f"#{k + 1}", justify="right", no_wrap=True, style="dim")
    table.add_column("Net payoff", justify="right", no_wrap=True)
    profit = book.profit * scale
    for w, name in names.items():
        cells = []
        if per_bet:
            for o in orders:
                sign = 1.0 if o.side == "BUY" else -1.0
                cells.append(signed(sign * o.stake * (space.W[w, o.index] - o.price), digits))
        total = book.payoffs[w] * scale
        style = "bold green" if total > 0 else "bold"
        table.add_row(name, *cells, Text(signed(total, digits), style=style))
    table.add_section()
    label = Text("Guaranteed in every world", style="bold")
    table.add_row(
        label, *([""] * len(orders) if per_bet else []), Text(signed(profit, digits), "bold green")
    )
    return table


def render_audit(
    console: Console,
    audit: Audit,
    stake_norm: str,
    scale: float = 1.0,
    max_worlds: int = 32,
    descriptions: dict[str, str] | None = None,
    group: str | None = None,
    conflict: Conflict | None = None,
) -> None:
    """Verdict, conflicting forecasts, bets at the stated prices, payoff in every world."""
    book, space = audit.book, audit.space
    console.print()
    if group:
        facts = [group, count(len(audit.labels), "forecast")]
        facts.append(count(len(space.atoms), "basic event"))
        console.print("  ·  ".join(facts), style="dim")
    if descriptions:
        atom_legend(console, descriptions, space.atoms)
    if group or descriptions:
        console.print()
    verdict = Text()
    if audit.coherent:
        if audit.quotes is None:
            verdict.append("COHERENT", style="bold green")
            verdict.append("  the forecasts can all hold together; no Dutch book exists")
        else:
            verdict.append("NO DUTCH BOOK", style="bold green")
            verdict.append("  some coherent forecast fits inside every quote")
        console.print(verdict)
        if space.W.shape[0] <= max_worlds:
            _witness(console, audit)
        return
    verdict.append("INCOHERENT", style="bold red")
    verdict.append(f"  a Dutch book guarantees {fixed(book.profit * scale)}", style="bold")
    unit = _UNIT[stake_norm] if scale == 1.0 else f"with {stake_bound(stake_norm, scale)}"
    verdict.append(f" {unit}", style="dim")
    console.print(verdict)
    console.print("  a Dutch book is a set of bets that wins in every possible world", style="dim")
    if note := rounding_note(audit):
        console.print(f"  {note}", style="yellow")
    if conflict:
        _conflict(console, audit, conflict)
    times = "" if scale == 1.0 else f"{scale:g} × "
    distance = _DISTANCE_NAME[_PRICED_BY[stake_norm]]
    console.print(
        f"  stakes: {stake_bound(stake_norm, scale)} (profit = {times}{distance} distance)",
        style="dim",
    )
    dists = "  ".join(f"{_DISTANCE_NAME[k]} {fixed(v)}" for k, v in audit.distances.items())
    console.print(f"  distance to coherence: {dists}", style="dim")
    console.print()
    orders = book.orders(audit.forecasts, audit.labels, scale)
    console.print(
        "Bets at the forecaster's own prices"
        if audit.quotes is None
        else "Bets: buy at the ask, sell at the bid",
        style="bold",
    )
    console.print(orders_table(orders))
    console.print("cash now: paid (-) or received (+) by the bettor at those prices", style="dim")
    console.print()
    if space.W.shape[0] > max_worlds:
        console.print(
            f"Net payoff: at least {fixed(book.profit * scale)} in every world (listing omitted "
            f"above {max_worlds} worlds)",
            style="dim",
        )
        return
    heading = (
        "Net payoff in every world" if audit.exhaustive else "Net payoff in the generated worlds"
    )
    console.print(heading, style="bold")
    console.print(payoff_table(audit, orders, scale, console.width))
    if not audit.exhaustive:
        console.print(
            "certified over all worlds by the integer program; only the worlds generated on\n"
            "the way are listed, with the events of the bets",
            style="dim",
        )


def rounding_note(audit: Audit) -> str:
    """Says so when a conflict is no larger than the rounding of the forecasts explains.

    The forecasts are taken as rounded to the largest number of decimals among them, two or more.
    """
    sides = [audit.forecasts] if audit.quotes is None else [audit.quotes.bid, audit.quotes.ask]
    given = np.concatenate(sides)
    decimals = max(2, *(len(price(p, 10).split(".")[1]) for p in given[~np.isnan(given)]))
    distance = audit.distances.get("linf", np.inf)
    if distance > 0.5 * 10.0**-decimals + 1e-12:
        return ""
    return f"within rounding of the inputs: changes of at most {fixed(distance)} remove it"


def conflict_text(audit: Audit, conflict: Conflict) -> str:
    """One sentence on the forecasts of an irreducible conflict."""
    n, total = len(conflict), len(audit.labels)
    known = " given what is known" if audit.space.given else ""
    if n == 1:
        return f"this forecast is impossible on its own{known}"
    if n == total == 2:
        return f"the 2 forecasts cannot both hold{known}"
    if n == total:
        return f"the {n} forecasts cannot all hold{known}; any {n - 1} can"
    return f"these {n} of {total} forecasts cannot {'both' if n == 2 else 'all'} hold{known}"


def _conflict(console: Console, audit: Audit, conflict: Conflict, max_listed: int = 12) -> None:
    """Name the forecasts of an irreducible conflict."""
    n = len(conflict)
    console.print()
    console.print(
        Text.assemble(("Conflict: ", "bold red"), (conflict_text(audit, conflict), "bold"))
    )
    grid = Table.grid(padding=(0, 2))
    grid.add_column(overflow="fold")
    grid.add_column(justify="right", no_wrap=True)
    for j in conflict.indices[:max_listed]:
        grid.add_row(audit.labels[j], stated(audit, j))
    console.print(Padding(grid, (0, 0, 0, 2), expand=False))
    if n > max_listed:
        console.print(f"  and {n - max_listed} more", style="dim")
    console.print()


def stated(audit: Audit, j: int) -> str:
    """The forecast or quote of one event as text."""
    if audit.quotes is None or audit.quotes.bid[j] == audit.quotes.ask[j]:
        return price(audit.forecasts[j])
    return f"bid {side_price(audit.quotes.bid[j])}  ask {side_price(audit.quotes.ask[j])}"


def render_knowledge(console: Console, given: Sequence[Formula]) -> None:
    """List the background knowledge that restricts the worlds."""
    if not given:
        return
    console.print()
    console.print("Known to hold in every world", style="bold")
    for f in given:
        console.print(f"  {f}", markup=False)


def _witness(console: Console, audit: Audit) -> None:
    """A probability measure over worlds that reproduces the forecasts."""
    book, space = audit.book, audit.space
    console.print()
    console.print(
        "A probability measure over the worlds that realises every forecast"
        if audit.quotes is None
        else "A probability measure over the worlds that fits inside every quote",
        style="bold",
    )
    table = simple_table()
    table.add_column("World")
    table.add_column("Probability", justify="right", no_wrap=True)
    for w in range(space.W.shape[0]):
        if book.weights[w] > 1e-9:
            table.add_row(space.describe_world(w), f"{book.weights[w]:.4f}")
    console.print(table)


def repair_table(repair: Repair, before: str = "Before", after: str = "After") -> Table:
    """Every forecast before and after the projection."""
    table = simple_table()
    table.add_column("Forecast of", overflow="fold")
    if repair.weights is not None:
        table.add_column("Weight", justify="right", no_wrap=True)
    table.add_column(before, justify="right", no_wrap=True)
    table.add_column(after, justify="right", no_wrap=True)
    table.add_column("Change", justify="right", no_wrap=True)
    for j, name in enumerate(repair.labels):
        old, new = repair.projection.q[j], repair.repaired[j]
        style = "dim" if abs(new - old) < 5e-7 else ""
        cells = [] if repair.weights is None else [f"{repair.weights[j]:g}"]
        change = Text(signed(new - old, 4), style=style)
        table.add_row(name, *cells, price(old), price(new), change)
    return table


def _score_name(repair: Repair) -> str:
    if repair.weights is not None:
        return "weighted Brier score"
    return "Brier score" if repair.certificate.scoring == "brier" else "log loss"


WEIGHT_NOTE = "guaranteed for the weighted score only, not for the unweighted Brier score"


def render_repaired(console: Console, repair: Repair) -> None:
    """Short form for ``check``: the closest coherent forecasts and what they guarantee."""
    sure = max(repair.guaranteed_improvement, 0.0)
    console.print()
    console.print("Closest coherent forecasts", style="bold")
    console.print(repair_table(repair, "Given", "Repaired"))
    worlds = "in every world" + (" that fits what is known" if repair.space.given else "")
    console.print(
        f"{_score_name(repair)}: better by at least {gain(sure)} {worlds}",
        style="dim",
    )
    if repair.weights is not None:
        console.print(WEIGHT_NOTE, style="dim")


def quotes_table(labels: Sequence[str], quoted: Quotes, tight: CoherentQuotes) -> Table:
    table = simple_table()
    table.add_column("Event", overflow="fold")
    table.add_column("Bid", justify="right", no_wrap=True)
    table.add_column("Ask", justify="right", no_wrap=True)
    table.add_column("Tightest bid", justify="right", no_wrap=True)
    table.add_column("Tightest ask", justify="right", no_wrap=True)
    for j, name in enumerate(labels):
        table.add_row(
            name,
            side_price(quoted.bid[j]),
            side_price(quoted.ask[j]),
            price(tight.bid[j]),
            price(tight.ask[j]),
        )
    return table


def render_quotes(console: Console, labels: Sequence[str], tight: CoherentQuotes) -> None:
    """Quoted prices next to the tightest ones that all quotes together imply."""
    console.print()
    console.print("Tightest quotes", style="bold")
    console.print(quotes_table(labels, tight.quoted, tight))
    if tight.widening > 0:
        note = (
            f"after widening every quote by {fixed(tight.widening, 4)} on both sides,\n"
            "the smallest uniform change that removes the Dutch book"
        )
    else:
        note = (
            "the range each event can have given all quotes together; outside it the other\n"
            "contracts offer at least the same payoff at a better price"
        )
    console.print(note, style="dim")


def render_repair(
    console: Console,
    repair: Repair,
    max_worlds: int = 32,
    descriptions: dict[str, str] | None = None,
    group: str | None = None,
) -> None:
    """Forecasts before and after the projection, and the dominance certificate."""
    cert, space = repair.certificate, repair.space
    console.print()
    kind = "Euclidean (Brier)" if repair.divergence == "brier" else "KL (log score)"
    if repair.weights is not None:
        kind = "weighted Euclidean (Brier)"
    if group:
        console.print(
            f"{group}  ·  {kind} projection  ·  {count(len(repair.labels), 'forecast')}",
            style="dim",
        )
    if descriptions:
        atom_legend(console, descriptions, space.atoms)
    if group or descriptions:
        console.print()
    console.print(repair_table(repair))
    console.print()
    score, sure = _score_name(repair), max(repair.guaranteed_improvement, 0.0)
    if np.abs(repair.repaired - repair.projection.q).max() <= DEFAULT_TOL:
        console.print(Text("COHERENT  nothing to repair", style="bold green"))
        return
    worlds = "in every world" + (" that fits what is known" if space.given else "")
    if cert.holds:
        verdict = Text.assemble(("IMPROVED  ", "bold green"), f"the {score} is at least ")
        verdict.append(f"{gain(sure)} better {worlds}")
    else:
        verdict = Text.assemble(("NOT CERTIFIED  ", "bold red"), "the improvement stays below ")
        verdict.append("the guarantee in some world")
    console.print(verdict)
    moved = (
        "squared distance moved" if repair.weights is None else "weighted squared distance moved"
    )
    if repair.divergence == "kl":
        moved = "KL divergence of the repaired from the given forecasts"
    console.print(
        f"  the guarantee is D(p, q) = {gain(cert.divergence)}, the {moved} (gap {cert.gap:.0e})",
        style="dim",
    )
    if (repair.projection.q != repair.forecasts).any():
        console.print(
            f"  compared with the given forecasts limited to {repair.projection.q.min():g}.."
            f"{repair.projection.q.max():g}, since the log loss of 0 and 1 can be infinite",
            style="dim",
        )
    if repair.weights is not None:
        console.print(f"  {WEIGHT_NOTE}", style="dim")
    if space.W.shape[0] > max_worlds:
        console.print(
            f"  smallest improvement {gain(sure)}, largest {gain(cert.improvement.max())}",
            style="dim",
        )
        return
    console.print()
    wt = simple_table()
    listed = "every world" if repair.exhaustive else "the generated worlds"
    console.print(f"{score[0].upper()}{score[1:]} in {listed}", style="bold")
    wt.add_column("World", overflow="fold")
    wt.add_column("Before", justify="right", no_wrap=True)
    wt.add_column("After", justify="right", no_wrap=True)
    wt.add_column("Improvement", justify="right", no_wrap=True)
    wt.add_column("Guaranteed", justify="right", no_wrap=True)
    for w in range(space.W.shape[0]):
        wt.add_row(
            space.describe_world(w),
            f"{cert.score_before[w]:.4f}",
            f"{cert.score_after[w]:.4f}",
            Text(gain(cert.improvement[w]), style="green"),
            f"≥ {gain(cert.divergence)}",
        )
    console.print(wt)


def render_bounds(
    console: Console, target: str, bounds: ExtensionBounds, forecasts: Sequence[str]
) -> None:
    console.print()
    known = count(len(forecasts), "forecast")
    console.print(f"Coherent extension of {known} to  {target}", style="bold")
    line = Text()
    line.append("  P = ")
    line.append(f"[{bounds.lower:.4f}, {bounds.upper:.4f}]", style="bold")
    line.append(f"   width {bounds.width:.4f}", style="dim")
    console.print(line)
    console.print(
        "  any value outside this interval makes the enlarged system incoherent", style="dim"
    )


def render_bounds_table(
    console: Console,
    target: str,
    rows: Sequence[tuple[str, ExtensionBounds | IncoherentForecastsError]],
) -> None:
    """Coherent interval of one formula for every forecast set."""
    console.print()
    console.print(f"Coherent range of  {target}", style="bold", markup=False)
    table = group_table()
    table.add_column("Lower", justify="right", no_wrap=True)
    table.add_column("Upper", justify="right", no_wrap=True)
    table.add_column("Width", justify="right", no_wrap=True)
    broken = 0
    for name, b in rows:
        if isinstance(b, IncoherentForecastsError):
            broken += 1
            table.add_row(name, Text("incoherent", "red"), "", "")
        else:
            table.add_row(name, f"{b.lower:.4f}", f"{b.upper:.4f}", f"{b.width:.4f}")
    console.print(table)
    if broken:
        console.print(
            f"{broken} of {len(rows)} forecast sets are incoherent and imply no range; "
            "repair them first",
            style="dim",
        )
