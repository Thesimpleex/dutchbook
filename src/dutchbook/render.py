"""Terminal rendering of audits, repairs and extension bounds with ``rich``."""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from typing import Any

import numpy as np
from rich import box
from rich.console import Console
from rich.padding import Padding
from rich.table import Table
from rich.text import Text

from dutchbook.audit import Audit, Repair
from dutchbook.coherence import Order
from dutchbook.conflict import Conflict
from dutchbook.extension import ExtensionBounds
from dutchbook.logic import Formula
from dutchbook.quotes import CoherentQuotes, IncoherentForecastsError, Quotes

_NORM_TEXT = {
    "l1": "total stake ≤ 1 (profit = sup-norm distance to coherence)",
    "linf": "each stake ≤ 1 (profit = ℓ1 distance to coherence)",
    "l2": "Euclidean stake norm ≤ 1 (profit = ℓ2 distance to coherence)",
}
_UNIT = {
    "l1": "per unit of total stake",
    "linf": "with every stake at most 1",
    "l2": "per unit of Euclidean stake norm",
}
_DISTANCE_NAME = {"linf": "sup-norm", "l1": "ℓ1", "l2": "Euclidean"}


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
    return _Console(highlight=False, width=width, quiet=quiet)


def simple_table() -> Table:
    return Table(box=box.SIMPLE_HEAD, pad_edge=False, show_edge=False, header_style="bold")


def group_table() -> Table:
    """Table with one row per forecast set."""
    table = simple_table()
    table.add_column("Forecast set", overflow="fold")
    return table


def price(p: float) -> str:
    """Probability with at most four decimals, trailing zeros trimmed (keeps two)."""
    s = f"{p:.4f}".rstrip("0")
    return s + "0" * max(0, 2 - (len(s) - s.index(".") - 1))


def fixed(x: float, digits: int = 3) -> str:
    """Fixed-point text that does not depend on solver noise."""
    return f"{round(float(x), 10):.{digits}f}"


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


def payoff_table(
    audit: Audit, orders: Sequence[Order], scale: float, width: int | None = None
) -> Table:
    """Net payoff in every distinct world, per bet as well when that fits into ``width``."""
    book, space = audit.book, audit.space
    table = simple_table()
    table.add_column("World", overflow="fold")
    longest = max(len(space.describe_world(w)) for w in range(space.W.shape[0]))
    room = 14 + 9 * len(orders) + min(longest, 26)
    per_bet = len(orders) <= 6 and (width is None or room <= width)
    if per_bet:
        for k in range(len(orders)):
            table.add_column(f"#{k + 1}", justify="right", no_wrap=True, style="dim")
    table.add_column("Net payoff", justify="right", no_wrap=True)
    profit = book.profit * scale
    for w in range(space.W.shape[0]):
        cells = []
        if per_bet:
            for o in orders:
                sign = 1.0 if o.side == "BUY" else -1.0
                cells.append(signed(sign * o.stake * (space.W[w, o.index] - o.price)))
        total = book.payoffs[w] * scale
        style = "bold green" if total > 0 else "bold"
        table.add_row(space.describe_world(w), *cells, Text(signed(total), style=style))
    table.add_section()
    label = Text("Guaranteed in every world", style="bold")
    table.add_row(
        label, *([""] * len(orders) if per_bet else []), Text(signed(profit), "bold green")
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
        label = f"{group}  ·  {len(audit.labels)} forecasts  ·  {len(space.atoms)} atoms"
        console.print(label, style="dim")
    if descriptions:
        atom_legend(console, descriptions, space.atoms)
    if group or descriptions:
        console.print()
    verdict = Text()
    if audit.coherent:
        verdict.append("COHERENT", style="bold green")
        verdict.append(
            "  the forecasts can all hold together; no Dutch book exists"
            if audit.quotes is None
            else "  some coherent forecast fits inside every quote; no Dutch book exists"
        )
        console.print(verdict)
        if space.W.shape[0] <= max_worlds:
            _witness(console, audit)
        return
    verdict.append("INCOHERENT", style="bold red")
    verdict.append(f"  a Dutch book guarantees {fixed(book.profit * scale)}", style="bold")
    verdict.append(
        f" {_UNIT[stake_norm] if scale == 1.0 else f'for stake norm {scale:g}'}", style="dim"
    )
    console.print(verdict)
    console.print("  a Dutch book is a set of bets that wins in every possible world", style="dim")
    if conflict:
        _conflict(console, audit, conflict)
    console.print(f"  stake norm: {_NORM_TEXT[stake_norm]}", style="dim")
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
            f"Net payoff: at least {book.profit * scale:+.3f} in each of {space.W.shape[0]} worlds "
            f"(listing omitted above {max_worlds} worlds)",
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
            "the guarantee is certified over all worlds by the pricing MILP; "
            "only the worlds generated on the way are listed",
            style="dim",
        )


def _conflict(console: Console, audit: Audit, conflict: Conflict, max_listed: int = 12) -> None:
    """Name the forecasts of an irreducible conflict."""
    n, total = len(conflict), len(audit.labels)
    known = " given what is known" if audit.space.given else ""
    if n == 1:
        what = f"this forecast is impossible on its own{known}"
    elif n == total == 2:
        what = f"the 2 forecasts cannot both hold{known}"
    elif n == total:
        what = f"the {n} forecasts cannot all hold{known}; any {n - 1} can"
    else:
        what = f"these {n} of {total} forecasts cannot all hold{known}"
    console.print()
    console.print(Text.assemble(("Conflict: ", "bold red"), (what, "bold")))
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
    cert = repair.certificate
    console.print()
    console.print("Closest coherent forecasts", style="bold")
    console.print(repair_table(repair, "Given", "Repaired"))
    worlds = "in every world" + (" that fits what is known" if repair.space.given else "")
    console.print(
        f"{_score_name(repair)}: better by at least {cert.min_improvement:.4f} {worlds}",
        style="dim",
    )
    if repair.weights is not None:
        console.print(WEIGHT_NOTE, style="dim")


def quotes_table(labels: Sequence[str], quoted: Quotes, tight: CoherentQuotes) -> Table:
    table = simple_table()
    table.add_column("Event", overflow="fold")
    table.add_column("Bid", justify="right", no_wrap=True)
    table.add_column("Ask", justify="right", no_wrap=True)
    table.add_column("Coherent bid", justify="right", no_wrap=True)
    table.add_column("Coherent ask", justify="right", no_wrap=True)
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
    """Quoted prices next to the tightest coherent ones."""
    console.print()
    console.print("Tightest coherent quotes", style="bold")
    console.print(quotes_table(labels, tight.quoted, tight))
    if tight.widening > 0:
        note = (
            f"after widening every quote by {tight.widening:.4f} on both sides, the smallest "
            "uniform change\nthat removes the Dutch book"
        )
    else:
        note = (
            "the range each event can have given all quotes together; outside it the other\n"
            "contracts offer the same payoff at a better price"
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
            f"{group}  ·  {kind} projection  ·  {len(repair.labels)} forecasts", style="dim"
        )
    if descriptions:
        atom_legend(console, descriptions, space.atoms)
    console.print()
    console.print(repair_table(repair))
    console.print()
    score = _score_name(repair)
    if cert.divergence <= 1e-12:
        console.print(Text("COHERENT  nothing to repair", style="bold green"))
        return
    console.print(
        Text.assemble(
            ("DOMINATED  ", "bold green" if cert.holds else "bold red"),
            f"the repaired vector scores better in every {'admissible ' if space.given else ''}"
            f"world by at least {cert.min_improvement:.4f}",
        )
    )
    console.print(
        f"  guarantee: {score} improves by at least D(p, q) = {cert.divergence:.4f} "
        f"in every world (gap {cert.gap:.0e})",
        style="dim",
    )
    if repair.weights is not None:
        console.print(f"  {WEIGHT_NOTE}", style="dim")
    if space.W.shape[0] > max_worlds:
        console.print(
            f"  worst world improves by {cert.min_improvement:.4f}; "
            f"best by {cert.improvement.max():.4f}",
            style="dim",
        )
        return
    console.print()
    wt = simple_table()
    if repair.weights is not None:
        console.print("Weighted Brier score in every world", style="bold")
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
            Text(f"{cert.improvement[w]:.4f}", style="green"),
            f"≥ {cert.divergence:.4f}",
        )
    console.print(wt)


def render_bounds(
    console: Console, target: str, bounds: ExtensionBounds, forecasts: Sequence[str]
) -> None:
    console.print()
    console.print(f"Coherent extension of {len(forecasts)} forecasts to  {target}", style="bold")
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
