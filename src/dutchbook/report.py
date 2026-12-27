"""Self-contained HTML reports (inline CSS and SVG, no scripts, no external assets).

White page, black and grey type, hairlines instead of boxes and one red accent, as in the figures.
"""

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from html import escape
from pathlib import Path
from typing import Any

from dutchbook import __version__
from dutchbook.audit import Audit
from dutchbook.conflict import Conflict
from dutchbook.render import (
    conflict_text,
    count,
    fixed,
    payoff_digits,
    price,
    rounding_note,
    signed,
    stated,
    world_names,
)

_CSS = """
:root { --ink:#111111; --ink2:#3d3d3d; --muted:#6b6b6b; --grid:#e8e8e8; --rule:#d9d9d9;
  --accent:#c8102e; }
* { box-sizing: border-box; }
html { -webkit-text-size-adjust: 100%; }
body { margin:0; background:#fff; color:var(--ink); -webkit-font-smoothing:antialiased;
  font:15px/1.55 "Helvetica Neue", Helvetica, Arial, sans-serif; }
main { max-width:980px; margin:0 auto; padding:72px 56px 88px; }
b { font-weight:500; }
.mark { width:32px; height:3px; background:var(--accent); }
.kicker, h3 { font-size:12px; font-weight:500; letter-spacing:.09em; text-transform:uppercase;
  color:var(--muted); }
.kicker { margin-top:18px; }
h1 { font-size:40px; line-height:1.1; font-weight:300; letter-spacing:-.03em; margin:16px 0 18px;
  max-width:840px; text-wrap:balance; }
h2 { font-size:26px; line-height:1.2; font-weight:400; letter-spacing:-.018em; margin:64px 0 10px;
  max-width:820px; text-wrap:balance; }
h3 { margin:34px 0 10px; }
p { margin:0 0 14px; max-width:760px; }
.lede { font-size:18px; line-height:1.45; color:var(--ink2); }
.meta { font-size:13px; color:var(--muted); }
.keyfigs { display:grid; margin:44px 0 0; border-top:1px solid var(--ink); }
.kf { padding:22px 24px 6px 0; }
.kf .v { font-size:34px; font-weight:300; letter-spacing:-.03em; line-height:1.05;
  font-variant-numeric:tabular-nums; white-space:nowrap; }
.kf.hot .v { color:var(--accent); }
.kf .l { font-size:13.5px; line-height:1.45; color:var(--ink2); margin-top:12px; max-width:230px; }
.kf .s { font-size:12.5px; color:var(--muted); margin-top:4px; max-width:230px; }
.callout { border-top:1px solid var(--ink); border-bottom:1px solid var(--rule); padding:18px 0 6px;
  margin:44px 0 0; }
.callout h3 { color:var(--accent); margin:0 0 8px; }
.callout b { display:block; font-size:18px; margin-bottom:6px; }
table { width:100%; border-collapse:collapse; font-size:14px; font-variant-numeric:tabular-nums; }
th { text-align:left; font-size:11.5px; font-weight:500; letter-spacing:.06em;
  text-transform:uppercase; color:var(--muted); padding:0 0 10px 18px; vertical-align:bottom;
  border-bottom:1px solid var(--ink); }
td { padding:8px 0 8px 18px; border-bottom:1px solid var(--grid); vertical-align:top; }
th:first-child, td:first-child { padding-left:0; }
th.n, td.n { text-align:right; white-space:nowrap; }
td.dim, .dim { color:var(--muted); }
tr.total td { font-weight:500; border-top:1px solid var(--ink); border-bottom:0; }
.red { color:var(--accent); }
.scroll { overflow-x:auto; }
.chart { display:block; margin:20px 0 0; } .chart text { font-family:inherit; }
figure { margin:44px 0 0; } figure img { width:100%; display:block; }
.events { margin:0 0 18px; padding:0; list-style:none; color:var(--ink2); }
.events b { color:var(--ink); display:inline-block; min-width:28px; }
footer { margin-top:72px; padding-top:16px; border-top:1px solid var(--rule); font-size:12.5px;
  color:var(--muted); }
code { font:12.5px ui-monospace, "SF Mono", Menlo, monospace; }
@media print { main { padding:24px 0; } tr, figure { break-inside:avoid; }
  h2, h3 { break-after:avoid; } }
@media (max-width: 760px) { main { padding:40px 22px 56px; } h1 { font-size:31px; }
  h2 { font-size:22px; } .keyfigs { grid-template-columns:1fr 1fr !important; }
  .kf .v { font-size:27px; } .scroll .wide, .scroll .chart { min-width:620px; } }
"""


def e(value: object) -> str:
    return escape(str(value))


def page(title: str, kicker: str, lede: str, body: str, footer: str = "") -> str:
    """Wrap a body in the report shell."""
    stamp = datetime.now(UTC).strftime("%Y-%m-%d")
    return (
        '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{e(title)}</title><style>{_CSS}</style></head><body><main>"
        f'<header><div class="mark"></div><div class="kicker">{e(kicker)}</div><h1>{e(title)}</h1>'
        f'<p class="lede">{lede}</p><div class="meta">Generated {stamp} by dutchbook '
        f"{__version__}</div></header>"
        f"{body}<footer>{footer}</footer></main></body></html>\n"
    )


def cards(items: Sequence[tuple[str, str, str]], hot: int = 0) -> str:
    """``(value, label, note)`` triples as a row of key figures; entry ``hot`` is red."""
    inner = "".join(
        f'<div class="kf{" hot" if k == hot else ""}"><div class="v">{e(v)}</div>'
        f'<div class="l">{e(label)}</div>'
        + (f'<div class="s">{e(note)}</div>' if note else "")
        + "</div>"
        for k, (v, label, note) in enumerate(items)
    )
    return (
        f'<div class="keyfigs" style="grid-template-columns:repeat({len(items)},1fr)">{inner}</div>'
    )


def callout(title: str, text: str, label: str = "Read this first") -> str:
    """A caveat between two rules, with a small red label above it."""
    return f'<div class="callout"><h3>{e(label)}</h3><b>{e(title)}</b><p>{text}</p></div>'


def _step(top: float, most: int = 6) -> float:
    """Round distance between axis ticks so that ``top`` needs at most ``most`` of them."""
    sizes = (m * 10.0**k for k in range(-9, 12) for m in (1, 2, 5))
    return next(s for s in sizes if top / s <= most)


def bar_chart(
    labels: Sequence[str],
    values: Sequence[float],
    axis: str,
    second: Sequence[float] | None = None,
    heads: tuple[str, str] = ("", ""),
) -> str:
    """Horizontal bars from zero with a scale, grid lines and printed values, as inline SVG.

    With ``second`` the first series is the wide grey bar and the second the narrow red one.
    """
    longest = max((min(len(name), 40) for name in labels), default=0)
    width, left, row = 868.0, 24.0 + max(36.0, 6.6 * longest), 21.0
    right = 150.0 if second is not None else 70.0
    head = 26.0 if second is not None else 6.0
    top = max([*values, *(second or []), 1e-9])
    step = _step(top)
    end = step * -(-top // step)
    bottom = head + row * len(labels) + 4
    out = [
        f'<div class="scroll"><svg class="chart" viewBox="0 0 {width:.0f} {bottom + 46:.0f}" '
        f'width="100%" role="img" aria-label="{e(axis)}">'
    ]

    def x(v: float) -> float:
        return left + (width - left - right) * v / end

    def text(px: float, py: float, s: str, colour: str, anchor: str, size: float = 12) -> None:
        out.append(
            f'<text x="{px:.1f}" y="{py:.1f}" font-size="{size:g}" fill="{colour}" '
            f'text-anchor="{anchor}">{e(s)}</text>'
        )

    for k in range(round(end / step) + 1):
        px = x(k * step)
        out.append(
            f'<line x1="{px:.1f}" y1="{head:.1f}" x2="{px:.1f}" y2="{bottom:.1f}" stroke="#e8e8e8"/>'
        )
        text(px, bottom + 18, f"{k * step:.10g}", "#6b6b6b", "middle")
    for k, (label, v) in enumerate(zip(labels, values, strict=True)):
        y = head + row * (k + 0.5) + 2
        text(left - 12, y + 4, label if len(label) <= 40 else label[:39] + "…", "#3d3d3d", "end")
        main = "#bdbdbd" if second is not None else "#c8102e"
        out.append(
            f'<rect x="{left}" y="{y - 7:.1f}" width="{x(v) - left:.1f}" height="14" fill="{main}"/>'
        )
        if second is None:
            text(width, y + 4, f"{v:.3f}", "#111111", "end")
        else:
            out.append(
                f'<rect x="{left}" y="{y - 3:.1f}" width="{x(second[k]) - left:.1f}" height="6" '
                'fill="#c8102e"/>'
            )
            text(width - 80, y + 4, f"{v:.3f}", "#3d3d3d", "end")
            text(width, y + 4, f"{second[k]:.3f}", "#c8102e", "end")
    if second is not None:
        text(width - 80, 14, heads[0], "#3d3d3d", "end", 11.5)
        text(width, 14, heads[1], "#c8102e", "end", 11.5)
    out.append(
        f'<line x1="{left}" y1="{bottom:.1f}" x2="{width - right:.1f}" y2="{bottom:.1f}" '
        'stroke="#111111"/>'
    )
    text((left + width - right) / 2, bottom + 40, axis, "#3d3d3d", "middle")
    return "".join([*out, "</svg></div>"])


def money(x: float, digits: int = 3) -> str:
    return f'<span class="red">{signed(x, digits)}</span>' if x < 0 else signed(x, digits)


def events_list(descriptions: Mapping[str, str], atoms: Sequence[str]) -> str:
    items = "".join(
        f"<li><b>{e(a)}</b> {e(descriptions[a])}</li>" for a in atoms if a in descriptions
    )
    return f'<ul class="events">{items}</ul>' if items else ""


def _table(head: str, rows: str) -> str:
    """A table; with more than three columns it scrolls sideways on a small screen."""
    wide = ' class="wide"' if head.count("<th") > 3 else ""
    return (
        f'<div class="scroll"><table{wide}><thead><tr>{head}</tr></thead><tbody>{rows}</tbody>'
        "</table></div>"
    )


def book_table(audit: Audit, scale: float = 1.0) -> str:
    """Bets and the payoff in every world, as HTML tables."""
    book, space = audit.book, audit.space
    orders = book.orders(audit.forecasts, audit.labels, scale)
    bets = "".join(
        f'<tr><td class="dim n">{k}</td><td>{o.side}</td><td>{e(o.label)}</td>'
        f'<td class="n">{price(o.price)}</td><td class="n">{fixed(o.stake)}</td>'
        f'<td class="n">{signed(-o.cost)}</td></tr>'
        for k, o in enumerate(orders, start=1)
    )
    bet_html = _table(
        '<th class="n">#</th><th>Side</th><th>Contract on</th>'
        '<th class="n">Price</th><th class="n">Stake</th><th class="n">Cash now</th>',
        bets,
    )
    show_bets = len(orders) <= 6
    head = "".join(f'<th class="n">#{k + 1}</th>' for k in range(len(orders))) if show_bets else ""
    digits = payoff_digits(book.profit * scale)
    rows = []
    for w, name in world_names(audit, orders).items():
        per = ""
        if show_bets:
            for o in orders:
                sign = 1.0 if o.side == "BUY" else -1.0
                v = sign * o.stake * (space.W[w, o.index] - o.price)
                per += f'<td class="n dim">{signed(v, digits)}</td>'
        rows.append(
            f"<tr><td>{e(name)}</td>{per}"
            f'<td class="n">{money(book.payoffs[w] * scale, digits)}</td></tr>'
        )
    cols = len(orders) if show_bets else 0
    fits = " that fits what is known" if space.given else ""
    heading = "Net payoff in every world"
    if not audit.exhaustive:
        fits += " (certified by the bound of the integer program)"
        heading = "Net payoff in the generated worlds"
    total = (
        f'<tr class="total"><td>Guaranteed in every world{fits}</td>{"<td></td>" * cols}'
        f'<td class="n">{money(book.profit * scale, digits)}</td></tr>'
    )
    world_html = _table(
        f'<th>World</th>{head}<th class="n">Net payoff</th>', f"{''.join(rows)}{total}"
    )
    how = (
        "Bets placed at the forecaster's own prices."
        if audit.quotes is None
        else "Bets buy at the ask and sell at the bid."
    )
    return (
        f"<h3>The bets</h3><p>{how} A contract pays 1 if its event happens; cash now is what the "
        f"bettor pays (-) or receives (+).</p>{bet_html}"
        f"<h3>{heading}</h3>{world_html}"
    )


def _status(a: Audit) -> str:
    if not a.coherent:
        return "<span class=red>incoherent</span>"
    return "coherent" if a.quotes is None else "no Dutch book"


def _conflict_html(audit: Audit, conflict: Conflict) -> str:
    rows = "".join(
        f'<tr><td>{e(audit.labels[j])}</td><td class="n">{e(stated(audit, j))}</td></tr>'
        for j in conflict.indices
    )
    text = conflict_text(audit, conflict)
    text = f"{text[0].upper()}{text[1:]}."
    if 1 < len(conflict) < len(audit.labels):
        text += " Dropping any one of them removes this conflict."
    if note := rounding_note(audit):
        text += f" The conflict is {note}."
    return f"<h3>The conflict</h3><p>{e(text)}</p>" + _table(
        '<th>Event</th><th class="n">Stated</th>', rows
    )


def audit_report_html(
    groups: Sequence[tuple[str, Audit]],
    title: str = "Coherence audit",
    source: str = "",
    descriptions: Mapping[str, str] | None = None,
    stake_norm_text: str = "total stake at most 1",
    scale: float = 1.0,
    conflict: Conflict | None = None,
    max_bars: int = 25,
) -> str:
    """Report for one or more forecast sets: overview plus the worst Dutch book.

    ``conflict`` is the minimal conflict of the set with the largest guaranteed profit.
    """
    ranked = sorted(groups, key=lambda g: -round(g[1].book.profit, 10))
    n_bad = sum(not a.coherent for _, a in groups)
    worst_name, worst = max(groups, key=lambda g: round(g[1].book.profit, 10))
    several = len(groups) > 1
    body = ""
    if several:
        body += cards(
            [
                (f"{n_bad} of {len(groups)}", "forecast sets are incoherent", ""),
                (fixed(worst.book.profit * scale), "largest guaranteed profit", worst_name),
                (
                    fixed(sum(a.book.profit for _, a in groups) / len(groups) * scale),
                    "mean guaranteed profit",
                    stake_norm_text,
                ),
            ]
        )
        rows = "".join(
            f'<tr><td class="dim n">{k}</td><td>{e(name)}</td><td class="n">{len(a.labels)}</td>'
            f"<td>{_status(a)}</td>"
            f'<td class="n">{fixed(a.book.profit * scale)}</td>'
            f'<td class="n">{fixed(0.0 if a.coherent else a.distances["l2"])}</td></tr>'
            for k, (name, a) in enumerate(ranked, start=1)
        )
        body += (
            "<h2>Guaranteed profit by forecast set</h2><p>Largest first. The guaranteed profit is "
            f"what a bettor can lock in against the forecasts ({e(stake_norm_text)}); zero means "
            "that no Dutch book exists.</p>"
        )
        if n_bad:
            top = [(n, a.book.profit * scale) for n, a in ranked if not a.coherent]
            shown = top[:max_bars]
            if len(top) > max_bars:
                body += f'<p class="meta">The chart shows the {max_bars} largest profits.</p>'
            body += bar_chart(
                [n for n, _ in shown], [v for _, v in shown], "Guaranteed profit of the bettor"
            )
        body += "<h3>All forecast sets</h3>" + _table(
            '<th class="n">#</th><th>Forecast set</th><th class="n">Forecasts</th>'
            '<th>Status</th><th class="n">Guaranteed profit</th>'
            '<th class="n">Euclidean distance</th>',
            rows,
        )
    else:
        n, events = len(worst.labels), count(len(worst.space.atoms), "basic event")
        near = worst.distances  # the sup-norm is not computed for every bound on the stakes
        change = (
            (fixed(near["linf"]), "largest change needed in any forecast", "")
            if "linf" in near
            else (fixed(near["l2"]), "Euclidean distance to coherent forecasts", "")
        )
        body += cards(
            [
                (fixed(worst.book.profit * scale), "guaranteed profit", stake_norm_text),
                change,
                (str(n), "forecast" if n == 1 else "forecasts", events),
            ],
            hot=-1 if worst.coherent else 0,
        )
    name = f"{worst_name}:" if several else ""
    if worst.coherent:
        what = (
            "The forecasts can all hold together"
            if worst.quotes is None
            else "Some coherent forecast fits inside every quote"
        )
        body += f"<h2>{what}; no Dutch book exists</h2>"
    else:
        body += (
            f"<h2>{e(name) or 'A'}{' a' if name else ''} bettor gains "
            f"{fixed(worst.book.profit * scale)} whatever happens</h2>"
        )
    if descriptions:
        body += events_list(descriptions, worst.space.atoms)
    if worst.space.given:
        known = "; ".join(str(f) for f in worst.space.given)
        body += f"<p>Known in advance: {e(known)}.</p>"
    if not worst.coherent:
        if conflict is not None and len(conflict):
            body += _conflict_html(worst, conflict)
        body += book_table(worst, scale)
    lede = (
        "A Dutch book is a set of bets at the stated prices that wins in every possible outcome. "
        "By de Finetti's theorem a set of probabilities over logically related events admits none "
        "exactly when it is coherent, that is, when it is a mixture of possible worlds."
    )
    footer = f"Source: <code>{e(source)}</code>. " if source else ""
    footer += "Computed by linear programming (HiGHS); no outcome data is used."
    return page(title, "dutchbook · audit", lede, body, footer)


def embed_png(path: str | Path, caption: str, alt: str) -> str:
    """A figure with its title and source in the image itself."""
    data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    note = f'<figcaption class="meta">{e(caption)}</figcaption>' if caption else ""
    return f'<figure><img alt="{e(alt)}" src="data:image/png;base64,{data}">{note}</figure>'


def forecastbench_report_html(
    overall: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    snapshot: Mapping[str, Any],
    example: Audit | None = None,
    example_text: Mapping[str, str] | None = None,
    example_caption: str = "",
    figures: Sequence[tuple[str, str | Path]] = (),
    title: str = "ForecastBench combination questions: coherence audit",
) -> str:
    """Coherence leaderboard of language-model forecasters on ForecastBench combinations."""
    n = int(overall["n_tuples"])
    cards_html = cards(
        [
            (f"{n:,}", "tuples audited", f"{overall['n_models']} model configurations"),
            (
                f"{100 * overall['share_arbitrage_ge_5pct']:.0f}%",
                "of tuples admit at least 5% profit per unit stake",
                f"{100 * overall['share_dutch_bookable']:.1f}% admit any Dutch book",
            ),
            (
                f"{overall['mean_arbitrage']:.3f}",
                "mean guaranteed profit per unit of total stake",
                f"{overall['mean_arbitrage_after_renorm']:.3f} after renormalising the four cells",
            ),
            (
                f"{overall['brier_raw']:.3f} → {overall['brier_projected']:.3f}",
                "Brier score before and after repair",
                f"{int(overall['dominance_violations'])} violations of the guarantee",
            ),
        ],
        hot=2,
    )
    caveat = callout(
        "Part of the incoherence is an elicitation artefact",
        "ForecastBench asked for each of the four joint outcomes in a separate prompt, so a model "
        "that forecasts every cell independently will not make them sum to one (the mean sum here "
        f"is {overall['mean_sum_joint_cells']:.2f}). The renormalised baseline rescales the four "
        "cells to sum to one; the marginal-versus-joint inconsistency that remains is the more "
        "robust finding, although the marginals were also elicited in their own prompts.",
    )
    variants = {str(r.get("variant", "")) for r in rows}
    common = variants.pop() if len(variants) == 1 else ""
    suffix = f" ({common})" if common else ""
    body_rows = []
    names = [str(r["model"]).removesuffix(suffix) for r in rows]
    for k, (name, r) in enumerate(zip(names, rows, strict=True), start=1):
        brier = f"{r['brier_raw']:.3f} → {r['brier_projected']:.3f}" if "brier_raw" in r else "n/a"
        body_rows.append(
            f'<tr><td class="dim n">{k}</td><td>{e(name)}</td>'
            f'<td class="n">{int(r["n_tuples"]):,}</td>'
            f'<td class="n">{100 * r["share_arbitrage_ge_5pct"]:.0f}%</td>'
            f'<td class="n">{r["mean_arbitrage"]:.3f}</td>'
            f'<td class="n">{r["mean_arbitrage_after_renorm"]:.3f}</td>'
            f'<td class="n">{brier}</td></tr>'
        )
    variant_note = f'<p class="meta">Prompt variant: {e(common)}.</p>' if common else ""
    chart = bar_chart(
        names,
        [float(r["mean_arbitrage"]) for r in rows],
        "Mean guaranteed profit per unit of total stake",
        [float(r["mean_arbitrage_after_renorm"]) for r in rows],
        ("as stated", "renormalised"),
    )
    board = (
        "<h2>Mean guaranteed profit per model configuration</h2>"
        f"{variant_note}"
        "<p>Grey: forecasts as stated. Red: after rescaling the four joint cells to sum to "
        "one.</p>"
        f"{chart}<h3>All values</h3>"
        + _table(
            '<th class="n">Rank</th><th>Model configuration</th><th class="n">Tuples</th>'
            '<th class="n">Profit &ge; 5%</th><th class="n">Mean profit</th>'
            '<th class="n">Renormalised</th><th class="n">Brier score</th>',
            "".join(body_rows),
        )
    )
    parts = [
        f'<section id="overview">{cards_html}{caveat}</section>',
        f'<section id="leaderboard">{board}</section>',
    ]
    if figures:
        shots = "".join(embed_png(path, "", alt) for alt, path in figures)
        parts.append(f'<section id="figures">{shots}</section>')
    if example is not None:
        text = events_list(example_text, example.space.atoms) if example_text else ""
        parts.append(
            f'<section id="example"><h2>A typical tuple</h2><p>{e(example_caption)}</p>'
            f"{text}{book_table(example)}</section>"
        )
    lede = (
        "Language-model forecasters were asked about related events in separate prompts and "
        "scored one question at a time. This report checks whether their answers fit together, "
        "prices the guaranteed profit against them, and measures how much a repair that uses no "
        "outcome data lowers their Brier score."
    )
    downloaded = f" downloaded {snapshot['downloaded']}" if snapshot.get("downloaded") else ""
    footer = (
        f"Data: ForecastBench processed forecast sets, snapshot{e(downloaded)} "
        f"(SHA-256 <code>{e(str(snapshot.get('sha256', ''))[:16])}</code>), licensed CC BY-SA 4.0; "
        "numbers derived here are shared under the same licence. Karger et al., ForecastBench, ICLR 2025."
    )
    return page(title, "dutchbook · forecastbench", lede, "".join(parts), footer)
