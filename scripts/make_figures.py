"""Render the figures (light and dark) from ``docs/results.json`` and from the package itself."""

from __future__ import annotations

import json
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from _common import FIGURES, RESULTS, log
from matplotlib.patches import Circle
from matplotlib.ticker import FuncFormatter, MultipleLocator

from dutchbook import audit
from dutchbook.forecastbench import snapshot_date
from dutchbook.viz import exhibit, save_figure

SOURCE = (
    "Source: ForecastBench combination questions (Karger et al. 2025), snapshot of {date}; "
    "dutchbook audit."
)
PERCENT = FuncFormatter(lambda v, _: f"{100 * v:.0f}%")


def source(res: dict[str, Any]) -> str:
    return SOURCE.format(date=snapshot_date(res["forecastbench"]["snapshot"]))


def adjust(fig: plt.Figure, *, left: float, bottom: float | None = None) -> None:
    """Margins in inches where the shared layout needs more room."""
    w, h = fig.get_size_inches()
    fig.subplots_adjust(left=left / w, **({} if bottom is None else {"bottom": bottom / h}))


# --- the everyday example ---------------------------------------------------------------------

RAIN, WIND, BOTH = 0.70, 0.40, 0.55


def fig_coherent_range():
    """Guaranteed profit as a function of the third forecast, computed with ``audit``."""
    grid = np.unique(np.concatenate([np.linspace(0, 1, 101), [BOTH]]))
    profit = np.array(
        [audit(["r", "w", "r & w"], [RAIN, WIND, z]).book.profit for z in grid]  # exact LPs
    )
    inside = grid[profit <= 1e-9]
    lo, hi = float(inside.min()), float(inside.max())
    now = float(profit[np.flatnonzero(grid == BOTH)[0]])

    def build(p: dict[str, str]):
        fig, ax = plt.subplots(figsize=(9.0, 5.6))
        ax.axvspan(lo, hi, color=p["band"], lw=0, zorder=0)
        ax.plot(grid, profit, color=p["accent"], lw=2.2, zorder=3)
        ax.plot([BOTH], [now], "o", ms=7, color=p["accent"], zorder=5)
        ax.text(
            (lo + hi) / 2,
            0.155,
            f"coherent\n{100 * lo:.0f}% to {100 * hi:.0f}%",
            ha="center",
            va="center",
            fontsize=10,
            color=p["ink_secondary"],
            linespacing=1.4,
        )
        ax.annotate(
            f"forecast {100 * BOTH:.0f}%: sure profit {now:.3f}",
            (BOTH, now),
            xytext=(10, -5),
            textcoords="offset points",
            va="center",
            fontsize=10,
            color=p["accent"],
        )
        ax.text(0.79, 0.212, "larger than wind alone", fontsize=9, color=p["muted"], ha="right")
        ax.text(
            0.012,
            0.044,
            "less than\nthe least\noverlap",
            fontsize=9,
            color=p["muted"],
            linespacing=1.4,
        )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 0.31)
        ax.xaxis.set_major_locator(MultipleLocator(0.1))
        ax.xaxis.set_major_formatter(PERCENT)
        ax.yaxis.set_major_locator(MultipleLocator(0.05))
        ax.grid(axis="x", visible=True)
        ax.set_xlabel("Forecast for “rain and wind”")
        ax.set_ylabel("Guaranteed profit per unit of total stake")
        exhibit(
            fig,
            p,
            f"With rain at {100 * RAIN:.0f}% and wind at {100 * WIND:.0f}%, every forecast for "
            f"both outside {100 * lo:.0f}% to {100 * hi:.0f}% loses money for sure",
            subtitle="Profit a bettor can lock in against the three forecasts, whatever happens",
            source="Source: dutchbook audit of three hypothetical forecasts (exact LPs).",
            kicker="Example · three forecasts",
            wrap=70,
            right_in=0.45,
        )
        adjust(fig, left=0.95)
        return fig

    return build


# --- ForecastBench ------------------------------------------------------------------------------


def zero_shot(res: dict[str, Any]) -> list[dict[str, Any]]:
    rows = [
        r
        for r in res["forecastbench"]["models"]
        if r["variant"] == "zero shot" and r["n_tuples"] >= 1000
    ]
    return sorted(rows, key=lambda r: r["mean_arbitrage"])


def fig_incoherence_by_model(res: dict[str, Any]):
    rows = zero_shot(res)
    raw = np.array([r["mean_arbitrage"] for r in rows])
    ren = np.array([r["mean_arbitrage_after_renorm"] for r in rows])
    labels = [r["model"].replace(" (zero shot)", "") for r in rows]

    def build(p: dict[str, str]):
        n = len(rows)
        fig, ax = plt.subplots(figsize=(9.0, 0.185 * n + 2.9))
        y = np.arange(n)
        ax.barh(y, raw, height=0.72, color=p["context"], zorder=2)
        ax.barh(y, ren, height=0.34, color=p["accent"], zorder=3)
        ax.set_yticks(y, labels, fontsize=8)
        ax.tick_params(axis="y", labelcolor=p["ink_secondary"])
        ax.set_ylim(n - 0.35, -1.75)
        right = 0.55
        ax.set_xlim(0, right)
        ax.xaxis.set_major_locator(MultipleLocator(0.1))
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
        ax.set_xlabel("Mean guaranteed profit per unit of total stake")
        columns = (
            (right + 0.045, "as stated", raw, p["ink_secondary"]),
            (right + 0.128, "renormalised", ren, p["accent"]),
        )
        for x, head, values, colour in columns:
            ax.text(x, -1.1, head, ha="right", va="center", fontsize=8, color=colour)
            for k, v in enumerate(values):
                ax.text(x, k, f"{v:.3f}", ha="right", va="center", fontsize=8, color=colour)
        exhibit(
            fig,
            p,
            f"None of the {n} models is coherent: the sure profit ranges from {raw.min():.2f} to "
            f"{raw.max():.2f} as stated and from {ren.min():.2f} to {ren.max():.2f} after "
            "renormalising",
            subtitle=(
                f"{n} zero-shot configurations. Grey: forecasts as stated. Red: four joint "
                "cells rescaled to sum to one"
            ),
            source=source(res),
            kicker="ForecastBench · incoherence by model",
            wrap=72,
            right_in=1.42,
        )
        adjust(fig, left=2.72)
        return fig

    return build


def fig_distribution(res: dict[str, Any]):
    fb = res["forecastbench"]
    e, o = fb["ecdf"], fb["overall"]
    grid = np.array(e["grid"])
    raw, ren = 1 - np.array(e["raw"]), 1 - np.array(e["renormalised"])
    at5 = int(np.flatnonzero(np.isclose(grid, 0.05))[0])
    xmax = 0.6
    a, b = o["share_arbitrage_ge_5pct"], o["share_arbitrage_ge_5pct_after_renorm"]
    assert round(100 * a) == round(100 * raw[at5])
    assert round(100 * b) == round(100 * ren[at5])

    def build(p: dict[str, str]):
        fig, ax = plt.subplots(figsize=(9.0, 5.6))
        sel = grid <= xmax
        ax.axvline(0.05, color=p["context_strong"], lw=0.9, zorder=1)
        ax.plot(grid[sel], raw[sel], color=p["ink_secondary"], lw=2.0, zorder=3)
        ax.plot(grid[sel], ren[sel], color=p["accent"], lw=2.2, zorder=3)
        for values, colour in ((raw, p["ink_secondary"]), (ren, p["accent"])):
            ax.plot([0.05], [values[at5]], "o", ms=6.5, color=colour, zorder=5)
            ax.annotate(
                f"{100 * values[at5]:.0f}%",
                (0.05, values[at5]),
                xytext=(9, 6),
                textcoords="offset points",
                fontsize=11,
                color=colour,
            )
        ax.text(0.235, 0.53, "as stated", fontsize=10, color=p["ink_secondary"])
        ax.text(
            0.122, 0.24, "four joint cells rescaled\nto sum to one", fontsize=10, color=p["accent"]
        )
        ax.text(0.054, 0.025, "5% profit", fontsize=9, color=p["muted"])
        ax.set_xlim(0, xmax)
        ax.set_ylim(0, 1.0)
        ax.xaxis.set_major_locator(MultipleLocator(0.1))
        ax.yaxis.set_major_locator(MultipleLocator(0.2))
        ax.yaxis.set_major_formatter(PERCENT)
        ax.grid(axis="x", visible=True)
        ax.set_xlabel("Guaranteed profit per unit of total stake")
        ax.set_ylabel("Share of tuples with at least this profit")
        exhibit(
            fig,
            p,
            f"{100 * a:.0f}% of the forecast tuples allow a sure profit of at least 5%; "
            f"{100 * b:.0f}% still do once the four joint cells sum to one",
            subtitle=(
                f"{o['n_tuples']:,} tuples of six related forecasts by {o['n_models']} "
                "language-model configurations"
            ),
            source=source(res),
            kicker="ForecastBench · distribution",
            wrap=70,
            right_in=0.45,
        )
        adjust(fig, left=0.95)
        return fig

    return build


def fig_brier(res: dict[str, Any]):
    o = res["forecastbench"]["overall"]
    ci = o["ci95"]
    names = ["As stated", "Renormalised", "Repaired"]
    whole = [o["brier_raw"], o["brier_renormalised"], o["brier_projected"]]
    cells = [o["brier_cells_raw"], o["brier_cells_renormalised"], o["brier_cells_projected"]]
    interval = [ci[k]["ci95"] for k in ("brier_raw", "brier_renormalised", "brier_projected")]

    def build(p: dict[str, str]):
        fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.5), sharex=True, sharey=True)
        colours = [p["context_strong"], p["context"], p["accent"]]
        for ax, values in zip(axes, (whole, cells), strict=True):
            ax.barh(range(3), values, height=0.64, color=colours, zorder=2)
            for k, v in enumerate(values):
                ax.text(
                    0.006,
                    k,
                    f"{v:.3f}",
                    va="center",
                    fontsize=11,
                    color=p["surface"] if k != 1 else p["ink"],
                )
            ax.set_xlim(0, 0.25)
            ax.set_ylim(2.55, -0.55)
            ax.xaxis.set_major_locator(MultipleLocator(0.05))
            ax.grid(axis="y", visible=False)
            ax.grid(axis="x", visible=True)
            ax.set_xlabel("Brier score (lower is better)")
        for k, (lo, hi) in enumerate(interval):
            axes[0].plot([lo, hi], [k, k], color=p["ink"], lw=1.4, zorder=4, solid_capstyle="butt")
            for x in (lo, hi):
                axes[0].plot([x, x], [k - 0.09, k + 0.09], color=p["ink"], lw=1.2, zorder=4)
        axes[0].set_yticks(range(3), names, fontsize=10)
        axes[0].tick_params(axis="y", labelcolor=p["ink"])
        axes[1].tick_params(axis="y", labelleft=False)
        axes[0].set_title(
            "All six forecasts (guaranteed not to rise)", fontsize=10, loc="left", pad=8
        )
        axes[1].set_title("Four joint cells only (no guarantee)", fontsize=10, loc="left", pad=8)
        exhibit(
            fig,
            p,
            f"Repairing the forecasts lowers the Brier score from {whole[0]:.3f} to "
            f"{whole[2]:.3f}, more than renormalising ({whole[1]:.3f})",
            subtitle=(
                f"Mean squared error on {o['n_resolved']:,} resolved tuples; whiskers: 95% "
                "bootstrap interval over question pairs"
            ),
            source=source(res),
            kicker="ForecastBench · accuracy",
            wrap=72,
            right_in=0.45,
        )
        h = fig.get_size_inches()[1]
        fig.subplots_adjust(left=1.35 / 9.0, wspace=0.14, top=fig.subplotpars.top - 0.22 / h)
        return fig

    return build


# --- geometry of the repair ----------------------------------------------------------------------


def fig_geometry():
    q, proj = np.array([0.9, 0.9]), np.array([0.5, 0.5])
    worlds = np.array([[1.0, 0.0], [0.0, 1.0]])  # A true, A false
    radii = np.linalg.norm(worlds - q, axis=1)
    axis = np.linspace(-0.2, 1.3, 900)
    gx, gy = np.meshgrid(axis, axis)
    lens = np.ones_like(gx, dtype=bool)
    for (x, y), r in zip(worlds, radii, strict=True):
        lens &= np.hypot(gx - x, gy - y) <= r

    def build(p: dict[str, str]):
        fig, ax = plt.subplots(figsize=(7.2, 7.4))
        ax.contourf(gx, gy, lens.astype(float), levels=[0.5, 1.5], colors=[p["accent_soft"]])
        for centre, r in zip(worlds, radii, strict=True):
            ax.add_patch(Circle(centre, r, fill=False, ec=p["context_strong"], lw=1.0, zorder=2))
        ax.plot(*worlds.T, color=p["ink"], lw=2.2, zorder=3)
        ax.plot([q[0], proj[0]], [q[1], proj[1]], color=p["accent"], lw=1.6, zorder=4)
        ax.plot(*worlds.T, "s", ms=8, color=p["ink"], zorder=5)
        ax.plot(*q, "o", ms=9, color=p["accent"], zorder=6)
        ax.plot(*proj, "o", ms=9, color=p["ink"], mec=p["surface"], mew=1.4, zorder=6)
        ax.text(0.94, 0.93, "forecast (0.9, 0.9)", fontsize=10.5, color=p["accent"], va="bottom")
        ax.text(
            0.47, 0.47, "repaired\n(0.5, 0.5)", fontsize=10.5, color=p["ink"], ha="right", va="top"
        )
        ax.text(1.03, -0.02, "world: A true", fontsize=10, color=p["ink_secondary"], va="top")
        ax.text(0.03, 1.02, "world: A false", fontsize=10, color=p["ink_secondary"], va="bottom")
        ax.text(
            0.80,
            0.235,
            "coherent forecasts",
            fontsize=10,
            color=p["ink_secondary"],
            rotation=-45,
            rotation_mode="anchor",
            ha="center",
            va="bottom",
        )
        ax.text(
            0.31,
            0.255,
            "better in\nboth worlds",
            fontsize=10,
            color=p["accent"],
            linespacing=1.3,
            ha="center",
            va="center",
        )
        ax.set_xlim(-0.1, 1.35)
        ax.set_ylim(-0.1, 1.2)
        ax.set_aspect("equal")
        ax.xaxis.set_major_locator(MultipleLocator(0.2))
        ax.yaxis.set_major_locator(MultipleLocator(0.2))
        ax.grid(axis="x", visible=True)
        ax.set_xlabel("Forecast of A")
        ax.set_ylabel("Forecast of not A")
        exhibit(
            fig,
            p,
            "The repaired forecast is closer to the truth in both worlds",
            subtitle="Forecasts of A and not A; red area: closer to both worlds than (0.9, 0.9)",
            source="Source: dutchbook, after Joyce (1998). Circles: equal Brier score.",
            kicker="Geometry of the repair",
            wrap=60,
            right_in=0.4,
        )
        adjust(fig, left=0.85)
        return fig

    return build


def main() -> None:
    res = json.loads(RESULTS.read_text(encoding="utf-8"))
    for name, build in (
        ("coherent-range", fig_coherent_range()),
        ("incoherence-by-model", fig_incoherence_by_model(res)),
        ("arbitrage-distribution", fig_distribution(res)),
        ("brier-before-after", fig_brier(res)),
        ("geometry-of-dominance", fig_geometry()),
    ):
        for path in save_figure(build, FIGURES / name):
            log(f"wrote {path.relative_to(FIGURES.parent.parent)}")


if __name__ == "__main__":
    main()
