"""Explanatory animation from docs/results.json: moving every forecast toward its projection."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from _common import RESULTS, ROOT, log
from animate import save_animation
from matplotlib.ticker import FuncFormatter, MultipleLocator

from dutchbook.viz import exhibit, style

N_FRAMES = 44


def main() -> None:
    path = json.loads(RESULTS.read_text(encoding="utf-8"))["forecastbench"]["repair_path"]
    t = np.array(path["t"])
    whole, cells = np.array(path["brier"]), np.array(path["brier_cells"])
    worse = path["tuples_worse_than_unrepaired"]
    n = path["n_tuples"]
    grid = np.linspace(0.0, 1.0, N_FRAMES)
    assert max(worse) == 0  # the title says so
    assert min(whole.min(), cells.min()) > 0.14
    assert max(whole.max(), cells.max()) < 0.22

    def draw(ax: Any, p: dict[str, Any], i: int) -> None:
        s = grid[i]
        mask = t <= s + 1e-9
        ts = np.append(t[mask], s)
        gap = float(np.interp(s, t, whole) - np.interp(s, t, cells))
        push = 9 if abs(gap) < 0.007 else 0  # keep the two printed values apart
        up = 1 if gap >= 0 else -1
        for values, colour, name, shift in (
            (whole, p["accent"], "all six forecasts", up * push),
            (cells, p["ink_secondary"], "four joint cells only", -up * push),
        ):
            now = float(np.interp(s, t, values))
            ax.plot(ts, np.append(values[mask], now), color=colour, lw=2.2, zorder=3)
            ax.plot([s], [now], "o", ms=6.5, color=colour, zorder=4, clip_on=False)
            ax.annotate(
                f"{now:.3f}  {name}",
                (s, now),
                xytext=(9, shift),
                textcoords="offset points",
                va="center",
                fontsize=10,
                color=colour,
                annotation_clip=False,
            )
        ax.set_xlim(0, 1)
        ax.set_ylim(0.14, 0.22)
        ax.xaxis.set_major_locator(MultipleLocator(0.2))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
        ax.yaxis.set_major_locator(MultipleLocator(0.02))
        ax.grid(axis="x", visible=True)
        ax.set_xlabel("Share of the way from the forecast to its repaired value")
        ax.set_ylabel("Mean Brier score")
        if i == 0:
            exhibit(
                ax.figure,
                p,
                "The Brier score falls along the whole way to the repaired forecasts; over all "
                "six, no tuple gets worse",
                subtitle=f"{n:,} resolved tuples; the vertical axis starts at 0.14",
                source=(
                    "Source: ForecastBench combination questions (Karger et al. 2025); "
                    "dutchbook repair."
                ),
                kicker="ForecastBench · repair",
                wrap=66,
                right_in=2.15,
            )

    for out in save_animation(
        draw,
        N_FRAMES,
        ROOT / "docs" / "animations" / "repair-path",
        style=style,
        figsize=(8.0, 5.0),
        fps=16,
        dpi=100,
        hold_last=28,
    ):
        log(f"wrote {out.relative_to(ROOT)} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
