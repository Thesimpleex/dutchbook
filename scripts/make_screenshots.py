"""Regenerate the product screenshots from the real CLI and the real HTML report."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from _common import ROOT, SCREENSHOTS, log, open_snapshot, snapshot_options
from animate import terminal_cast_svg
from screenshots import report_screenshot, terminal_screenshot

CLI = str(ROOT / ".venv" / "bin" / "dutchbook")
SPEC = "examples/forecastbench_tuple.toml"
DATA = "examples/forecastbench_tuple.csv"
REPORT = ROOT / "docs" / "forecastbench-report.html"


def terminal(name: str, args: list[str], display: str, title: str, columns: int) -> None:
    command = [CLI if Path(CLI).exists() else "dutchbook", *args]
    for theme in ("dark", "light"):
        out = SCREENSHOTS / f"{name}-{theme}.png"
        terminal_screenshot(
            command,
            out,
            title=title,
            display_command=display,
            theme=theme,
            columns=columns,
            cwd=ROOT,
            allow_failure=True,
        )
        log(f"wrote {out.relative_to(ROOT)}")


def cast() -> None:
    """Animated terminal session of the example on the first page of the README."""
    argv = ["check", "rain = 0.7", "wind = 40%", "rain & wind = 0.55"]
    for theme in ("dark", "light"):
        out = ROOT / "docs" / "animations" / f"check-{theme}.svg"
        terminal_cast_svg(
            [CLI if Path(CLI).exists() else "dutchbook", *argv],
            out,
            title="dutchbook check",
            display_command='dutchbook check "rain = 0.7" "wind = 40%" "rain & wind = 0.55"',
            columns=80,
            cwd=ROOT,
            theme=theme,
            allow_failure=True,
        )
        log(f"wrote {out.relative_to(ROOT)} ({out.stat().st_size / 1e3:.0f} kB)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    snapshot_options(ap)
    args = ap.parse_args()
    open_snapshot(args)
    SCREENSHOTS.mkdir(parents=True, exist_ok=True)
    cast()
    for name in ("audit", "repair"):
        terminal(
            name,
            [name, DATA, "--spec", SPEC],
            f"dutchbook {name} {DATA} --spec {SPEC}",
            f"dutchbook {name}",
            columns=96,
        )
    terminal(
        "leaderboard",
        ["forecastbench", "--round", "2024-07-21", "--no-download", "--top", "12"],
        "dutchbook forecastbench --round 2024-07-21 --top 12",
        "dutchbook forecastbench",
        columns=110,
    )
    if not REPORT.exists():
        log("docs/forecastbench-report.html missing: run scripts/make_report.py first")
        sys.exit(1)
    out = SCREENSHOTS / "report-light.png"
    report_screenshot(REPORT, out, width=1100, clip_height=1250)
    log(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
