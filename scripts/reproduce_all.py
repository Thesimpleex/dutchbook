"""Reproduce every number, figure, animation and screenshot of the README.

Audits every combination tuple of the ForecastBench snapshot in ``data/raw/`` and rewrites
``docs/results.json``, ``docs/figures/``, ``docs/animations/``, ``docs/screenshots/``,
``docs/forecastbench-report.html`` and the files under ``examples/``.

Run from the repository root after ``pip install -e ".[dev,docs]"``::

    python scripts/reproduce_all.py [--workers N] [--skip STEP ...]

The published numbers rest on the snapshot of 2026-10-03, whose checksum is in
``docs/results.json``. The archive offered for download as of 2026-12-26 lacks the variants "zero
shot" and "scratchpad", so these numbers cannot be reproduced from it. With any other snapshot than
the published one the script stops before it writes anything; ``--skip forecastbench pairwise
screenshots`` runs the steps that need no ForecastBench data. A snapshot in ``data/raw/`` is never
replaced without ``--update``, which keeps the earlier file under a name with its date.

A cold run took about 10 minutes on a ten-core laptop (the exact Dutch-book LP of every
tuple is the bulk of it); later runs reuse the caches under ``data/cache/``.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from _common import SNAPSHOT_STEPS, open_snapshot, snapshot_options

SCRIPTS = Path(__file__).resolve().parent
STEPS = (
    ("validation", "validation_experiments.py", False),
    ("forecastbench", "forecastbench_experiment.py", True),
    ("pairwise", "pairwise_experiment.py", True),
    ("extensions", "extension_experiments.py", False),
    ("figures", "make_figures.py", False),
    ("animations", "make_animations.py", False),
    ("report", "make_report.py", False),
    ("screenshots", "make_screenshots.py", False),
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--workers", type=int, help="processes for the LP stages (default: all cores)")
    snapshot_options(ap)
    ap.add_argument("--skip", nargs="*", default=[], choices=[s[0] for s in STEPS])
    args = ap.parse_args()
    if any(step not in args.skip for step in SNAPSHOT_STEPS):
        open_snapshot(args)
    for name, script, parallel in STEPS:
        if name in args.skip:
            continue
        cmd = [sys.executable, str(SCRIPTS / script)]
        if parallel and args.workers:
            cmd += ["--workers", str(args.workers)]
        if name in SNAPSHOT_STEPS and args.replace_published:
            cmd.append("--replace-published")
        start = time.time()
        print(f"[{name}] {script}", flush=True)
        subprocess.run(cmd, check=True, cwd=SCRIPTS)
        print(f"[{name}] done in {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
