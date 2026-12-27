"""Shared helpers for the experiment scripts."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any
from urllib.error import URLError

from dutchbook import __version__
from dutchbook import forecastbench as fb

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "docs" / "results.json"
FIGURES = ROOT / "docs" / "figures"
SCREENSHOTS = ROOT / "docs" / "screenshots"
RAW = ROOT / "data" / "raw"
CACHE = ROOT / "data" / "cache"

SNAPSHOT_STEPS = ("forecastbench", "pairwise", "screenshots")
"""Steps of ``reproduce_all.py`` that read the ForecastBench snapshot."""

HERO_MODEL = "GPT-4o (zero shot)"
GRAPH_MODELS = (
    "Claude-3-5-Sonnet-20240620 (zero shot)",
    "GPT-4o-2024-05-13 (zero shot)",
    "Llama-3.3-70B-Instruct-Turbo (zero shot)",
)
"""Configurations that the published results and texts name."""


def load_results() -> dict[str, Any]:
    return json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}


def metadata_now() -> dict[str, Any]:
    return {
        "generated": datetime.now(UTC).strftime("%Y-%m-%d"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            "dutchbook": __version__,
            **{name: metadata.version(name) for name in ("numpy", "scipy", "rich")},
        },
    }


def update_results(section: str, payload: Any, own_meta: bool = False) -> None:
    """Replace one top-level section of ``docs/results.json`` and refresh the metadata.

    With ``own_meta`` the metadata is stored in the section, and the rest of the file, its
    metadata included, stays as it is.
    """
    data = load_results()
    if own_meta:
        data[section] = {"meta": metadata_now(), **payload}
    else:
        data[section] = payload
        data["meta"] = metadata_now()
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(data, indent=1, sort_keys=False) + "\n", encoding="utf-8")


def snapshot_options(parser: argparse.ArgumentParser) -> None:
    """The options of :func:`open_snapshot` for a script."""
    fetch = parser.add_mutually_exclusive_group()
    fetch.add_argument("--no-download", action="store_true", help="fail instead of downloading")
    fetch.add_argument(
        "--update",
        action="store_true",
        help="fetch the snapshot offered online; the one in data/raw is kept under a dated name",
    )
    parser.add_argument(
        "--replace-published",
        action="store_true",
        help="accept another snapshot than the published one and overwrite the published results",
    )


def open_snapshot(args: argparse.Namespace) -> tuple[dict[str, Any], fb.TupleTable]:
    """The snapshot behind ``docs/results.json`` and its tuples; downloaded if there is none.

    The published numbers cannot be reproduced from any other snapshot, so another one stops the
    script before anything is written, and one that is only offered online is not downloaded.
    With ``--replace-published`` it is accepted if it has the configurations that the published
    results and texts name.
    """
    pinned = load_results().get("forecastbench", {}).get("snapshot", {})
    archive = RAW / fb.SNAPSHOT_NAME
    if archive.exists() and not args.update:
        found, where = fb.describe_snapshot(RAW), f"the snapshot in {RAW}"
        digest = fb.file_sha256(archive)
        same = digest == pinned.get("sha256")
        found = pinned if same else {**found, "sha256": digest}
    elif args.no_download:
        sys.exit(f"{archive}: file not found; run without --no-download to fetch it")
    else:
        try:
            found, where = fb.remote_snapshot(), f"the snapshot offered at {fb.SNAPSHOT_URL}"
        except URLError as exc:
            sys.exit(f"no connection to {fb.SNAPSHOT_URL} ({exc.reason}); nothing was written")
        same = found["etag"] == pinned.get("etag")
    if pinned and not (same or args.replace_published):
        sys.exit(
            f"{where} ({_facts(found)}) is not the one behind docs/results.json "
            f"({_facts(pinned)}).\n"
            "The published numbers cannot be reproduced from it; nothing was written.\n"
            "- `dutchbook forecastbench` audits any snapshot and changes no published file.\n"
            f"- `python scripts/reproduce_all.py --skip {' '.join(SNAPSHOT_STEPS)}` runs the steps "
            "without ForecastBench data.\n"
            "- `--replace-published` accepts it, if it has the configurations that the texts name, "
            "and overwrites the published results."
        )
    if not archive.exists() or args.update:
        log(f"downloading the snapshot ({_facts(found)})")
        found = fb.download_snapshot(RAW, update=args.update, progress=_progress)
    table = fb.load_tuples(RAW, CACHE)
    present = {m[1] for m in table.models}
    missing = [n for n in (HERO_MODEL, *GRAPH_MODELS) if n not in present]
    if missing:
        sys.exit(
            f"the snapshot in {RAW} ({_facts(found)}) has no forecasts of {', '.join(missing)}, "
            "which the published results and texts name.\n"
            "The published numbers cannot be reproduced from it; no published file was changed."
        )
    return found, table


def _facts(snapshot: dict[str, Any]) -> str:
    facts = [fb.snapshot_date(snapshot), f"{snapshot.get('size', 0):,} bytes"]
    if snapshot.get("sha256"):
        facts.append(f"SHA-256 {snapshot['sha256'][:8]}")
    return ", ".join(f for f in facts if f)


def _progress(done: int, total: int) -> None:
    if done % (20 << 20) < (1 << 20):
        log(f"  {done / 1e6:.0f} / {total / 1e6:.0f} MB")


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)
