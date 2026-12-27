"""Shared helpers for the experiment scripts."""

from __future__ import annotations

import json
import platform
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from dutchbook import __version__

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "docs" / "results.json"
FIGURES = ROOT / "docs" / "figures"
SCREENSHOTS = ROOT / "docs" / "screenshots"
RAW = ROOT / "data" / "raw"
CACHE = ROOT / "data" / "cache"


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


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)
