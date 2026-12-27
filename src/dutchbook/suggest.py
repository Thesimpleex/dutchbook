"""Small helpers for error messages: suggestions for misspelt names and readable file errors."""

from __future__ import annotations

import difflib
from collections.abc import Iterable
from pathlib import Path


def closest(name: str, known: Iterable[str], cutoff: float = 0.6) -> str | None:
    """The known name most similar to ``name`` (ignoring case), if any is close."""
    lowered = {k.lower(): k for k in known}
    hit = difflib.get_close_matches(name.lower(), list(lowered), n=1, cutoff=cutoff)
    return lowered[hit[0]] if hit else None


def did_you_mean(name: str, known: Iterable[str], limit: int = 8) -> str:
    """``"; did you mean 'x'?"``, or the available names when nothing is similar."""
    names = list(known)
    hit = closest(name, names)
    if hit is not None:
        return f"; did you mean '{hit}'?"
    if not names:
        return ""
    more = f" and {len(names) - limit} more" if len(names) > limit else ""
    return f"; available: {', '.join(names[:limit])}{more}"


def read_text(path: str | Path) -> str:
    """Contents of a UTF-8 text file (with or without a byte-order mark).

    Raises ``FileNotFoundError`` or ``ValueError`` with a message that names the file and
    says what to do.
    """
    path = Path(path)
    if path.is_dir():
        raise ValueError(f"{path} is a folder; give the path of a file")
    if not path.exists():
        folder = path.parent
        near = [f.name for f in folder.glob(f"*{path.suffix}")] if folder.is_dir() else []
        hit = closest(path.name, near)
        hint = f"did you mean '{folder / hit}'?" if hit else "check the path"
        raise FileNotFoundError(f"{path}: file not found; {hint}")
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError(f"{path}: not a UTF-8 text file; save it as UTF-8 (CSV UTF-8)") from None
    except OSError as exc:
        raise ValueError(f"{path}: cannot be read ({(exc.strerror or 'error').lower()})") from None
