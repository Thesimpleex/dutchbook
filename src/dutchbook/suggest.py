"""Small helpers for error messages: suggestions for misspelt names and readable file errors."""

from __future__ import annotations

import difflib
import re
from collections.abc import Iterable
from pathlib import Path


def closest(name: str, known: Iterable[str], cutoff: float = 0.6) -> str | None:
    """The known name most similar to ``name`` (ignoring case), if any is close."""
    lowered = {k.lower(): k for k in known}
    hit = difflib.get_close_matches(name.lower(), list(lowered), n=1, cutoff=cutoff)
    return lowered[hit[0]] if hit else None


def _one_edit(a: str, b: str) -> bool:
    """One letter inserted, left out or replaced, or two neighbours swapped."""
    if len(a) > len(b):
        a, b = b, a
    k = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), len(a))
    if len(a) == len(b):
        swapped = a[:k] + a[k : k + 2][::-1] + a[k + 2 :]
        return a[k + 1 :] == b[k + 1 :] or swapped == b
    return len(a) + 1 == len(b) and a[k:] == b[k + 1 :]


def _parts_differ(a: list[str], b: list[str]) -> bool:
    """The parts of two names differ in single letters only, or one name has further parts."""
    if len(a) == len(b):
        return all(len(x) == len(y) == 1 for x, y in zip(a, b, strict=True) if x != y)
    short, long = sorted((a, b), key=len)
    rest = list(long)
    for part in short:
        if part not in rest:
            return False
        rest.remove(part)
    return all(rest)


def looks_like_a_typo(name: str, other: str) -> bool:
    """True when two names probably mean the same thing and one of them is misspelt.

    Upper and lower case alone never tells names apart on purpose. Numbered or lettered names
    (``team_1`` and ``team_2``, ``planA`` and ``planB``, ``a_wins`` and ``b_wins``) do, as does a
    further part (``growth`` and ``growth_eu``), and so do names of up to three letters.
    """
    a, b = name.lower(), other.lower()
    if a == b:
        return name != other
    if max(len(a), len(b)) < 4 or (len(a) == len(b) and a[:-1] == b[:-1]):
        return False
    if re.sub(r"\d+", "", a) == re.sub(r"\d+", "", b) or _parts_differ(a.split("_"), b.split("_")):
        return False
    return _one_edit(a, b) or difflib.SequenceMatcher(None, a, b).ratio() >= 0.88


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
        near = [f.stem for f in folder.glob(f"*{path.suffix}")] if folder.is_dir() else []
        hit = closest(path.stem, near)
        hint = f"did you mean '{folder / hit}{path.suffix}'?" if hit else "check the path"
        raise FileNotFoundError(f"{path}: file not found; {hint}")
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError(f"{path}: not a UTF-8 text file; save it as UTF-8 (CSV UTF-8)") from None
    except OSError as exc:
        raise ValueError(f"{path}: cannot be read ({(exc.strerror or 'error').lower()})") from None
