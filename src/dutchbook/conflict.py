"""Which forecasts actually conflict: an irreducible incoherent subset.

A Dutch book uses only the forecasts it bets on, so the forecasts with a non-zero stake are
already incoherent on their own. A *deletion filter* shrinks that set: a forecast is dropped
as long as the remaining ones still admit a Dutch book. Leaving out forecasts can only remove
bets, so incoherence is monotone in the subset and the filter ends with a set that is
incoherent while every proper subset of it is coherent.

The result is minimal by inclusion. It is not claimed to be the smallest conflicting set by
count, which is a combinatorial problem, and a large forecast set can contain several
independent conflicts. Among the forecasts that can be dropped, the one that leaves the
largest guaranteed profit goes first, so that a material conflict is reported in preference to
one caused by rounding.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from dutchbook.audit import ENUMERATION_ATOMS
from dutchbook.batch import box_distances
from dutchbook.coherence import DEFAULT_TOL, check_forecasts
from dutchbook.logic import (
    Formula,
    as_formula,
    as_knowledge,
    collect_atoms,
    world_space,
)
from dutchbook.oracle import MilpOracle, find_dutch_book_cg
from dutchbook.quotes import QuoteLike, Quotes, as_quotes


@dataclass(frozen=True)
class Conflict:
    """An incoherent set of forecasts none of whose proper subsets is incoherent.

    Attributes
    ----------
    indices : tuple of int
        Positions of the forecasts; empty when all forecasts are coherent.
    profit : float
        Guaranteed profit per unit of total stake against these forecasts alone.
    """

    indices: tuple[int, ...]
    profit: float

    def __len__(self) -> int:
        return len(self.indices)

    def __iter__(self) -> Iterator[int]:
        return iter(self.indices)


def minimal_conflict(
    formulas: Sequence[Formula | str],
    forecasts: Sequence[float] | np.ndarray | None = None,
    given: Sequence[Formula | str] | Formula | str | None = None,
    quotes: Quotes | Sequence[QuoteLike] | None = None,
    tol: float = DEFAULT_TOL,
) -> Conflict:
    """A set of forecasts that is incoherent on its own and minimal by inclusion.

    Removing any one of the returned forecasts leaves a coherent set. ``given`` lists
    background knowledge, which always stays in force; pass ``quotes`` instead of
    ``forecasts`` for bids and asks.
    """
    if (forecasts is None) == (quotes is None):
        raise ValueError("pass either forecasts or quotes")
    fs = [as_formula(f) for f in formulas]
    if quotes is not None:
        box = as_quotes(quotes, len(fs))
    else:
        q = check_forecasts(forecasts if forecasts is not None else [], len(fs))
        box = Quotes(q, q)
    known = as_knowledge(given)
    keep = list(range(len(fs)))
    if len(collect_atoms([*fs, *known])) > ENUMERATION_ATOMS:
        keep = _shrink_generated(fs, box, known, tol)
        if not keep:
            return Conflict((), 0.0)
        known = _relevant([fs[j] for j in keep], known)
        if len(collect_atoms([*(fs[j] for j in keep), *known])) > ENUMERATION_ATOMS:
            return _filter_generated(fs, box, known, keep, tol)
    W = world_space([fs[j] for j in keep], given=known).W
    lower, upper = box.select(keep).lower, box.select(keep).upper
    profit, stakes = box_distances(W, lower, upper)
    if profit[0] <= tol:
        return Conflict((), 0.0)
    used = np.flatnonzero(np.abs(stakes[0]) > 1e-9)
    W = np.unique(W[:, used], axis=0)  # fewer forecasts leave fewer distinct worlds
    ((indices, value),) = conflicts(W, lower[None, used], upper[None, used], tol)
    return Conflict(tuple(keep[used[j]] for j in indices), value)


def conflicts(
    W: np.ndarray, lower: np.ndarray, upper: np.ndarray, tol: float = DEFAULT_TOL
) -> list[tuple[tuple[int, ...], float]]:
    """Deletion filter for many forecast sets over the same worlds at once.

    Every round tests, for each set, all candidates for removal in one stacked LP.
    """
    n = lower.shape[0]
    profit, stakes = box_distances(W, lower, upper)
    size = np.abs(stakes)
    keep = size > 1e-9 * np.maximum(size.max(axis=1, keepdims=True), 1e-300)
    keep[profit <= tol] = False
    active = np.flatnonzero(keep.sum(axis=1) > 1)
    while active.size:
        rows, drop = np.nonzero(keep[active])
        owner = active[rows]
        mask = keep[owner]
        mask[np.arange(owner.size), drop] = False
        rest, _ = box_distances(
            W, np.where(mask, lower[owner], 0.0), np.where(mask, upper[owner], 1.0)
        )
        still = []
        for g in active:
            own = np.flatnonzero(owner == g)
            best = own[int(np.argmax(np.round(rest[own], 12)))]
            if rest[best] > tol:
                keep[g, drop[best]] = False
                if keep[g].sum() > 1:
                    still.append(g)
        active = np.array(still, dtype=int)
    if n:
        final, _ = box_distances(W, np.where(keep, lower, 0.0), np.where(keep, upper, 1.0))
    return [
        (tuple(int(j) for j in np.flatnonzero(keep[g])), float(final[g]) if keep[g].any() else 0.0)
        for g in range(n)
    ]


def _relevant(formulas: Sequence[Formula], known: Sequence[Formula]) -> tuple[Formula, ...]:
    """Knowledge connected to ``formulas`` through shared atoms (the rest cannot matter)."""
    atoms = set(collect_atoms(formulas))
    chosen: list[Formula] = []
    pending = list(known)
    while linked := [f for f in pending if atoms.intersection(f.atoms())]:
        chosen += linked
        pending = [f for f in pending if f not in linked]
        atoms.update(collect_atoms(linked))
    return tuple(f for f in known if f in chosen)


def _generated_book(
    fs: Sequence[Formula], box: Quotes, known: Sequence[Formula], keep: Sequence[int], tol: float
) -> tuple[float, np.ndarray]:
    part = [fs[j] for j in keep]
    oracle = MilpOracle(part, given=known)
    cg = find_dutch_book_cg(part, None, "l1", tol, oracle=oracle, quotes=box.select(keep))
    return cg.book.profit, np.abs(cg.book.stakes)


def _shrink_generated(
    fs: Sequence[Formula], box: Quotes, known: Sequence[Formula], tol: float
) -> list[int]:
    """Forecasts used by an optimal book over all worlds (column generation)."""
    profit, stakes = _generated_book(fs, box, known, range(len(fs)), tol)
    return [int(j) for j in np.flatnonzero(stakes > 1e-9)] if profit > tol else []


def _filter_generated(
    fs: Sequence[Formula], box: Quotes, known: Sequence[Formula], keep: list[int], tol: float
) -> Conflict:
    """Deletion filter with column generation: one pass, smallest stakes first."""
    profit, stakes = _generated_book(fs, box, known, keep, tol)
    for j in [keep[i] for i in np.argsort(stakes, kind="stable")]:
        rest = [i for i in keep if i != j]
        if j in keep and rest:
            value, used = _generated_book(fs, box, known, rest, tol)
            if value > tol:
                keep = [i for i, s in zip(rest, used, strict=True) if s > 1e-9]
                profit = value
    return Conflict(tuple(keep), profit)
