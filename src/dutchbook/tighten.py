"""Smallest and largest probabilities given forecasts or quotes, and the tightest quotes.

Two linear programs give the smallest and the largest probability of a formula over the coherent
forecasts that fit inside all quotes. For the quoted formulas themselves the result is the
tightest bid and ask (the natural extension). The variables are the worlds. With many worlds
the programs start from a few of them and add the world that lowers the objective most until
none does (column generation); the missing worlds are then proven not to matter. Up to 16 basic
events the next world is found in the list of all worlds, beyond by integer programming.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from dutchbook.audit import ENUMERATION_ATOMS
from dutchbook.coherence import DEFAULT_TOL
from dutchbook.logic import (
    Formula,
    WorldSpace,
    as_formula,
    as_knowledge,
    collect_atoms,
    world_space,
)
from dutchbook.oracle import MilpOracle, WorldOracle, find_dutch_book_cg
from dutchbook.quotes import (
    IncoherentForecastsError,
    QuoteLike,
    Quotes,
    as_quotes,
    extreme_measure,
    quote_distance,
)

FEW_WORLDS = 256
"""Up to this many distinct worlds the programs contain all of them from the start."""


@dataclass(frozen=True)
class CoherentQuotes:
    """Tightest coherent quotes implied by the quotes of a set of events.

    Attributes
    ----------
    bid, ask : ndarray
        Natural extension: the smallest and largest probability of every formula over the
        coherent forecasts that fit inside all quotes.
    quoted : Quotes
        The quotes as entered.
    widening : float
        Amount added on both sides of every quote before tightening. Zero when the quotes
        avoid sure loss; otherwise the guaranteed profit per unit of total stake, which is
        the smallest uniform widening that removes the Dutch book.
    """

    bid: np.ndarray
    ask: np.ndarray
    quoted: Quotes
    widening: float


class _ListedWorlds:
    """Finds the cheapest world by looking at all of them."""

    def __init__(self, space: WorldSpace):
        self.space, self.atoms = space, space.atoms

    def minimum(self, direction: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        values = self.space.W @ direction
        row = int(np.argmin(values))
        return self.space.W[row], self.space.assignments[row], float(values[row])


def coherent_quotes(
    formulas: Sequence[Formula | str],
    quotes: Quotes | Sequence[QuoteLike],
    given: Sequence[Formula | str] | Formula | str | None = None,
    widen: bool = False,
    atoms: Sequence[str] | None = None,
    tol: float = DEFAULT_TOL,
) -> CoherentQuotes:
    """Tightest coherent bid and ask for every formula (natural extension).

    Parameters
    ----------
    quotes
        One entry per formula: a probability or ``(bid, ask)`` with ``None`` for a missing side.
    given
        Background knowledge: formulas that hold in every world.
    widen
        What to do when the quotes admit a Dutch book. ``False`` raises; ``True`` first widens
        every quote by the guaranteed profit, the smallest uniform change that removes it.

    Raises
    ------
    IncoherentForecastsError
        If the quotes admit a Dutch book and ``widen`` is false.
    """
    fs = [as_formula(f) for f in formulas]
    m = len(fs)
    qs = as_quotes(quotes, m)
    found = extreme_values(fs, qs, range(m), as_knowledge(given), atoms, tol, widen)
    bid, ask = np.maximum(found.lower, 0.0), np.minimum(found.upper, 1.0)
    return CoherentQuotes(bid, np.maximum(bid, ask), qs, found.widening)


@dataclass(frozen=True)
class Extremes:
    """Smallest and largest probabilities of some formulas, with the measures attaining them.

    The measures (one row per formula) refer to the worlds of ``space``: all of them, or the
    generated ones when there are many.
    """

    lower: np.ndarray
    upper: np.ndarray
    lower_measures: np.ndarray
    upper_measures: np.ndarray
    widening: float
    space: WorldSpace


def extreme_values(
    fs: Sequence[Formula],
    quotes: Quotes,
    targets: Sequence[int],
    known: Sequence[Formula] = (),
    atoms: Sequence[str] | None = None,
    tol: float = DEFAULT_TOL,
    widen: bool = False,
) -> Extremes:
    """Range of the formulas at the positions ``targets`` over the coherent forecasts in the box.

    Quotes with a Dutch book raise, or are widened by the guaranteed profit with ``widen``.
    """
    oracle: WorldOracle | None = None
    n_atoms = len(atoms) if atoms is not None else len(collect_atoms([*fs, *known]))
    if n_atoms > ENUMERATION_ATOMS:
        oracle = MilpOracle(fs, atoms, known)
    else:
        space = world_space(fs, atoms, known)
        if space.W.shape[0] > FEW_WORLDS:
            oracle = _ListedWorlds(space)
    if oracle is not None:
        cg = find_dutch_book_cg(fs, None, "l1", tol, oracle=oracle, quotes=quotes)
        space = WorldSpace(tuple(fs), oracle.atoms, cg.worlds, cg.assignments, tuple(known))
    dist = quote_distance(space.W, quotes).value
    if dist > tol and not widen:
        raise IncoherentForecastsError(dist)
    # at exactly the minimal widening the feasible set has no interior: leave solver tolerance
    room = max(dist, 0.0) + (1e-9 if dist > 0 else 0.0)
    lo, hi = np.maximum(quotes.lower - room, 0.0), np.minimum(quotes.upper + room, 1.0)
    unit = np.eye(len(fs))[list(targets)]
    values, measures, space = _minima(space, oracle, lo, hi, np.vstack([unit, -unit]), tol)
    n = len(unit)
    widening = dist if dist > tol else 0.0
    return Extremes(values[:n], -values[n:], measures[:n], measures[n:], widening, space)


def _minima(
    space: WorldSpace,
    oracle: WorldOracle | None,
    lo: np.ndarray,
    hi: np.ndarray,
    costs: np.ndarray,
    tol: float,
) -> tuple[np.ndarray, np.ndarray, WorldSpace]:
    """Minimum of every row of ``costs`` over the measures in the box, adding worlds as needed."""
    W, assignments = space.W, space.assignments
    values = np.empty(len(costs))
    measures: list[np.ndarray] = [np.empty(0)] * len(costs)
    pending = list(range(len(costs)))
    while pending:
        have = {_key(w) for w in W}
        new: dict[bytes, tuple[np.ndarray, np.ndarray]] = {}
        still = []
        for i in pending:
            measures[i], y, z = extreme_measure(W, lo, hi, W @ costs[i])
            values[i] = float((W @ costs[i]) @ measures[i])
            if oracle is None:
                continue
            world, assignment, bound = oracle.minimum(costs[i] - y)
            if bound < z - tol and _key(world) not in have:
                new[_key(world)] = (world, assignment)
                still.append(i)
        if new:
            W = np.vstack([W, *(w for w, _ in new.values())])
            assignments = np.vstack([assignments, *(a for _, a in new.values())])
        pending = still
    padded = np.zeros((len(costs), W.shape[0]))
    for i, measure in enumerate(measures):
        padded[i, : measure.size] = measure
    return values, padded, replace(space, W=W, assignments=assignments)


def _key(world: np.ndarray) -> bytes:
    return world.astype(np.uint8).tobytes()
