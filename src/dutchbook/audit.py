"""High-level audit and repair of forecasts attached to formulas."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from dutchbook.coherence import (
    DEFAULT_TOL,
    DutchBook,
    StakeNorm,
    check_forecasts,
    coherence_distance,
    find_dutch_book,
)
from dutchbook.dominance import (
    WEIGHTS_NEED_BRIER,
    DominanceCertificate,
    dominance_certificate,
)
from dutchbook.logic import (
    Formula,
    WorldSpace,
    as_formula,
    as_knowledge,
    collect_atoms,
    world_space,
)
from dutchbook.oracle import MilpOracle, find_dutch_book_cg
from dutchbook.projection import (
    Projection,
    box_gap,
    check_weights,
    euclidean_projection,
    kl_projection,
)
from dutchbook.quotes import (
    QuoteLike,
    Quotes,
    as_quotes,
    find_quote_book,
    quote_book,
    quote_distance,
)

Knowledge = Sequence[Formula | str] | Formula | str | None
Divergence = Literal["brier", "kl"]
Method = Literal["auto", "enumerate", "column-generation"]
_DISTANCES: tuple[Literal["linf", "l1", "l2"], ...] = ("linf", "l1", "l2")
ENUMERATION_ATOMS = 16
"""``method="auto"`` enumerates worlds up to this many atoms and generates columns beyond."""


@dataclass(frozen=True)
class Audit:
    """Coherence audit of one forecast set.

    Attributes
    ----------
    space : WorldSpace
        Distinct worlds and truth matrix of the formulas.
    labels : tuple of str
        Display name of every formula.
    forecasts : ndarray
        The audited forecasts (``nan`` where a bid and an ask were given instead).
    book : DutchBook
        Optimal Dutch book for the requested stake norm (all-zero stakes if coherent).
    distances : dict
        Distance of the forecasts to the coherent polytope in the ℓ∞, ℓ1 and ℓ2 norms
        (only the norms that were computed when worlds are generated, not enumerated).
    exhaustive : bool
        True when ``space`` lists every distinct world. With column generation ``space``
        holds only the generated worlds; the guaranteed profit is still certified for all.
    quotes : Quotes or None
        Bids and asks, when the audit was made against quotes with a spread.
    """

    space: WorldSpace
    labels: tuple[str, ...]
    forecasts: np.ndarray
    book: DutchBook
    distances: dict[str, float]
    exhaustive: bool = True
    quotes: Quotes | None = None

    @property
    def coherent(self) -> bool:
        """True when no Dutch book exists (quotes with a spread: they avoid sure loss)."""
        return self.book.coherent


@dataclass(frozen=True)
class Repair:
    """Coherentized forecasts with their accuracy-dominance certificate.

    With ``weights`` the projection minimises the weighted squared distance and the
    certificate refers to the weighted Brier score. ``exhaustive`` is false when only some
    worlds were generated: ``space`` and the scores in ``certificate`` then cover those.
    """

    space: WorldSpace
    labels: tuple[str, ...]
    forecasts: np.ndarray
    repaired: np.ndarray
    divergence: Divergence
    projection: Projection
    certificate: DominanceCertificate
    weights: np.ndarray | None = None
    exhaustive: bool = True

    @property
    def guaranteed_improvement(self) -> float:
        """Improvement of the score that no world falls below.

        ``divergence - gap`` always holds; the smallest improvement counts when it is computed
        over all worlds.
        """
        c = self.certificate
        by_gap = c.divergence - c.gap
        return max(c.min_improvement, by_gap) if self.exhaustive else by_gap


def _names(fs: Sequence[Formula], labels: Sequence[str] | None) -> tuple[str, ...]:
    names = tuple(labels) if labels is not None else tuple(str(f) for f in fs)
    if len(names) != len(fs):
        raise ValueError("labels must match formulas in length")
    return names


def audit(
    formulas: Sequence[Formula | str],
    forecasts: Sequence[float] | np.ndarray | None = None,
    labels: Sequence[str] | None = None,
    stake_norm: StakeNorm = "l1",
    atoms: Sequence[str] | None = None,
    tol: float = DEFAULT_TOL,
    method: Method = "auto",
    given: Knowledge = None,
    quotes: Quotes | Sequence[QuoteLike] | None = None,
) -> Audit:
    """Test ``forecasts`` for coherence and price the Dutch book against them.

    Parameters
    ----------
    formulas
        One formula (or string) per forecast.
    forecasts
        Probabilities in ``[0, 1]``.
    stake_norm
        ``"l1"``: total stake ≤ 1 (profit = sup-norm distance to coherence, as in
        Andrews and Sarkar 2026); ``"linf"``: every stake ≤ 1 (ℓ1 distance);
        ``"l2"``: Euclidean stake norm (ℓ2 distance).
    method
        ``"enumerate"`` lists all worlds (up to 22 atoms); ``"column-generation"`` prices
        the Dutch book with a MILP oracle and scales to many atoms; ``"auto"`` enumerates
        up to 16 atoms.
    given
        Background knowledge: formulas that hold in every world, for example ``["B -> A"]``
        or ``["exactly_one(A, B, C)"]``. The book then has to win only in the worlds that
        satisfy them.
    quotes
        Instead of ``forecasts``: one entry per formula, a probability or a pair
        ``(bid, ask)`` with ``None`` for a side that is not quoted. The bettor buys at the
        ask and sells at the bid. Quotes whose bids equal their asks are point forecasts.

    Raises
    ------
    ContradictoryKnowledgeError
        If no world satisfies ``given``.
    """
    fs = [as_formula(f) for f in formulas]
    names = _names(fs, labels)
    if (forecasts is None) == (quotes is None):
        raise ValueError("pass either forecasts or quotes")
    box = None if quotes is None else as_quotes(quotes, len(fs))
    if box is not None and box.point:
        forecasts, box = box.bid, None
    if box is not None:
        q = np.where(box.bid == box.ask, box.bid, np.nan)
    else:
        q = check_forecasts(forecasts if forecasts is not None else [], len(fs))
    known = as_knowledge(given)
    if _use_column_generation(fs, atoms, method, known):
        return _audit_cg(fs, q, names, stake_norm, atoms, tol, known, box)
    space = world_space(fs, atoms, known)
    if box is not None:
        book = find_quote_book(space.W, box, stake_norm, tol)
        distances = {str(n): quote_distance(space.W, box, n).value for n in _DISTANCES}
        return Audit(space, names, q, book, distances, quotes=box)
    book = find_dutch_book(space.W, q, stake_norm, tol)
    distances = {str(n): coherence_distance(space.W, q, n).value for n in _DISTANCES}
    return Audit(space, names, q, book, distances)


def repair(
    formulas: Sequence[Formula | str],
    forecasts: Sequence[float] | np.ndarray,
    labels: Sequence[str] | None = None,
    divergence: Divergence = "brier",
    atoms: Sequence[str] | None = None,
    tol: float = DEFAULT_TOL,
    eps: float = 1e-6,
    method: Method = "auto",
    given: Knowledge = None,
    weights: Sequence[float] | np.ndarray | None = None,
) -> Repair:
    """Project forecasts onto the coherent polytope and certify the improvement.

    ``divergence="brier"`` is the Euclidean projection and guarantees
    ``Brier(q, w) - Brier(p, w) ≥ ‖p - q‖²`` in every world ``w``; ``"kl"`` is the KL
    projection with the analogous log-score guarantee (``q`` clipped to
    ``[eps, 1 - eps]``). The guarantee concerns the whole forecast vector.

    Parameters
    ----------
    given
        Background knowledge: formulas that hold in every world. The guarantee then covers
        the worlds that satisfy them, and no others.
    weights
        Positive confidence per forecast; a forecast with a larger weight moves less. The
        projection minimises ``Σ_j w_j (p_j - q_j)²`` and the guarantee is about the
        *weighted* Brier score ``Σ_j w_j (y_j - W_wj)²``; the unweighted score can get worse
        in some world. Weights of one change nothing. Not available for ``"kl"``.
    """
    if divergence not in ("brier", "kl"):
        raise ValueError("divergence must be 'brier' or 'kl'")
    fs = [as_formula(f) for f in formulas]
    names = _names(fs, labels)
    q = check_forecasts(forecasts, len(fs))
    w = check_weights(weights, len(fs))
    if w is not None and divergence == "kl":
        raise ValueError(WEIGHTS_NEED_BRIER)
    known = as_knowledge(given)
    generated = _use_column_generation(fs, atoms, method, known)
    oracle = MilpOracle(fs, atoms, known) if generated else None
    space = None if generated else world_space(fs, atoms, known)
    source = oracle if space is None else space.W
    assert source is not None
    proj = (
        euclidean_projection(source, q, weights=w)
        if divergence == "brier"
        else kl_projection(source, q, eps=eps)
    )
    if space is None:
        assert oracle is not None
        space = _generated_space(oracle, proj.vertices)
    scoring: Literal["brier", "log"] = "brier" if divergence == "brier" else "log"
    cert = dominance_certificate(space.W, proj.q, proj.point, scoring, proj.gap, tol, w)
    return Repair(space, names, q, proj.point, divergence, proj, cert, w, not generated)


def _generated_space(oracle: MilpOracle, vertices: np.ndarray) -> WorldSpace:
    """World space of generated vertices, with an admissible assignment for each."""
    assignments = np.array([oracle.solve(_pin(v))[1] for v in vertices])
    return WorldSpace(oracle.formulas, oracle.atoms, vertices, assignments, oracle.given)


def _pin(vertex: np.ndarray) -> np.ndarray:
    """Direction whose unique minimiser is ``vertex``: reward agreement with it."""
    return np.where(vertex > 0.5, -1.0, 1.0)


def _use_column_generation(
    formulas: Sequence[Formula],
    atoms: Sequence[str] | None,
    method: Method,
    known: Sequence[Formula] = (),
) -> bool:
    if method not in ("auto", "enumerate", "column-generation"):
        raise ValueError("method must be 'auto', 'enumerate' or 'column-generation'")
    if method != "auto":
        return method == "column-generation"
    n = len(atoms) if atoms is not None else len(collect_atoms([*formulas, *known]))
    return n > ENUMERATION_ATOMS


def _audit_cg(
    fs: Sequence[Formula],
    q: np.ndarray,
    names: tuple[str, ...],
    stake_norm: StakeNorm,
    atoms: Sequence[str] | None,
    tol: float,
    known: Sequence[Formula],
    box: Quotes | None,
) -> Audit:
    oracle = MilpOracle(fs, atoms, known)
    proj, diff = _nearest(oracle, q, box)
    dist = float(np.linalg.norm(diff))
    # whether a book exists does not depend on the bound on the stakes: the linear program decides
    norm: StakeNorm = "l1" if stake_norm == "l2" else stake_norm
    cg = find_dutch_book_cg(fs, q if box is None else None, norm, tol, oracle=oracle, quotes=box)
    space = WorldSpace(tuple(fs), oracle.atoms, cg.worlds, cg.assignments, oracle.given)
    distances = {"linf" if norm == "l1" else "l1": cg.upper_bound, "l2": dist}
    book = cg.book
    if stake_norm == "l2" and book.coherent:
        book = replace(book, stake_norm="l2")
    elif stake_norm == "l2":
        # no world pays less than dist - gap / (2 dist) (Frank-Wolfe gap of the squared distance)
        profit = dist - proj.gap / (2.0 * dist)
        if profit <= book.profit:  # stakes with ‖s‖₁ ≤ 1 also satisfy ‖s‖₂ ≤ 1
            book = replace(book, stake_norm="l2")
            return Audit(space, names, q, book, distances, exhaustive=False, quotes=box)
        space = _generated_space(oracle, proj.vertices)
        if box is not None:
            book = quote_book(proj.vertices, box, diff / dist, "l2", proj.weights, 0.0)
            book = replace(book, profit=profit)
        else:
            stakes = diff / dist
            payoffs = (proj.vertices - q) @ stakes
            book = DutchBook(stakes, payoffs, profit, "l2", proj.weights, False)
    return Audit(space, names, q, book, distances, exhaustive=False, quotes=box)


def _nearest(
    oracle: MilpOracle, q: np.ndarray, box: Quotes | None
) -> tuple[Projection, np.ndarray]:
    """Euclidean projection and the difference to the forecasts (or to the quoted box)."""
    if box is not None:
        return box_gap(oracle, box.lower, box.upper)
    proj = euclidean_projection(oracle, q)
    return proj, proj.point - q
