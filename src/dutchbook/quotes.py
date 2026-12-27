"""Quotes with a spread: a bid and an ask per event instead of one probability.

A market maker buys the contract on ``φ_j`` at the bid ``b_j`` and sells it at the ask
``a_j ≥ b_j``. A bettor therefore *buys at the ask and sells at the bid*: with stakes
``u, v ≥ 0`` (bought, sold) the payoff in world ``w`` is

    π_w(u, v) = Σ_j u_j (W_wj - a_j) + v_j (b_j - W_wj).

A missing bid is a bid of 0 and a missing ask an ask of 1: nobody gains by selling a contract
for nothing or by buying it for its largest payoff.

Duality. For total stake ``Σ_j (u_j + v_j) ≤ 1`` the minimax theorem gives

    max_{u,v} min_w π_w  =  min_{p ∈ C} max_{u,v} Σ_j u_j (p_j - a_j) + v_j (b_j - p_j)
                         =  min_{p ∈ C} max_j max(b_j - p_j, p_j - a_j, 0),

because a linear function on ``{u, v ≥ 0, Σ ≤ 1}`` is largest at a unit vector or at zero.
The guaranteed profit is the sup-norm distance between the coherent polytope ``C`` and the box
``B = Π_j [b_j, a_j]``. It is also the smallest amount by which every quote has to be widened
on both sides to remove the sure loss. ``‖(u, v)‖_∞ ≤ 1`` gives the ℓ1 distance and
``‖(u, v)‖₂ ≤ 1`` the Euclidean distance. With ``a = b = q`` everything reduces to
:mod:`dutchbook.coherence`.

Quotes without a Dutch book *avoid sure loss*: some coherent probability fits inside every
spread. They can still be wider than they need to be. The tightest coherent quotes are the
natural extension (Walley 1991), ``[min p_j, max p_j]`` over ``p ∈ C ∩ B``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from dutchbook._lp import INFEASIBLE, solve_lp
from dutchbook.coherence import (
    DEFAULT_TOL,
    STAKE_NORMS,
    Distance,
    DutchBook,
    StakeNorm,
    check_matrix,
)
from dutchbook.logic import Formula, WorldSpace, as_formula, world_space
from dutchbook.projection import box_gap

QuoteLike = float | Sequence[float | None]
"""One quote: a probability, or ``(bid, ask)`` with ``None`` for a missing side."""


class IncoherentForecastsError(ValueError):
    """The forecasts admit no coherent extension because they are already incoherent."""

    def __init__(self, distance: float) -> None:
        super().__init__(
            f"forecasts are incoherent (sup-norm distance {distance:.3g} to the coherent set); "
            "repair them first or audit for the Dutch book"
        )
        self.distance = distance


@dataclass(frozen=True)
class Quotes:
    """Bid and ask per formula; ``nan`` marks a side that is not quoted."""

    bid: np.ndarray
    ask: np.ndarray

    def __len__(self) -> int:
        return int(self.bid.size)

    @property
    def lower(self) -> np.ndarray:
        """Bids with 0 for a missing bid."""
        return np.where(np.isnan(self.bid), 0.0, self.bid)

    @property
    def upper(self) -> np.ndarray:
        """Asks with 1 for a missing ask."""
        return np.where(np.isnan(self.ask), 1.0, self.ask)

    @property
    def point(self) -> bool:
        """True when bid and ask agree everywhere, so that the quotes are point forecasts."""
        return bool((self.bid == self.ask).all())

    def select(self, indices: Sequence[int]) -> Quotes:
        ix = np.asarray(indices, dtype=int)
        return Quotes(self.bid[ix], self.ask[ix])


def as_quotes(quotes: Quotes | Sequence[QuoteLike], m: int | None = None) -> Quotes:
    """Validate quotes: one entry per formula, ``0 ≤ bid ≤ ask ≤ 1``, at least one side each.

    A crossed quote (bid above ask) is rejected. It would be an arbitrage on its own; two
    venues that disagree can be entered as two forecasts of the same event.
    """
    if isinstance(quotes, Quotes):
        bid, ask = np.asarray(quotes.bid, dtype=float), np.asarray(quotes.ask, dtype=float)
    else:
        pairs = [_pair(x) for x in quotes]
        bid = np.array([b for b, _ in pairs], dtype=float)
        ask = np.array([a for _, a in pairs], dtype=float)
    if bid.shape != ask.shape or bid.ndim != 1 or (m is not None and bid.size != m):
        raise ValueError(f"expected {m} quotes, got {bid.size}")
    for j, (b, a) in enumerate(zip(bid, ask, strict=True)):
        if np.isnan(b) and np.isnan(a):
            raise ValueError(f"quote {j}: needs a bid, an ask, or both")
        for side in (b, a):
            if not np.isnan(side) and not 0.0 <= side <= 1.0:
                raise ValueError(f"quote {j}: {side:g} is outside [0, 1]")
        if b > a:
            raise ValueError(crossed_quote(b, a, f"quote {j}: "))
    return Quotes(bid, ask)


def crossed_quote(bid: float, ask: float, where: str = "") -> str:
    """Error text for a bid above the ask."""
    return (
        f"{where}the bid {bid:g} is above the ask {ask:g}; swap them, or enter prices of two "
        "venues as two forecasts of the same event"
    )


def _pair(x: Any) -> tuple[float, float]:
    if isinstance(x, (int, float, np.floating, np.integer)):
        return float(x), float(x)
    if isinstance(x, str) or not hasattr(x, "__len__") or len(x) != 2:
        raise ValueError(f"a quote is a number or a pair (bid, ask), got {x!r}")
    b, a = (np.nan if side is None else float(side) for side in x)
    return b, a


def price_from_decimal_odds(odds: float) -> float:
    """Price of a unit-payoff contract implied by decimal odds: ``1 / odds``.

    Decimal odds ``d`` return ``d`` per unit of money staked, so a contract that pays 1 costs
    ``1 / d``. A bookmaker only sells such contracts: enter the price as an ask without a bid,
    ``quotes=[(None, price_from_decimal_odds(2.10)), ...]``. A stake of ``s`` contracts is a
    wager of ``s / d`` in money.
    """
    d = float(odds)
    if not np.isfinite(d) or d < 1.0:
        raise ValueError(f"decimal odds must be at least 1, got {odds!r}")
    return 1.0 / d


def quote_distance(
    W: np.ndarray, quotes: Quotes, norm: Literal["linf", "l1", "l2"] = "linf"
) -> Distance:
    """Distance between the coherent polytope and the box of the quotes (LP, or Wolfe for ℓ2).

    ``point`` is a coherent forecast attaining it; it need not be unique.
    """
    W = check_matrix(W)
    k, m = W.shape
    quotes = as_quotes(quotes, m)
    lo, hi = quotes.lower, quotes.upper
    if norm == "l2":
        proj, x = box_gap(W, lo, hi)
        return Distance(float(np.linalg.norm(x)), "l2", proj.dense_weights(W), proj.point)
    if norm not in ("linf", "l1"):
        raise ValueError("norm must be 'linf', 'l1' or 'l2'")
    # variables [λ (k), excess]: one common excess (linf) or one per formula (l1)
    width = 1 if norm == "linf" else m
    slack = np.ones((m, 1)) if norm == "linf" else np.eye(m)
    res = solve_lp(
        np.concatenate([np.zeros(k), np.ones(width)]),
        A_ub=np.vstack([np.hstack([W.T, -slack]), np.hstack([-W.T, -slack])]),
        b_ub=np.concatenate([hi, -lo]),
        A_eq=np.concatenate([np.ones(k), np.zeros(width)])[None, :],
        b_eq=[1.0],
        bounds=[(0, None)] * (k + width),
    )
    if not res.success:
        raise RuntimeError(f"distance LP failed: {res.message}")
    weights = np.clip(res.x[:k], 0.0, None)
    weights /= weights.sum()
    return Distance(float(res.fun), norm, weights, W.T @ weights)


def find_quote_book(
    W: np.ndarray, quotes: Quotes, stake_norm: StakeNorm = "l1", tol: float = DEFAULT_TOL
) -> DutchBook:
    """Maximise the guaranteed profit of a bettor who buys at the ask and sells at the bid.

    The bettor's own LP in ``(u, v)``, independent of the distance LP of
    :func:`quote_distance`; the two values agree by strong duality. The returned stakes are
    ``u - v`` (buying and selling the same contract never helps when ``bid ≤ ask``).
    """
    W = check_matrix(W)
    k, m = W.shape
    quotes = as_quotes(quotes, m)
    if stake_norm not in STAKE_NORMS:
        raise ValueError(f"stake_norm must be one of {STAKE_NORMS}")
    lo, hi = quotes.lower, quotes.upper
    if stake_norm == "l2":
        proj, x = box_gap(W, lo, hi)
        dist = float(np.linalg.norm(x))
        weights = proj.dense_weights(W)
        stakes = x / dist if dist > tol else np.zeros(m)
        stakes = np.where(np.isnan(trade_prices(quotes, stakes)), 0.0, stakes)  # rounding dust
        return quote_book(W, quotes, stakes, "l2", weights, tol)
    # variables [u (m), v (m), t]: max t s.t. t ≤ (W - ask) u + (bid - W) v and the stake norm
    worlds = np.hstack([hi - W, W - lo, np.ones((k, 1))])
    cap = None if stake_norm == "l1" else 1.0
    buy = [(0.0, 0.0 if np.isnan(a) else cap) for a in quotes.ask]
    sell = [(0.0, 0.0 if np.isnan(b) else cap) for b in quotes.bid]
    a_ub, b_ub = worlds, np.zeros(k)
    if stake_norm == "l1":
        a_ub = np.vstack([worlds, np.append(np.ones(2 * m), 0.0)])
        b_ub = np.append(b_ub, 1.0)
    c = np.zeros(2 * m + 1)
    c[-1] = -1.0
    res = solve_lp(c, A_ub=a_ub, b_ub=b_ub, bounds=[*buy, *sell, (None, None)])
    if not res.success:
        raise RuntimeError(f"Dutch-book LP failed: {res.message}")
    weights = np.clip(-res.ineqlin.marginals[:k], 0.0, None)
    weights = weights / weights.sum() if weights.sum() > 0 else np.full(k, 1.0 / k)
    return quote_book(W, quotes, res.x[:m] - res.x[m : 2 * m], stake_norm, weights, tol)


def trade_prices(quotes: Quotes, stakes: np.ndarray) -> np.ndarray:
    """Ask where the stake is positive, bid where it is negative, ``nan`` elsewhere."""
    return np.where(stakes > 0, quotes.ask, np.where(stakes < 0, quotes.bid, np.nan))


def quote_payoffs(W: np.ndarray, quotes: Quotes, stakes: np.ndarray) -> np.ndarray:
    """Net payoff of signed ``stakes`` in every row of ``W``, bought at ask and sold at bid."""
    on = np.flatnonzero(stakes)
    prices = trade_prices(quotes, stakes)
    return np.asarray((W[:, on] - prices[on]) @ stakes[on])


def quote_book(
    W: np.ndarray,
    quotes: Quotes,
    stakes: np.ndarray,
    stake_norm: str,
    weights: np.ndarray,
    tol: float = DEFAULT_TOL,
) -> DutchBook:
    """Record of a book with its payoffs; zero stakes when nothing above ``tol`` is certain."""
    k, m = W.shape
    stakes = np.where(np.abs(stakes) < 1e-12, 0.0, stakes)
    payoffs = quote_payoffs(W, quotes, stakes)
    profit = float(payoffs.min())
    if profit <= tol:
        none = np.zeros(m)
        return DutchBook(none, np.zeros(k), 0.0, stake_norm, weights, True, none + np.nan)
    prices = trade_prices(quotes, stakes)
    return DutchBook(stakes, payoffs, profit, stake_norm, weights, False, prices)


def measure_range(
    W: np.ndarray, lower: np.ndarray, upper: np.ndarray, target: np.ndarray
) -> tuple[tuple[float, np.ndarray], tuple[float, np.ndarray]]:
    """Smallest and largest ``target·λ`` over measures with ``lower ≤ Wᵀλ ≤ upper``."""
    k = W.shape[0]
    out = []
    for sign in (1.0, -1.0):
        res = solve_lp(
            sign * target,
            A_ub=np.vstack([W.T, -W.T]),
            b_ub=np.concatenate([upper, -lower]),
            A_eq=np.ones((1, k)),
            b_eq=[1.0],
            bounds=[(0, None)] * k,
        )
        if res.status == INFEASIBLE:
            raise IncoherentForecastsError(quote_distance(W, Quotes(lower, upper)).value)
        if not res.success:
            raise RuntimeError(f"extension LP failed: {res.message}")
        out.append((float(sign * res.fun), np.clip(res.x, 0.0, None)))
    return out[0], out[1]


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
    space : WorldSpace
    """

    bid: np.ndarray
    ask: np.ndarray
    quoted: Quotes
    widening: float
    space: WorldSpace


def coherent_quotes(
    formulas: Sequence[Formula | str],
    quotes: Quotes | Sequence[QuoteLike],
    given: Sequence[Formula | str] | Formula | str | None = None,
    widen: bool = False,
    atoms: Sequence[str] | None = None,
    tol: float = DEFAULT_TOL,
) -> CoherentQuotes:
    """Tightest coherent bid and ask for every formula (natural extension, two LPs each).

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
    space = world_space(fs, atoms, given)
    qs = as_quotes(quotes, len(fs))
    dist = quote_distance(space.W, qs).value
    if dist > tol and not widen:
        raise IncoherentForecastsError(dist)
    widening = dist if dist > tol else 0.0
    # at exactly the minimal widening the feasible set has no interior: leave solver tolerance
    room = max(dist, 0.0) + (1e-9 if dist > 0 else 0.0)
    lo, hi = np.maximum(qs.lower - room, 0.0), np.minimum(qs.upper + room, 1.0)
    ends = [measure_range(space.W, lo, hi, space.W[:, j]) for j in range(len(fs))]
    bid = np.array([max(low[0], 0.0) for low, _ in ends])
    ask = np.array([min(high[0], 1.0) for _, high in ends])
    return CoherentQuotes(bid, np.maximum(bid, ask), qs, widening, space)
