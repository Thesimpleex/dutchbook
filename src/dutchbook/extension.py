"""Coherent extension bounds (de Finetti's fundamental theorem of prevision).

Given coherent forecasts ``q`` for formulas ``φ_1, ..., φ_m`` and a further formula ``ψ``,
the set of values ``P(ψ)`` that keep the enlarged system coherent is a closed interval

    [ min_λ tᵀλ , max_λ tᵀλ ],   λ ∈ Δ,  Wᵀλ = q,

with ``t`` the truth vector of ``ψ`` over the worlds. Both ends are linear programs. Quotes
with a spread replace ``Wᵀλ = q`` by ``bid ≤ Wᵀλ ≤ ask``; background knowledge removes worlds.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from dutchbook._lp import INFEASIBLE, solve_lp
from dutchbook.audit import ENUMERATION_ATOMS
from dutchbook.coherence import DEFAULT_TOL, check_forecasts, coherence_distance
from dutchbook.logic import (
    Formula,
    WorldSpace,
    as_formula,
    as_knowledge,
    collect_atoms,
    world_space,
)
from dutchbook.quotes import (
    IncoherentForecastsError,
    QuoteLike,
    Quotes,
    as_quotes,
    measure_range,
    quote_distance,
)
from dutchbook.tighten import extreme_values

__all__ = ["ExtensionBounds", "IncoherentForecastsError", "extension_bounds"]


@dataclass(frozen=True)
class ExtensionBounds:
    """Interval of coherent probabilities for a new formula.

    ``lower_measure`` and ``upper_measure`` are probability measures over the worlds of
    ``space`` that attain the two ends. ``space`` holds every distinct world up to 16 basic
    events, and only the generated ones beyond.
    """

    lower: float
    upper: float
    lower_measure: np.ndarray
    upper_measure: np.ndarray
    space: WorldSpace

    @property
    def width(self) -> float:
        return self.upper - self.lower


def extension_bounds(
    formulas: Sequence[Formula | str],
    forecasts: Sequence[float] | np.ndarray | None,
    target: Formula | str,
    tol: float = DEFAULT_TOL,
    given: Sequence[Formula | str] | Formula | str | None = None,
    quotes: Quotes | Sequence[QuoteLike] | None = None,
) -> ExtensionBounds:
    """Interval of probabilities for ``target`` consistent with coherent ``forecasts``.

    ``given`` lists background knowledge (formulas that hold in every world). With ``quotes``
    (and ``forecasts=None``) the forecasts are bid/ask pairs instead of single numbers.

    Raises
    ------
    IncoherentForecastsError
        If ``forecasts`` lie further than ``tol`` from the coherent polytope.
    """
    fs = [as_formula(f) for f in formulas]
    psi = as_formula(target)
    known = as_knowledge(given)
    m = len(fs)
    if len(collect_atoms([*fs, psi, *known])) > ENUMERATION_ATOMS:
        return _generated_bounds(fs, psi, _box(forecasts, quotes, m), known, tol)
    space = world_space([*fs, psi], given=known)
    W = space.W[:, :m]
    t = space.W[:, m]
    if quotes is not None:
        if forecasts is not None:
            raise ValueError("pass either forecasts or quotes, not both")
        box = as_quotes(quotes, m)
        if not box.point:
            return _quote_bounds(space, W, t, box, tol)
        forecasts = box.bid
    if forecasts is None:
        raise ValueError("pass forecasts or quotes")
    q = check_forecasts(forecasts, m)
    dist = coherence_distance(W, q, "linf").value
    if dist > tol:
        raise IncoherentForecastsError(dist)
    from scipy import sparse

    k = W.shape[0]
    Wt = sparse.csr_matrix(W.T)
    ones = sparse.csr_matrix(np.ones((1, k)))
    out = []
    for sign in (1.0, -1.0):
        res = solve_lp(
            sign * t,
            A_eq=sparse.vstack([Wt, ones], format="csr"),
            b_eq=np.concatenate([q, [1.0]]),
            bounds=[(0, None)] * k,
        )
        if res.status == INFEASIBLE and dist > 0.0:
            band = 2.0 * dist + 1e-12
            res = solve_lp(
                sign * t,
                A_ub=sparse.vstack([Wt, -Wt], format="csr"),
                b_ub=np.concatenate([q + band, -(q - band)]),
                A_eq=ones,
                b_eq=[1.0],
                bounds=[(0, None)] * k,
            )
        if not res.success:
            raise RuntimeError(f"extension LP failed: {res.message}")
        out.append((float(sign * res.fun), np.clip(res.x, 0.0, None)))
    (lo, lam_lo), (hi, lam_hi) = out[0], out[1]
    return ExtensionBounds(max(lo, 0.0), min(hi, 1.0), lam_lo, lam_hi, space)


def _box(
    forecasts: Sequence[float] | np.ndarray | None,
    quotes: Quotes | Sequence[QuoteLike] | None,
    m: int,
) -> Quotes:
    if (forecasts is None) == (quotes is None):
        raise ValueError("pass either forecasts or quotes")
    if quotes is not None:
        return as_quotes(quotes, m)
    q = check_forecasts(forecasts if forecasts is not None else [], m)
    return Quotes(q, q)


def _generated_bounds(
    fs: Sequence[Formula], psi: Formula, box: Quotes, known: Sequence[Formula], tol: float
) -> ExtensionBounds:
    """The target as one more formula with the empty quote 0 to 1, with generated worlds."""
    quotes = Quotes(np.append(box.bid, 0.0), np.append(box.ask, 1.0))
    x = extreme_values([*fs, psi], quotes, [len(fs)], known, tol=tol)
    lower, upper = max(float(x.lower[0]), 0.0), min(float(x.upper[0]), 1.0)
    return ExtensionBounds(lower, upper, x.lower_measures[0], x.upper_measures[0], x.space)


def _quote_bounds(
    space: WorldSpace, W: np.ndarray, t: np.ndarray, box: Quotes, tol: float
) -> ExtensionBounds:
    dist = quote_distance(W, box).value
    if dist > tol:
        raise IncoherentForecastsError(dist)
    band = 2.0 * dist + 1e-12 if dist > 0 else 0.0
    (lo, lam_lo), (hi, lam_hi) = measure_range(W, box.lower - band, box.upper + band, t)
    return ExtensionBounds(max(lo, 0.0), min(hi, 1.0), lam_lo, lam_hi, space)
