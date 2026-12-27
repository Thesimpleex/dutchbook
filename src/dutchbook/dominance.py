"""Accuracy-dominance certificates (Joyce 1998; Predd et al. 2009).

Let ``D`` be the Bregman divergence of an additive strictly proper scoring rule and
``p*`` the projection of ``q`` onto the convex coherent set ``C`` that minimises
``D(p, q)`` over ``p ∈ C``. The generalised Pythagorean inequality says that for every
``v ∈ C``, in particular every world ``v_w``,

    D(v, q) ≥ D(v, p*) + D(p*, q).

Since ``D(v_w, y)`` is the score ``S(y, w)`` of forecast ``y`` in world ``w``, this reads

    S(q, w) - S(p*, w) ≥ D(p*, q)    for every world w,

so the projected vector strictly improves the score in *every* world whenever ``q`` is
incoherent. The statement concerns the whole forecast vector, not any sub-block of it.

Positive weights ``w_j`` on the forecasts keep the argument intact: ``Σ_j w_j (y_j - ω_j)²`` is
again an additive strictly proper score with divergence ``Σ_j w_j (p_j - q_j)²``. The guarantee
then holds for that *weighted* score and not, in general, for the unweighted one. With
background knowledge the worlds are the admissible ones, so nothing is claimed about a world
that the knowledge excludes.

With an approximate minimiser ``p`` the three-point identity gives the exact margin
``S(q, w) - S(p, w) - D(p, q) = <∇_p D(p, q), v_w - p>``, which is at least ``-gap`` for the
Frank-Wolfe gap of ``p``; the certificate therefore tests ``margin ≥ -gap - tol``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from dutchbook.projection import check_weights, kl_divergence

Scoring = Literal["brier", "log"]
WEIGHTS_NEED_BRIER = "weights are supported for the Brier score only, not for the log score"


def brier_scores(W: np.ndarray, q: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """``Σ_j w_j (q_j - W_wj)²`` for every world ``w`` (sum, not mean, over formulas)."""
    terms = (np.asarray(W, dtype=float) - np.asarray(q, dtype=float)) ** 2
    return np.asarray((terms if weights is None else terms * weights).sum(axis=1))


def log_scores(W: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Log loss ``-Σ_j [W_wj log q_j + (1 - W_wj) log(1 - q_j)]`` for every world."""
    from scipy.special import xlog1py, xlogy

    W = np.asarray(W, dtype=float)
    q = np.asarray(q, dtype=float)
    return np.asarray(-(xlogy(W, q) + xlog1py(1.0 - W, -q)).sum(axis=1))


@dataclass(frozen=True)
class DominanceCertificate:
    """Per-world accuracy comparison of a forecast ``q`` and its projection ``p``.

    Attributes
    ----------
    scoring : str
        ``"brier"`` (sum of squared errors) or ``"log"`` (log loss).
    divergence : float
        ``D(p, q)``: ``‖p - q‖²`` for Brier (``Σ_j w_j (p_j - q_j)²`` with weights),
        ``Σ_j KL(p_j ‖ q_j)`` for log.
    score_before, score_after : ndarray
        Score of ``q`` and ``p`` in every distinct world.
    improvement : ndarray
        ``score_before - score_after`` per world.
    margin : ndarray
        ``improvement - divergence``; non-negative at the exact projection.
    gap : float
        Frank-Wolfe duality gap of ``p``.
    holds : bool
        ``min(margin) ≥ -gap - tol``: the generalised Pythagorean inequality holds.
    weights : ndarray or None
        Weights of the forecasts in every score above (``None``: all one). When present, the
        guarantee concerns the weighted score only.
    """

    scoring: str
    divergence: float
    score_before: np.ndarray
    score_after: np.ndarray
    improvement: np.ndarray
    margin: np.ndarray
    gap: float
    holds: bool
    weights: np.ndarray | None = None

    @property
    def min_improvement(self) -> float:
        return float(self.improvement.min())

    @property
    def strictly_dominates(self) -> bool:
        """Every world strictly prefers ``p`` to ``q``."""
        return self.min_improvement > 0.0


def dominance_certificate(
    W: np.ndarray,
    q: np.ndarray,
    p: np.ndarray,
    scoring: Scoring = "brier",
    gap: float = 0.0,
    tol: float = 1e-9,
    weights: Sequence[float] | np.ndarray | None = None,
) -> DominanceCertificate:
    """Check ``S(q, w) - S(p, w) ≥ D(p, q)`` in every world ``w`` (rows of ``W``).

    For ``scoring="log"`` pass the clipped ``q`` returned by the projection, since the
    log score of an exact 0 or 1 is infinite. With ``weights`` (Brier only) all scores and the
    divergence are weighted sums over the forecasts.
    """
    W = np.asarray(W, dtype=float)
    q = np.asarray(q, dtype=float)
    p = np.asarray(p, dtype=float)
    w = check_weights(weights, q.size)
    if scoring == "brier":
        before, after = brier_scores(W, q, w), brier_scores(W, p, w)
        sq = (p - q) ** 2
        divergence = float(np.sum(sq if w is None else w * sq))
    elif scoring == "log":
        if w is not None:
            raise ValueError(WEIGHTS_NEED_BRIER)
        before, after = log_scores(W, q), log_scores(W, p)
        divergence = kl_divergence(p, q)
    else:
        raise ValueError("scoring must be 'brier' or 'log'")
    improvement = before - after
    margin = improvement - divergence
    return DominanceCertificate(
        scoring=scoring,
        divergence=divergence,
        score_before=before,
        score_after=after,
        improvement=improvement,
        margin=margin,
        gap=float(gap),
        holds=bool(margin.min() >= -gap - tol),
        weights=w,
    )
