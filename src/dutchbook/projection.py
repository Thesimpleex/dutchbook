"""Bregman projections onto the coherent polytope.

The coherent polytope is ``C = conv{v_w}`` where ``v_w`` is the 0/1 vector of truth values
of the formulas in world ``w``. Both projections only need a *linear minimisation
oracle*: given a direction ``g`` return a vertex minimising ``<g, v>``. With enumerated
worlds the oracle is a matrix-vector product; ``dutchbook.oracle`` provides a MILP
oracle for formula sets whose worlds cannot be enumerated.

* :func:`euclidean_projection` minimises ``‖p - q‖²`` (the Brier divergence) with Wolfe's
  min-norm-point algorithm (Wolfe 1976), which terminates finitely and stops on the
  Frank-Wolfe duality gap.
* :func:`kl_projection` minimises ``Σ_j KL(p_j ‖ q_j)`` (the log-score divergence) with
  away-step Frank-Wolfe and exact line search, again stopping on the duality gap.

The Euclidean projection accepts positive ``weights`` (one per forecast, for example the
confidence in it) and then minimises ``Σ_j w_j (p_j - q_j)²``: forecasts with a large weight
move less.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Protocol

import numpy as np

from dutchbook.logic import pattern_keys

__all__ = [
    "EnumeratedVertices",
    "Projection",
    "VertexOracle",
    "euclidean_projection",
    "kl_divergence",
    "kl_projection",
]


class VertexOracle(Protocol):
    """Linear minimisation oracle: a vertex of the polytope minimising ``<direction, v>``.

    An oracle that cannot promise an exact minimiser offers a method ``minimum`` that returns
    the vertex, anything, and a lower bound of ``<direction, v>``; the gaps below account for it.
    """

    def __call__(self, direction: np.ndarray) -> np.ndarray: ...


class EnumeratedVertices:
    """Oracle over explicitly enumerated vertices (rows of ``W``)."""

    def __init__(self, W: np.ndarray) -> None:
        self.W = np.asarray(W, dtype=float)

    def __call__(self, direction: np.ndarray) -> np.ndarray:
        return self.W[int(np.argmin(self.W @ direction))]


@dataclass(frozen=True)
class Projection:
    """Result of a Bregman projection.

    Attributes
    ----------
    point : ndarray
        The projected forecast ``p``, a convex combination of ``vertices``.
    q : ndarray
        The forecast actually projected (for the KL projection ``q`` is clipped to
        ``[eps, 1 - eps]``).
    vertices, weights : ndarray
        Active vertices (worlds) and the convex weights realising ``point``.
    gap : float
        Frank-Wolfe duality gap at ``point``. It bounds the suboptimality of the
        divergence and the amount by which the per-world dominance margin can fall below
        the divergence (see :mod:`dutchbook.dominance`).
    iterations : int
        Number of oracle calls.
    objective_weights : ndarray or None
        Weights of the forecasts in the divergence (``None``: all one).
    """

    point: np.ndarray
    q: np.ndarray
    vertices: np.ndarray
    weights: np.ndarray
    gap: float
    iterations: int
    objective_weights: np.ndarray | None = None

    def dense_weights(self, W: np.ndarray) -> np.ndarray:
        """Weights over all rows of ``W`` (rows not in the active set get zero)."""
        W = np.asarray(W, dtype=float)
        keys = pattern_keys(W)
        order = np.argsort(keys, kind="stable")
        sorted_keys = keys[order]
        out = np.zeros(W.shape[0])
        for v, w in zip(self.vertices, self.weights, strict=True):
            key = pattern_keys(v[None, :])[0]
            pos = int(np.searchsorted(sorted_keys, key))
            if pos < len(keys) and sorted_keys[pos] == key:
                out[order[pos]] += w
        return out


def _as_oracle(source: np.ndarray | VertexOracle) -> VertexOracle:
    if callable(source):
        return source
    return EnumeratedVertices(np.asarray(source, dtype=float))


def _reply(oracle: VertexOracle, direction: np.ndarray) -> tuple[np.ndarray, float]:
    """Vertex for a direction, and how far its value may lie above the true minimum."""
    minimum = getattr(oracle, "minimum", None)
    if minimum is None:
        return np.asarray(oracle(direction), dtype=float), 0.0
    vertex, _, bound = minimum(direction)
    return vertex, max(float(direction @ vertex) - bound, 0.0)


def _check_q(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    if q.ndim != 1 or q.size == 0:
        raise ValueError("q must be a non-empty 1-D vector")
    if not np.isfinite(q).all() or (q < 0).any() or (q > 1).any():
        raise ValueError("forecasts must be finite and lie in [0, 1]")
    return q


def check_weights(weights: Sequence[float] | np.ndarray | None, m: int) -> np.ndarray | None:
    """Validate weights: finite, positive, one per forecast. ``None`` means all equal to one."""
    if weights is None:
        return None
    w = np.asarray(weights, dtype=float)
    if w.shape != (m,):
        raise ValueError(f"expected {m} weights, got shape {w.shape}")
    if not np.isfinite(w).all() or (w <= 0).any():
        raise ValueError("weights must be finite and positive")
    return None if (w == 1.0).all() else w


def _affine_minimiser(A: np.ndarray) -> np.ndarray:
    """Barycentric weights of the minimum-norm point of ``aff(rows of A)``.

    Solves the bordered system ``[G 1; 1ᵀ 0] [μ; ν] = [0; 1]`` with ``G = A Aᵀ``; it is
    non-singular exactly when the rows of ``A`` are affinely independent.
    """
    s = A.shape[0]
    kkt = np.zeros((s + 1, s + 1))
    kkt[:s, :s] = A @ A.T
    kkt[:s, s] = 1.0
    kkt[s, :s] = 1.0
    rhs = np.zeros(s + 1)
    rhs[s] = 1.0
    try:
        sol = np.linalg.solve(kkt, rhs)
    except np.linalg.LinAlgError:
        sol = np.linalg.lstsq(kkt, rhs, rcond=None)[0]
    return sol[:s]


def euclidean_projection(
    source: np.ndarray | VertexOracle,
    q: np.ndarray,
    tol: float = 1e-12,
    max_iter: int | None = None,
    weights: Sequence[float] | np.ndarray | None = None,
) -> Projection:
    """Euclidean projection of ``q`` onto ``conv`` of the vertices (Wolfe 1976).

    Computes the minimum-norm point of ``C - q`` by Wolfe's algorithm: a *major cycle*
    adds the vertex returned by the oracle, *minor cycles* move to the minimum-norm point
    of the affine hull of the current corral, dropping vertices whose weight hits zero.
    It stops when the Frank-Wolfe gap of ``f(p) = ‖p - q‖²``, namely
    ``2 (‖x‖² - min_v <x, v - q>)``, is at most ``tol``.

    Parameters
    ----------
    source
        Vertex matrix ``(k, m)`` or a :class:`VertexOracle`.
    q
        Forecast vector in ``[0, 1]^m``.
    tol
        Gap tolerance (absolute, in squared-Euclidean units); ``f(p) - f* ≤ gap``.
    weights
        Positive weights ``w`` for the objective ``Σ_j w_j (p_j - q_j)²``; the gap then
        refers to the weighted objective (``tol`` to weights scaled to a maximum of one).
    """
    q = _check_q(q)
    oracle = _as_oracle(source)
    m = q.size
    limit = max_iter if max_iter is not None else 200 * (m + 10)

    w = check_weights(weights, m)
    if w is None:

        def shifted(x: np.ndarray) -> tuple[np.ndarray, float]:
            v, slack = _reply(oracle, x)
            return v - q, slack

        A, lam, gap, it = _min_norm_point(shifted, -q, tol, limit)
        x = lam @ A
        return Projection(np.clip(q + x, 0.0, 1.0), q, A + q, lam, max(gap, 0.0), it)
    # scaled coordinates x_j = sqrt(w_j) (p_j - q_j); weights are normalised to at most one
    top = float(w.max())
    root = np.sqrt(w / top)
    tol = tol * max(float(w.min()) / top, 1e-3)  # light coordinates must converge as well

    def weighted(x: np.ndarray) -> tuple[np.ndarray, float]:
        v, slack = _reply(oracle, root * x)
        return root * (v - q), slack

    A, lam, gap, it = _min_norm_point(weighted, -q, tol, limit)
    vertices = np.rint(A / root + q)
    point = np.clip(lam @ vertices, 0.0, 1.0)
    return Projection(point, q, vertices, lam, max(gap, 0.0) * top, it, w)


def _min_norm_point(
    lmo: Callable[[np.ndarray], tuple[np.ndarray, float]],
    start: np.ndarray,
    tol: float,
    limit: int,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Wolfe's algorithm for the minimum-norm point of a polytope.

    ``lmo(x)`` returns a vertex minimising ``<x, v>`` and the possible error of that minimum; the
    first one is taken in direction ``start``. Returns the corral (rows), its convex weights,
    the gap (which includes the error of the last call) and the oracle calls.
    """
    A = lmo(start)[0][None, :]
    lam = np.ones(1)
    gap = np.inf
    it = 1
    while it <= limit:
        x = lam @ A
        p, slack = lmo(x)
        it += 1
        found = 2.0 * float(x @ x - x @ p)
        gap = found + 2.0 * slack
        if found <= tol:
            break
        if (np.abs(A - p).max(axis=1) == 0.0).any():
            break
        A = np.vstack([A, p])
        lam = np.append(lam, 0.0)
        while True:
            mu = _affine_minimiser(A)
            if (mu > 1e-14).all():
                lam = mu / mu.sum()
                break
            below = mu <= 1e-14
            denom = lam[below] - mu[below]
            ratio = np.divide(lam[below], denom, out=np.zeros(denom.shape), where=denom > 0)
            theta = float(ratio.min())
            lam = lam + theta * (mu - lam)
            keep = lam > 1e-14
            if keep.all():
                keep[int(np.argmin(lam))] = False
            A, lam = A[keep], lam[keep]
            lam = lam / lam.sum()
            if A.shape[0] == 1:
                break
    return A, lam, gap, it


def box_gap(
    source: np.ndarray | VertexOracle,
    lower: np.ndarray,
    upper: np.ndarray,
    tol: float = 1e-12,
    max_iter: int | None = None,
) -> tuple[Projection, np.ndarray]:
    """Closest pair of points of the polytope and the box ``[lower, upper]`` (Euclidean).

    Wolfe's algorithm on the difference of the two sets. Returns the projection record of
    the polytope point ``p`` (its ``q`` is the box point) and the difference ``p - y``. The
    difference is unique, the pair itself need not be.
    """
    oracle = _as_oracle(source)
    m = lower.size
    seen: dict[bytes, tuple[np.ndarray, np.ndarray]] = {}

    def lmo(x: np.ndarray) -> tuple[np.ndarray, float]:
        v, slack = _reply(oracle, x)
        y = np.where(x > 0, upper, lower)
        d = v - y
        seen[d.tobytes()] = (v, y)
        return d, slack

    limit = max_iter if max_iter is not None else 200 * (m + 10)
    A, lam, gap, it = _min_norm_point(lmo, -(lower + upper) / 2.0, tol, limit)
    pairs = [seen[row.tobytes()] for row in A]
    vertices = np.array([v for v, _ in pairs])
    box_point = np.clip(lam @ np.array([y for _, y in pairs]), lower, upper)
    proj = Projection(lam @ vertices, box_point, vertices, lam, max(gap, 0.0), it)
    return proj, lam @ A


def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """``Σ_j KL(Bernoulli(p_j) ‖ Bernoulli(q_j))`` (the log-score Bregman divergence)."""
    from scipy.special import rel_entr

    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    q = np.asarray(q, dtype=float)
    return float(np.sum(rel_entr(p, q) + rel_entr(1.0 - p, 1.0 - q)))


def _kl_grad(p: np.ndarray, q: np.ndarray, free: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-15, 1.0 - 1e-15)
    g = np.zeros_like(p)
    g[free] = np.log(pc[free] * (1.0 - q[free]) / ((1.0 - pc[free]) * q[free]))
    return g


def _slope(p: np.ndarray, d: np.ndarray, q: np.ndarray, free: np.ndarray, t: float) -> float:
    """Directional derivative of the KL objective at ``p + t d`` along ``d``."""
    return float(_kl_grad(p + t * d, q, free) @ d)


def _line_search(deriv: Callable[[float], float], gamma_max: float) -> float:
    """Minimiser of a convex 1-D function on ``[0, gamma_max]`` from its derivative."""
    from scipy.optimize import brentq

    if deriv(0.0) >= 0.0:
        return 0.0
    if deriv(gamma_max) <= 0.0:
        return gamma_max
    return float(brentq(deriv, 0.0, gamma_max, xtol=1e-16, rtol=1e-14, maxiter=200))


def kl_projection(
    source: np.ndarray | VertexOracle,
    q: np.ndarray,
    eps: float = 1e-6,
    tol: float = 1e-10,
    max_iter: int = 100_000,
) -> Projection:
    """KL projection ``argmin_{p ∈ C} Σ_j KL(p_j ‖ q_j)`` by away-step Frank-Wolfe.

    ``q`` is clipped to ``[eps, 1 - eps]`` so that the log score is finite in every world;
    the clipped vector is returned in :attr:`Projection.q`. The method starts at the
    barycentre of the extreme vertices along every coordinate (interior in each varying
    coordinate, where the KL gradient is finite) and uses exact line search on the
    monotone directional derivative. It stops when the Frank-Wolfe gap
    ``<∇f(p), p - s>`` (an upper bound on ``f(p) - f*``) is at most ``tol``.
    """
    q = np.clip(_check_q(q), eps, 1.0 - eps)
    oracle = _as_oracle(source)
    m = q.size
    eye = np.eye(m)
    lows = np.array([oracle(eye[j]) for j in range(m)])
    highs = np.array([oracle(-eye[j]) for j in range(m)])
    free = lows[np.arange(m), np.arange(m)] != highs[np.arange(m), np.arange(m)]
    seeds = np.unique(np.vstack([lows, highs]), axis=0)
    V = seeds
    lam = np.full(V.shape[0], 1.0 / V.shape[0])
    p = lam @ V
    gap = np.inf
    it = 0
    for _ in range(max_iter):
        it += 1
        g = _kl_grad(p, q, free)
        s, slack = _reply(oracle, g)
        gap_fw = float(g @ (p - s))
        gap = gap_fw + slack
        if gap_fw <= tol:
            break
        scores = V @ g
        ia = int(np.argmax(np.where(lam > 0, scores, -np.inf)))
        gap_away = float(scores[ia] - g @ p)
        if gap_fw >= gap_away:
            d, gamma_max, away = s - p, 1.0, False
        else:
            d, gamma_max, away = p - V[ia], lam[ia] / (1.0 - lam[ia]), True
        slope = partial(_slope, p, d, q, free)
        gamma = _line_search(slope, gamma_max)
        if gamma <= 0.0:
            break
        if away:
            lam = lam * (1.0 + gamma)
            lam[ia] -= gamma
            if lam[ia] <= 1e-14:
                V, lam = np.delete(V, ia, axis=0), np.delete(lam, ia)
        else:
            lam = lam * (1.0 - gamma)
            hit = np.where((s == V).all(axis=1))[0]
            if hit.size:
                lam[hit[0]] += gamma
            else:
                V, lam = np.vstack([V, s]), np.append(lam, gamma)
        lam = lam / lam.sum()
        p = lam @ V
    return Projection(np.clip(p, 0.0, 1.0), q, V, lam, max(gap, 0.0), it)
