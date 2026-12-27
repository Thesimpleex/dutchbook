"""Many small coherence problems over the same worlds, solved as one block-diagonal LP.

A linear program costs about a millisecond of set-up and a few microseconds of pivoting when
it has a handful of worlds. Stacking independent problems on a diagonal shares the set-up:
the sum of the objectives is minimised exactly when every block is, so the values are those of
separate solves.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from dutchbook._lp import solve_lp

MAX_NONZEROS = 200_000
"""Size limit of one stacked LP; larger batches are split."""


def box_distances(
    W: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    norm: Literal["linf", "l1"] = "linf",
) -> tuple[np.ndarray, np.ndarray]:
    """Distance from the coherent polytope to each box ``[lower[i], upper[i]]``.

    Parameters
    ----------
    W
        Truth matrix (worlds x formulas) shared by all problems.
    lower, upper
        Arrays of shape ``(problems, formulas)``. A point forecast has ``lower = upper``; a
        formula is left out of a problem with ``lower = 0`` and ``upper = 1``.

    Returns
    -------
    values : ndarray, shape (problems,)
        Guaranteed profit of the best book against each problem.
    stakes : ndarray, shape (problems, formulas)
        Optimal multipliers of the bounds, i.e. signed stakes of an optimal book (all zero up
        to rounding for a coherent problem).
    """
    if norm not in ("linf", "l1"):
        raise ValueError("norm must be 'linf' or 'l1'")
    lower, upper = np.atleast_2d(lower), np.atleast_2d(upper)
    n, m = lower.shape
    size = 2 * (np.count_nonzero(W) + m) + W.shape[0]
    chunk = max(1, MAX_NONZEROS // int(size))
    values, stakes = np.empty(n), np.empty((n, m))
    for i in range(0, n, chunk):
        part = slice(i, i + chunk)
        values[part], stakes[part] = _solve_blocks(W, lower[part], upper[part], norm)
    return values, stakes


def _solve_blocks(
    W: np.ndarray, lower: np.ndarray, upper: np.ndarray, norm: str
) -> tuple[np.ndarray, np.ndarray]:
    from scipy import sparse

    k, m = W.shape
    n = lower.shape[0]
    width = 1 if norm == "linf" else m
    slack = np.ones((m, 1)) if norm == "linf" else np.eye(m)
    block = np.vstack([np.hstack([W.T, -slack]), np.hstack([-W.T, -slack])])
    total = np.concatenate([np.ones(k), np.zeros(width)])[None, :]
    eye = sparse.identity(n)
    res = solve_lp(
        np.tile(np.concatenate([np.zeros(k), np.ones(width)]), n),
        A_ub=sparse.kron(eye, sparse.csr_matrix(block), format="csr"),
        b_ub=np.hstack([upper, -lower]).ravel(),
        A_eq=sparse.kron(eye, sparse.csr_matrix(total), format="csr"),
        b_eq=np.ones(n),
        bounds=(0, None),
    )
    if not res.success:
        raise RuntimeError(f"stacked distance LP failed: {res.message}")
    excess = res.x.reshape(n, k + width)[:, k:].sum(axis=1)
    duals = -res.ineqlin.marginals.reshape(n, 2 * m)
    return excess, duals[:, :m] - duals[:, m:]
