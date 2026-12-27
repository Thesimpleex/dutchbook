"""Reference solvers that share no code with the package."""

from __future__ import annotations

import itertools
import re
from collections.abc import Callable

import numpy as np
from scipy.optimize import linprog


def truth_table(
    n_atoms: int,
    formulas: list[Callable[..., bool]],
    given: list[Callable[..., bool]] | None = None,
) -> np.ndarray:
    """Truth matrix from plain Python predicates, one distinct row per admissible world."""
    rows = {
        tuple(float(f(*world)) for f in formulas)
        for world in itertools.product([True, False], repeat=n_atoms)
        if all(g(*world) for g in given or [])
    }
    return np.array(sorted(rows))


def predicate(formula: str, atoms: list[str]) -> Callable[..., bool]:
    """A formula of :func:`random_formulas` as a plain Python function of its atoms."""
    text = re.sub(r"~(\w+)", r"(not \1)", formula).replace("<->", "==").replace("->", "<=")
    return eval(f"lambda {', '.join(atoms)}: bool({text})")


def lp_by_vertices(c: np.ndarray, A: np.ndarray, b: np.ndarray, E: np.ndarray, e: np.ndarray):
    """``min c·x`` s.t. ``A x <= b, E x = e`` by enumerating every basic solution.

    Only for a handful of variables. Returns ``None`` when no basic solution is feasible.
    """
    n, free = c.size, c.size - E.shape[0]
    best = None
    for active in itertools.combinations(range(A.shape[0]), free):
        M = np.vstack([E, A[list(active)]])
        if abs(np.linalg.det(M)) < 1e-10:
            continue
        x = np.linalg.solve(M, np.concatenate([e, b[list(active)]]))
        if (A @ x <= b + 1e-9).all():
            value = float(c @ x)
            best = value if best is None else min(best, value)
    assert n >= 1
    return best


def box_distance_by_vertices(W: np.ndarray, bid: np.ndarray, ask: np.ndarray) -> float:
    """``min_{p in C} max_j max(bid_j - p_j, p_j - ask_j, 0)`` without an LP solver."""
    k, m = W.shape
    # variables [lambda (k), t]
    A = np.vstack(
        [
            np.hstack([W.T, -np.ones((m, 1))]),
            np.hstack([-W.T, -np.ones((m, 1))]),
            -np.eye(k + 1),
        ]
    )
    b = np.concatenate([ask, -bid, np.zeros(k + 1)])
    value = lp_by_vertices(np.eye(k + 1)[k], A, b, np.append(np.ones(k), 0.0)[None, :], np.ones(1))
    assert value is not None
    return value


def box_distance_by_lp(W: np.ndarray, bid: np.ndarray, ask: np.ndarray) -> float:
    """The same distance from a separately written linear program, for more worlds."""
    k, m = W.shape
    ones = np.ones((m, 1))
    res = linprog(
        [0.0] * k + [1.0],
        A_ub=np.block([[W.T, -ones], [-W.T, -ones]]),
        b_ub=[*ask, *(-bid)],
        A_eq=[[1.0] * k + [0.0]],
        b_eq=[1.0],
    )
    assert res.status == 0
    return float(res.fun)


def range_by_vertices(W: np.ndarray, bid: np.ndarray, ask: np.ndarray, target: np.ndarray):
    """Smallest and largest ``target·lambda`` over measures whose forecasts lie in the box."""
    k = W.shape[0]
    A = np.vstack([W.T, -W.T, -np.eye(k)])
    b = np.concatenate([ask, -bid, np.zeros(k)])
    E, e = np.ones((1, k)), np.ones(1)
    low = lp_by_vertices(target, A, b, E, e)
    high = lp_by_vertices(-target, A, b, E, e)
    return None if low is None else (low, -high)


def exclusive_outcomes_range(bid: np.ndarray, ask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tightest quotes for exactly one of ``n`` outcomes: what the others leave of one."""
    return (
        np.maximum(bid, 1.0 - (ask.sum() - ask)),
        np.minimum(ask, 1.0 - (bid.sum() - bid)),
    )


def random_formulas(rng: np.random.Generator, atoms: list[str], n: int, depth: int = 3):
    def make(d: int) -> str:
        if d == 0 or rng.random() < 0.25:
            a = atoms[rng.integers(len(atoms))]
            return a if rng.random() < 0.75 else f"~{a}"
        op = rng.choice(["&", "|", "->", "<->"])
        return f"({make(d - 1)} {op} {make(d - 1)})"

    return [make(depth) for _ in range(n)]


def random_quotes(rng: np.random.Generator, m: int, one_sided: float = 0.25):
    """Random bids and asks, some of them points, some with a missing side."""
    mid = rng.random(m)
    half = rng.uniform(0.0, 0.15, m) * (rng.random(m) < 0.8)
    bid, ask = np.clip(mid - half, 0, 1), np.clip(mid + half, 0, 1)
    drop = rng.random(m) < one_sided
    side = rng.random(m) < 0.5
    bid = np.where(drop & side, np.nan, bid)
    ask = np.where(drop & ~side, np.nan, ask)
    return bid, ask


def exclusive_outcomes_profit(bid: np.ndarray, ask: np.ndarray) -> float:
    """Profit against quotes for exactly one of ``n`` outcomes, by bisection.

    Some ``p`` with ``sum p = 1`` and ``bid - t <= p <= ask + t`` exists iff
    ``sum max(bid - t, 0) <= 1 <= sum min(ask + t, 1)``; the profit is the smallest such ``t``.
    """

    def feasible(t: float) -> bool:
        low, high = np.maximum(bid - t, 0).sum(), np.minimum(ask + t, 1).sum()
        return bool(low <= 1.0 <= high)

    if feasible(0.0):
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if feasible(mid) else (mid, hi)
    return hi
