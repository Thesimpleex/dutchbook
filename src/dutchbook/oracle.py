"""Column generation with a MILP pricing oracle for formula sets beyond enumeration.

The coherent polytope has one vertex per *world*, exponentially many in the number of
atoms. The linear minimisation oracle ``direction -> argmin_w <direction, v_w>`` is a small
mixed-integer program: binary variables for the atoms and for every subformula, linked by
the usual linear encodings of the connectives. It serves two purposes:

* :func:`find_dutch_book_cg` grows a restricted master LP world by world. With stakes ``s``
  from the master, the oracle returns a world with the smallest payoff ``s·(v_w - q)`` and a
  bound below which no payoff falls. That bound is a *lower* bound on the guaranteed profit
  (``s`` is feasible for the full problem), the master value is an *upper* bound, and the loop
  stops when they meet.
* :class:`MilpOracle` can be passed to :func:`dutchbook.projection.euclidean_projection` and
  :func:`dutchbook.projection.kl_projection` in place of a vertex matrix.

The solver works with absolute tolerances: it may stop at a world whose value is up to 1e-6 above
the smallest one, and it then reports that value as its bound. A direction with small entries
would be lost in them. Every direction is therefore scaled to a largest entry of ``SCALE``, the
returned world is evaluated by the formulas themselves, and the solver's tolerances are taken
off its bound (:meth:`MilpOracle.minimum`).

Background knowledge enters as linear constraints of the MILP: the oracle then returns only
admissible worlds, and everything built on it refers to those worlds.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from dutchbook._lp import INFEASIBLE
from dutchbook.coherence import (
    DEFAULT_TOL,
    DutchBook,
    StakeNorm,
    check_forecasts,
    find_dutch_book,
)
from dutchbook.logic import (
    And,
    AtMostOne,
    Atom,
    Const,
    ContradictoryKnowledgeError,
    ExactlyOne,
    Formula,
    Iff,
    Implies,
    Not,
    Or,
    as_formula,
    as_knowledge,
    collect_atoms,
    drop_redundant,
)
from dutchbook.quotes import Quotes, as_quotes, find_quote_book, quote_payoffs, trade_prices

SCALE = 1e6
"""Largest objective coefficient passed to the solver."""
ABS_GAP, DUAL_TOL = 1e-6, 1e-7
"""Defaults of HiGHS: absolute optimality gap, and dual infeasibility allowed per variable."""


class MilpOracle:
    """Linear minimisation oracle over the worlds of a list of formulas.

    ``oracle(direction)`` returns the 0/1 truth vector (one entry per formula) of a world
    minimising ``<direction, v>``; :meth:`solve` also returns the atom assignment. With
    ``given`` only worlds that satisfy the background knowledge are considered.
    """

    def __init__(
        self,
        formulas: Sequence[Formula | str],
        atoms: Sequence[str] | None = None,
        given: Sequence[Formula | str] | Formula | str | None = None,
    ):
        from scipy import sparse

        self.formulas = tuple(as_formula(f) for f in formulas)
        self.given = as_knowledge(given)
        self.atoms = (
            tuple(atoms) if atoms is not None else collect_atoms([*self.formulas, *self.given])
        )
        self._index: dict[Formula, int] = {}
        self._rows: list[tuple[dict[int, float], float, float]] = []
        for a in self.atoms:
            self._index[Atom(a)] = len(self._index)
        self.output = np.array([self._node(f) for f in self.formulas], dtype=int)
        for f in self.given:
            self._require(f)
        n = len(self._index)
        data, ri, ci, lo, hi = [], [], [], [], []
        for r, (coefs, lb, ub) in enumerate(self._rows):
            for c, v in coefs.items():
                data.append(v)
                ri.append(r)
                ci.append(c)
            lo.append(lb)
            hi.append(ub)
        shape = (len(self._rows), n)
        self._A = sparse.csr_matrix((data, (ri, ci)), shape=shape)
        self._lo, self._hi = np.array(lo), np.array(hi)
        self._n = n
        self._ranges = float(np.abs(self._A.data).sum())  # how far the left sides can move, summed

    def _row(self, terms: Sequence[tuple[int, float]], lo: float, hi: float) -> None:
        """Add ``lo <= sum(coef * var) <= hi``; repeated variables accumulate."""
        coefs: dict[int, float] = {}
        for var, coef in terms:
            coefs[var] = coefs.get(var, 0.0) + coef
        self._rows.append((coefs, lo, hi))

    def _node(self, f: Formula) -> int:
        if f in self._index:
            return self._index[f]
        if isinstance(f, Atom):
            raise ValueError(f"atom {f.name!r} missing from the atom list")
        if isinstance(f, Const):
            idx = self._new(f)
            self._row([(idx, 1.0)], float(f.value), float(f.value))
            return idx
        if isinstance(f, Not):
            a = self._node(f.arg)
            idx = self._new(f)
            self._row([(idx, 1.0), (a, 1.0)], 1.0, 1.0)
            return idx
        if isinstance(f, (AtMostOne, ExactlyOne)):
            return self._count_node(f)
        left, right = self._node(f.left), self._node(f.right)  # type: ignore[attr-defined]
        y = self._new(f)
        inf = np.inf
        if isinstance(f, And):  # y = l AND r
            self._row([(y, 1.0), (left, -1.0)], -inf, 0.0)
            self._row([(y, 1.0), (right, -1.0)], -inf, 0.0)
            self._row([(y, 1.0), (left, -1.0), (right, -1.0)], -1.0, inf)
        elif isinstance(f, Or):  # y = l OR r
            self._row([(y, 1.0), (left, -1.0)], 0.0, inf)
            self._row([(y, 1.0), (right, -1.0)], 0.0, inf)
            self._row([(y, 1.0), (left, -1.0), (right, -1.0)], -inf, 0.0)
        elif isinstance(f, Implies):  # y = (NOT l) OR r
            self._row([(y, 1.0), (left, 1.0)], 1.0, inf)
            self._row([(y, 1.0), (right, -1.0)], 0.0, inf)
            self._row([(y, 1.0), (left, 1.0), (right, -1.0)], -inf, 1.0)
        elif isinstance(f, Iff):  # y = 1 - |l - r|
            self._row([(y, 1.0), (left, 1.0), (right, -1.0)], -inf, 1.0)
            self._row([(y, 1.0), (left, -1.0), (right, 1.0)], -inf, 1.0)
            self._row([(y, 1.0), (left, -1.0), (right, -1.0)], -1.0, inf)
            self._row([(y, 1.0), (left, 1.0), (right, 1.0)], 1.0, inf)
        else:  # pragma: no cover - exhaustive over the formula classes
            raise TypeError(f"unsupported formula {f!r}")
        return y

    def _count_node(self, f: AtMostOne | ExactlyOne) -> int:
        """``y = [Σ x ≤ 1]``, and for ``ExactlyOne`` additionally ``Σ x ≥ 1``."""
        inf = np.inf
        if isinstance(f, ExactlyOne):
            most = self._node(AtMostOne(f.args))
            args = [(self._node(a), 1.0) for a in f.args]
            y = self._new(f)
            minus = [(var, -coef) for var, coef in args]
            self._row([(y, 1.0), (most, -1.0)], -inf, 0.0)  # y <= most
            self._row([(y, 1.0), *minus], -inf, 0.0)  # y <= sum
            for var, _ in args:  # y >= most + x_i - 1
                self._row([(y, 1.0), (most, -1.0), (var, -1.0)], -1.0, inf)
            return y
        args = [(self._node(a), 1.0) for a in f.args]
        y = self._new(f)
        n = float(len(args))
        self._row([*args, (y, n - 1.0)], -inf, n)  # y = 1 forces sum <= 1
        self._row([*args, (y, 2.0)], 2.0, inf)  # y = 0 forces sum >= 2
        return y

    def _require(self, f: Formula) -> None:
        """Constrain the worlds to those where ``f`` is true (linear rows where possible)."""
        inf = np.inf
        if isinstance(f, And):
            self._require(f.left)
            self._require(f.right)
        elif isinstance(f, (ExactlyOne, AtMostOne)):
            least = 1.0 if isinstance(f, ExactlyOne) else -inf
            self._row([(self._node(a), 1.0) for a in f.args], least, 1.0)
        elif isinstance(f, Implies):
            self._row([(self._node(f.left), 1.0), (self._node(f.right), -1.0)], -inf, 0.0)
        else:
            self._row([(self._node(f), 1.0)], 1.0, 1.0)

    def _infeasible(self) -> ContradictoryKnowledgeError:
        """Name a minimal contradictory part of the background knowledge."""

        def conflicting(indices: list[int]) -> bool:
            try:
                MilpOracle([], given=[self.given[i] for i in indices])._minimise(None)
            except ContradictoryKnowledgeError:
                return True
            return False

        kept = drop_redundant(range(len(self.given)), conflicting)
        return ContradictoryKnowledgeError([self.given[i] for i in kept])

    def _new(self, f: Formula) -> int:
        self._index[f] = len(self._index)
        return self._index[f]

    def solve(self, direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Minimiser of ``<direction, v>``: its truth vector and its atom assignment.

        HiGHS presolve is switched off: with the bundled HiGHS of SciPy 1.18 it returned a
        suboptimal vertex, flagged optimal with zero gap, on one of the ForecastBench
        question graphs (see ``tests/test_oracle.py``), and a pricing oracle that misses
        a world would break the certified bounds.
        """
        return self.minimum(direction)[:2]

    def minimum(self, direction: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """As :meth:`solve`, with a lower bound of ``<direction, v>`` over *all* worlds.

        The bound is the dual bound of the solver less what its tolerances allow it to be off:
        about ``1e-11`` to ``1e-10`` times the largest entry of ``direction``. It relies on the
        solver keeping its tolerances, not on the returned world being optimal. For the zero
        direction it is 0.
        """
        direction = np.asarray(direction, dtype=float)
        if direction.shape != (len(self.formulas),):
            raise ValueError(f"direction must have {len(self.formulas)} entries")
        x, bound = self._minimise(direction, explain=True)
        assignment = x[: len(self.atoms)].astype(bool)
        values = dict(zip(self.atoms, assignment, strict=True))
        if not all(f.evaluate(values) for f in self.given):
            raise RuntimeError(
                "the integer program returned a world that violates the background knowledge"
            )
        vertex = np.array([float(f.evaluate(values)) for f in self.formulas])
        return vertex, assignment, min(bound, float(direction @ vertex))

    def _minimise(
        self, direction: np.ndarray | None, explain: bool = False
    ) -> tuple[np.ndarray, float]:
        """0/1 values of all variables (atoms and subformulas), and the bound of ``minimum``."""
        from scipy.optimize import Bounds, LinearConstraint, milp

        c = np.zeros(self._n)
        top = 0.0 if direction is None else float(np.abs(direction).max(initial=0.0))
        scale = SCALE / top if top > 0 else 1.0
        if direction is not None:
            np.add.at(c, self.output, direction * scale)
        res = milp(
            c,
            constraints=LinearConstraint(self._A, self._lo, self._hi),
            integrality=np.ones(self._n),
            bounds=Bounds(0, 1),
            options={"mip_rel_gap": 0.0, "presolve": False},
        )
        if res.status == INFEASIBLE and self.given:
            raise self._infeasible() if explain else ContradictoryKnowledgeError(self.given)
        if not res.success:
            raise RuntimeError(f"the integer program failed: {res.message}")
        if top == 0:
            return np.rint(res.x), 0.0
        # a multiplier may be off by DUAL_TOL per variable, and per constraint times its range
        slack = ABS_GAP + DUAL_TOL * (self._n + self._ranges)
        return np.rint(res.x), (res.mip_dual_bound - slack) / scale

    def __call__(self, direction: np.ndarray) -> np.ndarray:
        return self.solve(direction)[0]


class WorldOracle(Protocol):
    """Anything that finds the world with the smallest ``<direction, v>``."""

    atoms: tuple[str, ...]

    def minimum(self, direction: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """Truth vector and atom assignment of a world, and a lower bound over all worlds."""
        ...


@dataclass(frozen=True)
class ColumnGeneration:
    """Outcome of :func:`find_dutch_book_cg`.

    ``book.profit`` is the lower bound: no world pays less, by the bound of the pricing MILP
    (:meth:`MilpOracle.minimum`). ``upper_bound`` is the value of the final restricted master.
    The payoffs in ``book`` refer to the generated ``worlds`` only.
    """

    book: DutchBook
    worlds: np.ndarray
    assignments: np.ndarray
    atoms: tuple[str, ...]
    lower_bound: float
    upper_bound: float
    iterations: int
    converged: bool


def find_dutch_book_cg(
    formulas: Sequence[Formula | str],
    q: Sequence[float] | np.ndarray | None,
    stake_norm: StakeNorm = "l1",
    tol: float = DEFAULT_TOL,
    max_iter: int = 2000,
    oracle: WorldOracle | None = None,
    extreme_seeds: bool = False,
    given: Sequence[Formula | str] | Formula | str | None = None,
    quotes: Quotes | None = None,
) -> ColumnGeneration:
    """Maximum guaranteed profit against ``q`` by column generation (``l1``/``linf`` stakes).

    Agrees with :func:`dutchbook.coherence.find_dutch_book` on enumerable problems and
    scales to formula sets over many atoms, because only the worlds that matter are
    generated. ``given`` lists background knowledge (ignored when an ``oracle`` is passed,
    which carries its own); ``quotes`` (with ``q=None``) prices bids and asks.
    """
    if stake_norm not in ("l1", "linf"):
        raise ValueError("column generation supports stake_norm 'l1' and 'linf'")
    fs = tuple(as_formula(f) for f in formulas)
    m = len(fs)
    oracle = oracle or MilpOracle(fs, given=given)
    if (q is None) == (quotes is None):
        raise ValueError("pass either forecasts or quotes")
    box = None if quotes is None else as_quotes(quotes, m)
    point = np.zeros(m) if q is None else check_forecasts(q, m)

    def best_reply(W: np.ndarray) -> DutchBook:
        if box is None:
            return find_dutch_book(W, point, stake_norm, tol)
        return find_quote_book(W, box, stake_norm, tol)

    def net(W: np.ndarray, stakes: np.ndarray) -> np.ndarray:
        """Payoff of ``stakes`` in the worlds ``W`` at the forecaster's prices."""
        return (W - point) @ stakes if box is None else quote_payoffs(W, box, stakes)

    eye = np.eye(m)
    worlds: list[np.ndarray] = []
    assigns: list[np.ndarray] = []
    seen: set[bytes] = set()

    def add(vertex: np.ndarray, assignment: np.ndarray) -> bool:
        key = vertex.astype(np.uint8).tobytes()
        if key in seen:
            return False
        seen.add(key)
        worlds.append(vertex)
        assigns.append(assignment)
        return True

    if extreme_seeds:
        for j in range(m):
            for sign in (1.0, -1.0):
                add(*oracle.minimum(sign * eye[j])[:2])
    else:
        for direction in (np.zeros(m), np.ones(m), -np.ones(m)):
            add(*oracle.minimum(direction)[:2])
    lower, upper = 0.0, np.inf
    best_book: DutchBook | None = None
    best_stakes = np.zeros(m)
    converged = False
    it = 0
    for _ in range(max_iter):
        it += 1
        W = np.array(worlds)
        book = best_reply(W)
        upper = book.profit
        if book.coherent:
            lower, best_stakes, best_book, converged = 0.0, book.stakes, book, True
            break
        vertex, assignment, bound = oracle.minimum(book.stakes)
        worst = float(net(vertex[None, :], book.stakes)[0] - (book.stakes @ vertex - bound))
        if worst > lower:
            lower, best_stakes, best_book = worst, book.stakes, book
        if upper - worst <= tol:
            converged = True
            break
        if not add(vertex, assignment):
            converged = True
            break
    assert best_book is not None
    W = np.array(worlds)
    payoffs = net(W, best_stakes)
    final = DutchBook(
        stakes=best_stakes,
        payoffs=payoffs,
        profit=max(lower, 0.0),
        stake_norm=stake_norm,
        weights=np.pad(best_book.weights, (0, W.shape[0] - best_book.weights.shape[0])),
        coherent=best_book.coherent,
        prices=None if box is None else trade_prices(box, best_stakes),
    )
    return ColumnGeneration(
        final, W, np.array(assigns), oracle.atoms, max(lower, 0.0), upper, it, converged
    )
