import itertools

import numpy as np
import pytest

from dutchbook import (
    Quotes,
    audit,
    exactly_one,
    is_coherent,
    minimal_conflict,
    world_space,
)
from dutchbook.conflict import conflicts
from reference import random_formulas, random_quotes


def assert_irreducible(fs, q, conflict, given=None):
    """Incoherent as a whole and coherent for every proper subset (checked one by one)."""
    ix = list(conflict.indices)
    W = world_space([fs[j] for j in ix], given=given).W
    assert not is_coherent(W, [q[j] for j in ix])
    for r in range(1, len(ix)):
        for sub in itertools.combinations(ix, r):
            W = world_space([fs[j] for j in sub], given=given).W
            assert is_coherent(W, [q[j] for j in sub], tol=1.0001e-9)


def test_three_of_twelve_forecasts_conflict():
    fs = [f"x{i}" for i in range(9)] + ["x0 & x1", "x2 | x3", "x4 -> x5"]
    q = np.array([0.5, 0.5, 0.3, 0.4, 0.2, 0.7, 0.1, 0.9, 0.6, 0.2, 0.5, 0.9])
    assert not minimal_conflict(fs, q)
    q[10] = 0.8  # "x2 or x3" cannot exceed 0.3 + 0.4
    c = minimal_conflict(fs, q)
    assert c.indices == (2, 3, 10)
    assert c.profit == pytest.approx(0.1 / 3)
    assert len(c) == 3
    assert list(c) == [2, 3, 10]


def test_random_conflicts_are_irreducible(rng):
    atoms, found = [f"x{i}" for i in range(4)], 0
    for _ in range(40):
        fs = random_formulas(rng, atoms, 6)
        q = np.round(rng.random(6), 2)
        c = minimal_conflict(fs, q)
        assert bool(c) is not audit(fs, q).coherent
        if c:
            found += 1
            assert_irreducible(fs, q, c)
            alone = audit([fs[j] for j in c], q[list(c)])
            assert alone.book.profit == pytest.approx(c.profit, abs=1e-9)
    assert found >= 20


def test_background_knowledge_takes_part_in_the_conflict():
    names = ["A", "B", "C", "D"]
    q = [0.5, 0.4, 0.3, 0.1]
    assert not minimal_conflict(names, q)
    c = minimal_conflict(names, q, given=["at_most_one(A, B, C)"])
    assert c.indices == (0, 1, 2)
    assert_irreducible(names, q, c, given=["at_most_one(A, B, C)"])
    # all four outcomes are needed when they sum to less than one
    c = minimal_conflict(names, [0.3, 0.3, 0.2, 0.1], given=[exactly_one(names)])
    assert c.indices == (0, 1, 2, 3)


def test_a_material_conflict_is_reported_before_a_rounding_conflict():
    # A, B, C are rounded thirds (sum 0.99); D <= E is violated by 0.2
    fs, q = ["A", "B", "C", "D", "E"], [0.33, 0.33, 0.33, 0.6, 0.4]
    c = minimal_conflict(fs, q, given=["exactly_one(A, B, C)", "D -> E"])
    assert c.indices == (3, 4)
    assert c.profit == pytest.approx(0.1)


def test_a_single_impossible_forecast():
    c = minimal_conflict(["A", "A & ~A"], [0.5, 0.2])
    assert c.indices == (1,)
    assert c.profit == pytest.approx(0.2)


def test_quotes_and_validation(rng):
    fs = ["A", "B", "A & B", "A | B"]
    found = 0
    for _ in range(30):
        quotes = Quotes(*random_quotes(rng, 4))
        c = minimal_conflict(fs, quotes=quotes)
        assert bool(c) is not audit(fs, quotes=quotes).coherent
        if c:
            found += 1
            ix = list(c.indices)
            assert not audit([fs[j] for j in ix], quotes=quotes.select(ix)).coherent
            for j in ix:
                rest = [i for i in ix if i != j]
                if rest:
                    assert audit([fs[i] for i in rest], quotes=quotes.select(rest)).coherent
    assert found >= 5
    with pytest.raises(ValueError, match="either forecasts or quotes"):
        minimal_conflict(["A"])


def test_beyond_enumeration(rng):
    n = 24
    fs = [f"x{i}" for i in range(n)] + ["x3 & x4", "x7 | x8"]
    q = np.concatenate([np.full(n, 0.5), [0.6, 0.55]])
    c = minimal_conflict(fs, q)
    assert c.indices in {(3, n), (4, n)}
    assert c.profit == pytest.approx(0.05)
    # a conflict that itself spans more than 16 atoms: twenty exclusive outcomes
    names = [f"c{i}" for i in range(20)]
    c = minimal_conflict([*names, "z"], [0.06] * 20 + [0.5], given=[exactly_one(names)])
    assert set(c.indices) <= set(range(20))
    assert len(c) == 17  # 17 of the 0.06 already exceed one, 16 do not
    assert not minimal_conflict(names, [0.05] * 20, given=[exactly_one(names)])


def test_many_sets_at_once_equal_single_calls(rng):
    fs = ["A", "B", "A & B", "A & ~B", "~A & B", "~A & ~B"]
    W = world_space(fs).W
    Q = np.round(rng.random((40, 6)) * [1, 1, 0.5, 0.5, 0.5, 0.5], 2)
    Q[::4] = np.clip(rng.dirichlet(np.ones(4), size=10) @ W, 0, 1)
    for q, (indices, profit) in zip(Q, conflicts(W, Q, Q), strict=True):
        single = minimal_conflict(fs, q)
        assert bool(indices) is bool(single)
        if indices:
            assert_irreducible(fs, q, single)
            sub = world_space([fs[j] for j in indices]).W
            assert not is_coherent(sub, q[list(indices)])
            assert audit([fs[j] for j in indices], q[list(indices)]).book.profit == pytest.approx(
                profit, abs=1e-9
            )
