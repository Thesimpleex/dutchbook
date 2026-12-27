import json
from pathlib import Path

import numpy as np
import pytest

from dutchbook import (
    MilpOracle,
    audit,
    euclidean_projection,
    find_dutch_book,
    find_dutch_book_cg,
    kl_projection,
    parse,
    repair,
    world_space,
)

CONNECTIVES = ["A & B", "A | B", "A -> B", "A <-> B", "~A", "~(A & ~B)", "true", "false"]


@pytest.mark.parametrize("formula", CONNECTIVES)
def test_milp_encoding_reproduces_each_connective(formula):
    space = world_space(["A", "B", formula])
    oracle = MilpOracle(["A", "B", formula])
    for w in range(space.W.shape[0]):
        # a direction that makes world w the unique minimiser: reward agreement with it
        target = space.W[w]
        direction = np.where(target > 0.5, -1.0, 1.0)
        vertex, assignment = oracle.solve(direction)
        np.testing.assert_array_equal(vertex, target)
        assert assignment.shape == (2,)


def random_formulas(rng, atoms, n):
    def make(depth):
        if depth == 0 or rng.random() < 0.25:
            a = atoms[rng.integers(len(atoms))]
            return a if rng.random() < 0.75 else f"~{a}"
        op = rng.choice(["&", "|", "->", "<->"])
        return f"({make(depth - 1)} {op} {make(depth - 1)})"

    return [make(3) for _ in range(n)]


def test_oracle_minimum_matches_enumeration(rng):
    atoms = [f"x{i}" for i in range(6)]
    for _ in range(12):
        fs = random_formulas(rng, atoms, 6)
        space = world_space(fs)
        oracle = MilpOracle(fs)
        for _ in range(4):
            d = rng.normal(size=6)
            v = oracle(d)
            assert d @ v == pytest.approx((space.W @ d).min(), abs=1e-9)
            assert any((v == space.W).all(axis=1))


def test_oracle_rejects_bad_direction_and_unknown_atoms():
    oracle = MilpOracle(["A", "A & B"])
    with pytest.raises(ValueError, match="direction"):
        oracle(np.zeros(3))
    with pytest.raises(ValueError, match="missing"):
        MilpOracle(["A & C"], atoms=["A"])


@pytest.mark.parametrize("norm", ["l1", "linf"])
def test_column_generation_matches_enumeration(rng, norm):
    atoms = [f"x{i}" for i in range(8)]
    for _ in range(6):
        fs = random_formulas(rng, atoms, 7)
        q = rng.random(7)
        ref = find_dutch_book(world_space(fs).W, q, norm)
        cg = find_dutch_book_cg(fs, q, norm)
        assert cg.converged
        assert cg.book.profit == pytest.approx(ref.profit, abs=1e-8)
        assert cg.upper_bound == pytest.approx(ref.profit, abs=1e-8)
        assert cg.lower_bound <= cg.upper_bound + 1e-12
        # the generated worlds only: payoffs of the stakes are at least the certified profit
        if not cg.book.coherent:
            assert cg.book.payoffs.min() >= cg.book.profit - 1e-9


def test_column_generation_certifies_in_every_world(rng):
    atoms = [f"x{i}" for i in range(7)]
    fs = random_formulas(rng, atoms, 6)
    q = rng.random(6)
    cg = find_dutch_book_cg(fs, q, "l1")
    full = world_space(fs).W
    guaranteed = ((full - q) @ cg.book.stakes).min()
    assert guaranteed == pytest.approx(cg.book.profit, abs=1e-8)


def test_column_generation_on_a_chain_of_sixteen_atoms():
    n = 16
    fs = [f"x{i}" for i in range(n)] + [f"x{i} -> x{i + 1}" for i in range(n - 1)]
    rng = np.random.default_rng(5)
    q = np.concatenate([rng.uniform(0.2, 0.8, n), np.full(n - 1, 0.9)])
    ref = audit(fs, q, method="enumerate")
    cg = audit(fs, q, method="column-generation")
    assert not cg.exhaustive
    assert ref.exhaustive
    assert cg.book.profit == pytest.approx(ref.book.profit, abs=1e-8)
    assert cg.space.W.shape[0] < ref.space.W.shape[0]
    # projection through the oracle equals the enumerated projection
    rep_cg = repair(fs, q, method="column-generation")
    rep_en = repair(fs, q, method="enumerate")
    np.testing.assert_allclose(rep_cg.repaired, rep_en.repaired, atol=1e-6)
    assert rep_cg.certificate.holds
    assert rep_cg.certificate.divergence == pytest.approx(rep_en.certificate.divergence, abs=1e-8)


def test_audit_auto_switches_beyond_enumeration():
    n = 26
    fs = [f"x{i}" for i in range(n)] + ["x0 & x1", "x1 & x2"]
    q = np.concatenate([np.full(n, 0.5), [0.9, 0.1]])
    a = audit(fs, q)  # 26 basic events: cannot be enumerated, handled by column generation
    assert not a.exhaustive
    # P(x0 & x1) = 0.9 > P(x1) = 0.5: sure loss of at least 0.2 / 2 by the Fréchet bound
    assert a.book.profit >= 0.2 - 1e-9
    assert not a.coherent
    with pytest.raises(ValueError, match="enumeration limit"):
        audit(fs, q, method="enumerate")


def test_l2_audit_with_oracle_and_method_validation():
    fs = ["A", "~A"]
    a = audit(fs, [0.6, 0.6], stake_norm="l2", method="column-generation")
    assert a.book.profit == pytest.approx(0.1 * 2**0.5, abs=1e-9)
    ok = audit(fs, [0.4, 0.6], stake_norm="l2", method="column-generation")
    assert ok.coherent
    with pytest.raises(ValueError, match="method"):
        audit(fs, [0.5, 0.5], method="magic")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="supports"):
        find_dutch_book_cg(fs, [0.5, 0.5], "l2")  # type: ignore[arg-type]


def test_projections_accept_the_oracle_directly(rng):
    atoms = [f"x{i}" for i in range(5)]
    fs = random_formulas(rng, atoms, 5)
    q = rng.random(5)
    W = world_space(fs).W
    oracle = MilpOracle(fs)
    np.testing.assert_allclose(
        euclidean_projection(oracle, q).point, euclidean_projection(W, q).point, atol=1e-8
    )
    np.testing.assert_allclose(kl_projection(oracle, q).point, kl_projection(W, q).point, atol=1e-5)


@pytest.mark.parametrize("formula", ["A & A", "A | A", "A -> A", "A <-> A", "(A & B) <-> (A & B)"])
def test_repeated_operands_are_encoded_correctly(formula):
    space = world_space(["A", "B", formula])
    oracle = MilpOracle(["A", "B", formula])
    for w in range(space.W.shape[0]):
        direction = np.where(space.W[w] > 0.5, -1.0, 1.0)
        np.testing.assert_array_equal(oracle(direction), space.W[w])


def test_seeding_strategies_agree(rng):
    atoms = [f"x{i}" for i in range(6)]
    fs = random_formulas(rng, atoms, 6)
    q = rng.random(6)
    minimal = find_dutch_book_cg(fs, q, "l1")
    extreme = find_dutch_book_cg(fs, q, "l1", extreme_seeds=True)
    assert minimal.book.profit == pytest.approx(extreme.book.profit, abs=1e-8)
    assert minimal.converged
    assert extreme.converged


def test_pricing_oracle_regression_for_a_presolve_failure():
    """On this instance (24 atoms, 145 formulas, from a ForecastBench question tree) the
    bundled HiGHS with presolve returned -0.25 flagged optimal; the true minimum is -0.375."""
    path = Path(__file__).parent / "data" / "milp_presolve_regression.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    direction = np.array(data["direction"])
    oracle = MilpOracle(data["formulas"])
    vertex = oracle(direction)
    assert direction @ vertex == pytest.approx(data["minimum"], abs=1e-9)
    # a column-generation run on the same system must not certify a book that does not exist
    n = len(data["formulas"])
    assert np.count_nonzero(direction) == 8
    assert vertex.shape == (n,)


# --- solver tolerances -----------------------------------------------------------------------


@pytest.mark.parametrize("size", [1.0, 1e-3, 1e-6, 1e-9, 1e4])
def test_oracle_does_not_lose_small_directions(rng, size):
    """HiGHS accepts a world within 1e-6 of the best one, whatever the size of the direction."""
    atoms = [f"x{i}" for i in range(6)]
    for _ in range(10):
        fs = random_formulas(rng, atoms, 8)
        W, oracle = world_space(fs, atoms).W, MilpOracle(fs, atoms)
        direction = size * rng.normal(size=8) * 10.0 ** rng.uniform(-4, 0, 8)
        vertex, assignment, bound = oracle.minimum(direction)
        best, top = float((W @ direction).min()), float(np.abs(direction).max())
        assert direction @ vertex == pytest.approx(best, abs=1e-12 * top)
        assert bound <= best + 1e-15 * top  # a bound for every world, and a tight one
        assert bound >= best - 1e-10 * top
        values = dict(zip(atoms, assignment, strict=True))
        assert [float(parse(f).evaluate(values)) for f in fs] == vertex.tolist()


def test_the_bound_of_the_zero_direction_is_exact():
    """Coherent forecasts end at the zero direction; its gap was 5e-6, a bare solver tolerance."""
    names = [f"x{i}" for i in range(17)]
    assert MilpOracle(names).minimum(np.zeros(17))[2] == 0.0
    r = repair(names, [0.5] * 17)
    assert r.certificate.gap <= 1e-12
    np.testing.assert_allclose(r.repaired, 0.5, atol=1e-12)


def test_independent_events_admit_no_euclidean_book():
    """Reported as incoherent before 0.2.0: the oracle missed worlds near the solution."""
    q = [0.27, 0.04, 0.02, 0.81, 0.91, 0.61, 0.73, 0.54, 0.94, 0.82, 0.0, 0.86]
    q += [0.03, 0.73, 0.18, 0.86, 0.54, 0.3, 0.42, 0.03, 0.12, 0.67, 0.65, 0.62]
    names = [f"x{i}" for i in range(24)]
    a = audit(names, q, stake_norm="l2")
    assert a.coherent
    assert a.book.stake_norm == "l2"
    assert not a.book.stakes.any()
    rng = np.random.default_rng(0)
    for _ in range(10):
        k = int(rng.integers(17, 26))
        assert audit(names[:k] + ["x24"] * (k == 25), rng.random(k), stake_norm="l2").coherent


def test_a_large_weight_does_not_move_coherent_forecasts(rng):
    r = repair(["B", "A"], [0.35, 0.42], weights=[1, 1e5], method="column-generation")
    np.testing.assert_allclose(r.repaired, [0.35, 0.42], atol=1e-9)
    names = [f"x{i}" for i in range(17)]
    q = np.round(rng.random(17), 2)
    r = repair(names, q, weights=10.0 ** rng.uniform(0, 5, 17))
    np.testing.assert_allclose(r.repaired, q, atol=1e-9)
    assert not r.exhaustive


def test_certified_euclidean_profit_holds_in_every_world(rng):
    atoms = [f"x{i}" for i in range(7)]
    for _ in range(8):
        fs = random_formulas(rng, atoms, 8)
        W, q = world_space(fs, atoms).W, rng.random(8)
        for norm in ("l1", "linf", "l2"):
            a = audit(fs, q, stake_norm=norm, method="column-generation")
            worst = float(((W - q) @ a.book.stakes).min())
            assert a.book.profit <= worst + 1e-14
            assert a.book.profit == pytest.approx(max(worst, 0.0), abs=1e-9)
            assert a.coherent is audit(fs, q, stake_norm=norm).coherent
        r = repair(fs, q, method="column-generation")
        gain = ((W - q) ** 2).sum(1) - ((W - r.repaired) ** 2).sum(1)
        assert r.guaranteed_improvement <= gain.min() + 1e-14
