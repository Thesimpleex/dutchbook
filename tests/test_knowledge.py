import numpy as np
import pytest

from dutchbook import (
    ContradictoryKnowledgeError,
    MilpOracle,
    at_most_one,
    audit,
    brier_scores,
    check_conditional_coherence,
    euclidean_projection,
    exactly_one,
    extension_bounds,
    find_conditional_dutch_book,
    find_dutch_book_cg,
    is_coherent,
    kl_projection,
    parse,
    repair,
    world_space,
)
from reference import exclusive_outcomes_profit, random_formulas, truth_table


def simplex_projection(q: np.ndarray) -> np.ndarray:
    """Euclidean projection onto the probability simplex (sorting algorithm)."""
    u = np.sort(q)[::-1]
    css = np.cumsum(u) - 1.0
    rho = np.flatnonzero(u - css / np.arange(1, q.size + 1) > 0)[-1]
    return np.maximum(q - css[rho] / (rho + 1), 0.0)


# --- cardinality formulas --------------------------------------------------------------------


def test_cardinality_formulas_parse_print_and_evaluate():
    f = parse("exactly_one(A, B & C, ~D) -> E")
    assert str(f) == "exactly_one(A, B ∧ C, ¬D) → E"
    assert parse(f.ascii()) == f
    assert parse("AT_MOST_ONE(A,B)") == at_most_one(["A", "B"])
    assert parse("exactly_one & A").atoms() == ("exactly_one", "A")  # still a legal atom name
    W = world_space(["exactly_one(A, B, C)", "at_most_one(A, B, C)", "A", "B", "C"]).W
    n_true = W[:, 2:].sum(axis=1)
    np.testing.assert_array_equal(W[:, 0], n_true == 1)
    np.testing.assert_array_equal(W[:, 1], n_true <= 1)
    for bad in ("exactly_one(A", "exactly_one()", "exactly_one(A,)", "A, B"):
        with pytest.raises(ValueError, match="position"):
            parse(bad)
    with pytest.raises(TypeError, match="list"):
        exactly_one("A")
    with pytest.raises(ValueError, match="at least one"):
        at_most_one([])


@pytest.mark.parametrize(
    "formula",
    [
        "exactly_one(A, B, C)",
        "at_most_one(A, B, C)",
        "~exactly_one(A, B)",
        "at_most_one(A)",
        "exactly_one(A, A, B)",
        "at_most_one(A & B, B & C, C)",
    ],
)
def test_milp_encoding_of_cardinality_formulas(formula):
    space = world_space(["A", "B", "C", formula])
    oracle = MilpOracle(["A", "B", "C", formula])
    for row in space.W:
        np.testing.assert_array_equal(oracle(np.where(row > 0.5, -1.0, 1.0)), row)


# --- restriction of the worlds ---------------------------------------------------------------


def test_worlds_match_a_plain_truth_table():
    space = world_space(["A", "A & B", "B | C"], given=["B -> A", "at_most_one(A, C)"])
    ref = truth_table(
        3,
        [lambda a, b, c: a, lambda a, b, c: a and b, lambda a, b, c: b or c],
        given=[lambda a, b, c: a or not b, lambda a, b, c: not (a and c)],
    )
    np.testing.assert_array_equal(np.unique(space.W, axis=0), ref)
    assert [str(f) for f in space.given] == ["B → A", "at_most_one(A, C)"]
    for row in space.assignments:
        a, b, c = row
        assert a or not b
        assert not (a and c)


def test_exclusive_outcomes_match_the_simplex_closed_form(rng):
    names = ["A", "B", "C", "D"]
    for _ in range(40):
        q = rng.random(4)
        r = repair(names, q, given=[exactly_one(names)])
        np.testing.assert_allclose(r.repaired, simplex_projection(q), atol=1e-9)
        a = audit(names, q, given=[exactly_one(names)])
        assert a.book.profit == pytest.approx(exclusive_outcomes_profit(q, q), abs=1e-9)
    # the textbook case, away from the bounds: the overround shared by the four contracts
    a = audit(names, [0.4, 0.3, 0.2, 0.2], given=[exactly_one(names)])
    assert a.book.profit == pytest.approx(0.1 / 4)


def test_knowledge_equals_encoding_it_in_every_formula(rng):
    # three exclusive, exhaustive outcomes written with two free atoms x, y
    encoded = {"A": "x", "B": "~x & y", "C": "~x & ~y"}
    for _ in range(30):
        q = rng.random(4)
        short = ["A", "B", "C", "A | B"]
        long = [encoded["A"], encoded["B"], encoded["C"], "x | (~x & y)"]
        with_knowledge = audit(short, q, given="exactly_one(A, B, C)")
        assert with_knowledge.book.profit == pytest.approx(audit(long, q).book.profit, abs=1e-10)
        np.testing.assert_allclose(
            repair(short, q, given="exactly_one(A, B, C)").repaired,
            repair(long, q).repaired,
            atol=1e-9,
        )


def test_knowledge_equals_a_forecast_of_probability_one(rng):
    fs, known = ["A", "B", "A | C"], ["B -> A", "~(B & C)"]
    checked = {True: 0, False: 0}
    W = world_space([*fs, *known]).W
    for _ in range(80):
        good = world_space(fs, given=known).W
        q = np.clip(good.T @ rng.dirichlet(np.ones(good.shape[0])), 0, 1)
        if rng.random() < 0.6:
            q = np.clip(q + rng.normal(0, 0.1, 3), 0, 1)
        same = is_coherent(W, [*q, 1.0, 1.0])
        assert audit(fs, q, given=known).coherent is same
        checked[same] += 1
        if same:
            a = extension_bounds(fs, q, "B | C", given=known)
            b = extension_bounds([*fs, *known], [*q, 1.0, 1.0], "B | C")
            assert a.lower == pytest.approx(b.lower, abs=1e-8)
            assert a.upper == pytest.approx(b.upper, abs=1e-8)
    assert min(checked.values()) >= 10


def test_an_implication_makes_a_plausible_pair_incoherent():
    # "wins the final" cannot be likelier than "reaches the final"
    fs, q = ["wins", "reaches"], [0.30, 0.25]
    assert audit(fs, q).coherent
    a = audit(fs, q, given=["wins -> reaches"])
    assert a.book.profit == pytest.approx(0.025)
    assert {o.side for o in a.book.orders(q, fs)} == {"BUY", "SELL"}


# --- dominance holds in admissible worlds only -----------------------------------------------


def test_dominance_holds_in_admissible_worlds_and_can_fail_in_an_excluded_one():
    fs, q = ["A", "B"], np.array([0.6, 0.4])
    r = repair(fs, q, given="A -> B")
    np.testing.assert_allclose(r.repaired, [0.5, 0.5], atol=1e-12)
    assert r.certificate.holds
    assert r.certificate.min_improvement >= r.certificate.divergence - 1e-12
    assert r.space.W.shape[0] == 3
    excluded = np.array([[1.0, 0.0]])  # A true, B false
    assert brier_scores(excluded, r.repaired)[0] == pytest.approx(0.50)
    assert brier_scores(excluded, q)[0] == pytest.approx(0.32)


@pytest.mark.parametrize("divergence", ["brier", "kl"])
def test_certificate_with_random_knowledge(rng, divergence):
    atoms = [f"x{i}" for i in range(4)]
    done = 0
    while done < 15:
        fs, known = random_formulas(rng, atoms, 5), random_formulas(rng, atoms, 2, depth=2)
        try:
            r = repair(fs, rng.random(5), given=known, divergence=divergence)
        except ContradictoryKnowledgeError:
            continue
        assert r.certificate.holds
        done += 1


# --- enumeration, column generation and the projection oracle agree --------------------------


@pytest.mark.parametrize("norm", ["l1", "linf", "l2"])
def test_column_generation_with_knowledge_matches_enumeration(rng, norm):
    atoms = [f"x{i}" for i in range(6)]
    done = 0
    while done < 8:
        fs = random_formulas(rng, atoms, 6)
        known = [*random_formulas(rng, atoms, 1, depth=2), "at_most_one(x0, x1, x2)"]
        q = rng.random(6)
        try:
            ref = audit(fs, q, given=known, stake_norm=norm, method="enumerate")
        except ContradictoryKnowledgeError:
            with pytest.raises(ContradictoryKnowledgeError):
                audit(fs, q, given=known, stake_norm=norm, method="column-generation")
            continue
        cg = audit(fs, q, given=known, stake_norm=norm, method="column-generation")
        assert cg.book.profit == pytest.approx(ref.book.profit, abs=1e-7)
        full = world_space(fs, given=known).W
        assert ((full - q) @ cg.book.stakes).min() >= cg.book.profit - 1e-7
        done += 1


def test_projection_oracle_respects_knowledge(rng):
    fs = ["A", "B", "C", "A & B"]
    known = ["exactly_one(A, B, C) | (A & B)"]
    W = world_space(fs, given=known).W
    oracle = MilpOracle(fs, given=known)
    for _ in range(10):
        q = rng.random(4)
        np.testing.assert_allclose(
            euclidean_projection(oracle, q).point, euclidean_projection(W, q).point, atol=1e-8
        )
        np.testing.assert_allclose(
            kl_projection(oracle, q).point, kl_projection(W, q).point, atol=1e-5
        )


def test_many_exclusive_outcomes_beyond_enumeration(rng):
    names = [f"c{i}" for i in range(40)]
    q = rng.dirichlet(np.ones(40)) * 1.2
    a = audit(names, q, given=[exactly_one(names)])
    assert not a.exhaustive
    assert a.book.profit == pytest.approx(exclusive_outcomes_profit(q, q), abs=1e-8)
    r = repair(names, q, given=[exactly_one(names)])
    np.testing.assert_allclose(r.repaired, simplex_projection(q), atol=1e-7)
    assert r.certificate.holds
    direct = find_dutch_book_cg(names, q, given=[exactly_one(names)])
    assert direct.book.profit == pytest.approx(a.book.profit, abs=1e-12)


# --- contradictions --------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["enumerate", "column-generation"])
def test_contradictory_knowledge_names_the_conflict(method):
    known = ["C -> A", "A", "B | C", "~A"]
    with pytest.raises(ContradictoryKnowledgeError, match="cannot hold together: A; ~A") as exc:
        audit(["A", "B"], [0.5, 0.5], given=known, method=method)
    assert exc.value.conflict == (parse("A"), parse("~A"))
    with pytest.raises(ContradictoryKnowledgeError, match="false in every world"):
        repair(["A"], [0.5], given=["B & ~B"], method=method)
    with pytest.raises(ContradictoryKnowledgeError):
        extension_bounds(["A"], [0.5], "B", given=["B", "~B"])


def test_atoms_must_cover_the_knowledge():
    with pytest.raises(ValueError, match="missing"):
        world_space(["A"], atoms=["A"], given=["A -> B"])
    assert world_space(["A"], atoms=["B", "A"], given=["A -> B"]).atoms == ("B", "A")


# --- conditional forecasts -------------------------------------------------------------------


def test_knowledge_constrains_conditional_forecasts():
    # if A implies B then P(B | A) must be 1
    events, q = ["A", "B given A"], [0.5, 0.8]
    assert check_conditional_coherence(events, q).coherent
    assert not check_conditional_coherence(events, q, given=["A -> B"]).coherent
    assert check_conditional_coherence(events, [0.5, 1.0], given=["A -> B"]).coherent
    book = find_conditional_dutch_book(events, q, given=["A -> B"])
    assert book is not None
    assert (book.payoffs >= -1e-9).all()
    assert (book.payoffs[book.active_worlds] >= book.profit - 1e-9).all()
    assert find_conditional_dutch_book(events, q) is None


def test_a_condition_excluded_by_the_knowledge_is_rejected():
    with pytest.raises(ValueError, match="undefined"):
        check_conditional_coherence(["B given A"], [0.5], given=["~A"])
    with pytest.raises(ValueError, match="undefined"):
        find_conditional_dutch_book(["B given (A & ~A)"], [0.5])


def test_unconditional_events_agree_with_the_plain_audit_under_knowledge(rng):
    fs, known = ["A", "B", "A & C"], ["C -> B", "at_most_one(A, B)"]
    for _ in range(30):
        q = np.round(rng.random(3) * 0.7, 1)
        assert (
            check_conditional_coherence(fs, q, given=known).coherent
            is audit(fs, q, given=known).coherent
        )
