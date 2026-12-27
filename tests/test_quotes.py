import numpy as np
import pytest
from scipy.optimize import minimize

from conftest import random_truth_matrix
from dutchbook import (
    IncoherentForecastsError,
    Quotes,
    audit,
    coherent_quotes,
    exactly_one,
    extension_bounds,
    find_dutch_book,
    find_dutch_book_cg,
    price_from_decimal_odds,
    tighten,
    world_space,
)
from dutchbook.batch import box_distances
from dutchbook.coherence import coherence_distance, stake_norm_value
from dutchbook.quotes import as_quotes, find_quote_book, quote_book, quote_distance
from reference import (
    box_distance_by_vertices,
    exclusive_outcomes_profit,
    exclusive_outcomes_range,
    random_formulas,
    random_quotes,
    range_by_vertices,
)

NORMS = [("l1", "linf"), ("linf", "l1"), ("l2", "l2")]


def random_case(rng, max_formulas=6):
    W = random_truth_matrix(rng, int(rng.integers(2, 4)), int(rng.integers(2, max_formulas)))
    return W, as_quotes(Quotes(*random_quotes(rng, W.shape[1])))


# --- the guaranteed profit is the distance to the box ----------------------------------------


@pytest.mark.parametrize(("stake_norm", "dist_norm"), NORMS)
def test_strong_duality_with_spreads(rng, stake_norm, dist_norm):
    positive = 0
    for _ in range(80):
        W, quotes = random_case(rng)
        book = find_quote_book(W, quotes, stake_norm)
        dist = quote_distance(W, quotes, dist_norm)
        assert book.profit == pytest.approx(dist.value, abs=1e-8)
        if book.coherent:
            assert not book.stakes.any()
            continue
        positive += 1
        assert stake_norm_value(book.stakes, stake_norm) == pytest.approx(1.0, abs=1e-8)
        # recompute the payoffs by hand: buy at the ask, sell at the bid
        for row, payoff in zip(W, book.payoffs, strict=True):
            by_hand = 0.0
            for s, truth, b, a in zip(book.stakes, row, quotes.bid, quotes.ask, strict=True):
                if s > 0:
                    by_hand += s * (truth - a)
                elif s < 0:
                    by_hand += -s * (b - truth)
            assert payoff == pytest.approx(by_hand, abs=1e-10)
            assert by_hand >= book.profit - 1e-9
    assert positive >= 20


def test_profit_matches_exact_vertex_enumeration(rng):
    checked = 0
    while checked < 60:
        W = random_truth_matrix(rng, 2, int(rng.integers(2, 4)))
        quotes = as_quotes(Quotes(*random_quotes(rng, W.shape[1])))
        exact = box_distance_by_vertices(W, quotes.lower, quotes.upper)
        assert find_quote_book(W, quotes).profit == pytest.approx(exact, abs=1e-9)
        checked += 1


def test_no_random_stake_vector_beats_the_book(rng):
    for _ in range(20):
        W, quotes = random_case(rng)
        m = W.shape[1]
        best = find_quote_book(W, quotes).profit
        u, v = rng.dirichlet(np.full(2 * m, 0.4), size=4000).reshape(4000, 2, m).swapaxes(0, 1)
        payoff = u @ (W - quotes.upper).T + v @ (quotes.lower - W).T
        assert payoff.min(axis=1).max() <= best + 1e-9


def test_euclidean_distance_against_a_nonlinear_solver(rng):
    for _ in range(12):
        W, quotes = random_case(rng, 5)
        k, lo, hi = W.shape[0], quotes.lower, quotes.upper

        def excess(lam, W=W, lo=lo, hi=hi):
            p = W.T @ lam
            return np.maximum(p - hi, 0) - np.maximum(lo - p, 0)

        res = minimize(
            lambda lam: float(np.sum(excess(lam) ** 2)),
            np.full(k, 1 / k),
            jac=lambda lam, W=W: 2 * W @ excess(lam),
            bounds=[(0, 1)] * k,
            constraints={"type": "eq", "fun": lambda lam: lam.sum() - 1},
            method="SLSQP",
            options={"ftol": 1e-15, "maxiter": 500},
        )
        ref = float(np.sqrt(max(res.fun, 0.0)))
        assert quote_distance(W, quotes, "l2").value == pytest.approx(ref, abs=1e-5)


def test_exclusive_outcomes_closed_form(rng):
    names = ["A", "B", "C", "D"]
    for _ in range(40):
        mid = rng.dirichlet(np.ones(4)) * rng.uniform(0.7, 1.3)
        half = rng.uniform(0, 0.08)
        bid, ask = np.clip(mid - half, 0, 1), np.clip(mid + half, 0, 1)
        a = audit(names, quotes=Quotes(bid, ask), given=[exactly_one(names)])
        assert a.book.profit == pytest.approx(exclusive_outcomes_profit(bid, ask), abs=1e-9)


# --- reduction to point forecasts ------------------------------------------------------------


@pytest.mark.parametrize(("stake_norm", "dist_norm"), NORMS)
def test_equal_bid_and_ask_reproduce_the_point_results(rng, stake_norm, dist_norm):
    for _ in range(50):
        W = random_truth_matrix(rng, 3, int(rng.integers(2, 6)))
        q = rng.random(W.shape[1])
        quotes = Quotes(q, q)
        # the quote programs, solved without delegating to the point code
        assert find_quote_book(W, quotes, stake_norm).profit == pytest.approx(
            find_dutch_book(W, q, stake_norm).profit, abs=1e-9
        )
        assert quote_distance(W, quotes, dist_norm).value == pytest.approx(
            coherence_distance(W, q, dist_norm).value, abs=1e-9
        )


def test_audit_with_point_quotes_is_identical_to_the_point_audit(rng):
    fs = ["A", "B", "A & B", "A | B"]
    for _ in range(10):
        q = rng.random(4)
        point, quoted = audit(fs, q), audit(fs, quotes=[float(x) for x in q])
        np.testing.assert_array_equal(point.book.stakes, quoted.book.stakes)
        assert point.book.profit == quoted.book.profit
        assert point.distances == quoted.distances
        assert quoted.quotes is None
        assert (
            extension_bounds(fs[:2], q[:2], "A & B").upper
            == extension_bounds(fs[:2], None, "A & B", quotes=list(q[:2])).upper
        )


# --- behaviour a trader expects --------------------------------------------------------------


def test_a_spread_can_absorb_an_incoherence():
    fs = ["A", "~A"]
    assert not audit(fs, [0.55, 0.52]).coherent
    assert audit(fs, quotes=[(0.45, 0.55), (0.42, 0.52)]).coherent
    a = audit(fs, quotes=[(0.45, 0.47), (0.42, 0.45)])  # both asks sum to 0.92
    assert a.book.profit == pytest.approx(0.04)
    assert [(o.side, o.price) for o in a.book.orders(a.forecasts, fs)] == [
        ("BUY", 0.47),
        ("BUY", 0.45),
    ]
    assert np.isnan(a.forecasts).all()


def test_wider_quotes_never_help_the_bettor(rng):
    for _ in range(30):
        W, quotes = random_case(rng)
        wider = Quotes(np.maximum(quotes.bid - 0.02, 0), np.minimum(quotes.ask + 0.02, 1))
        assert find_quote_book(W, wider).profit <= find_quote_book(W, quotes).profit + 1e-9


def test_profit_is_the_smallest_uniform_widening(rng):
    seen = 0
    while seen < 15:
        W, quotes = random_case(rng)
        t = find_quote_book(W, quotes).profit
        if t < 1e-3:
            continue
        seen += 1
        for change, coherent in ((1e-6, True), (-1e-6, False)):
            box = Quotes(
                np.maximum(quotes.lower - t - change, 0), np.minimum(quotes.upper + t + change, 1)
            )
            assert find_quote_book(W, box).coherent is coherent


def test_a_missing_side_is_a_bid_of_zero_or_an_ask_of_one(rng):
    for _ in range(40):
        W, quotes = random_case(rng)
        filled = Quotes(quotes.lower, quotes.upper)
        assert find_quote_book(W, quotes).profit == pytest.approx(
            find_quote_book(W, filled).profit, abs=1e-9
        )
        book = find_quote_book(W, quotes)
        assert not (book.stakes[np.isnan(quotes.ask)] > 0).any()
        assert not (book.stakes[np.isnan(quotes.bid)] < 0).any()


def test_bookmaker_odds_surebet():
    # best odds of 2.10 on each side of a match without a draw: 1/2.10 + 1/2.10 = 0.952
    price = price_from_decimal_odds(2.10)
    a = audit(["home", "~home"], quotes=[(None, price), (None, price)])
    assert a.book.profit == pytest.approx((1 - 2 / 2.10) / 2)
    cash = sum(o.cost for o in a.book.orders(a.forecasts))
    assert a.book.profit / cash == pytest.approx(0.05)  # 5% on the money staked
    # a single bookmaker with a margin leaves no book
    assert audit(["home", "~home"], quotes=[(None, 1 / 1.9), (None, 1 / 1.9)]).coherent
    for bad in (0.9, 0.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="at least 1"):
            price_from_decimal_odds(bad)


# --- natural extension -----------------------------------------------------------------------


def test_tightest_quotes_match_vertex_enumeration(rng):
    checked = 0
    fs = ["A", "B", "A & B"]
    W = world_space(fs).W
    while checked < 25:
        bid, ask = random_quotes(rng, 3)
        quotes = as_quotes(Quotes(bid, ask))
        if not find_quote_book(W, quotes).coherent:
            with pytest.raises(IncoherentForecastsError):
                coherent_quotes(fs, quotes)
            continue
        tight = coherent_quotes(fs, quotes)
        for j in range(3):
            low, high = range_by_vertices(W, quotes.lower, quotes.upper, W[:, j])
            assert tight.bid[j] == pytest.approx(low, abs=1e-7)
            assert tight.ask[j] == pytest.approx(high, abs=1e-7)
        assert (tight.bid >= quotes.lower - 1e-8).all()
        assert (tight.ask <= quotes.upper + 1e-8).all()
        again = coherent_quotes(fs, Quotes(tight.bid, tight.ask))  # idempotent
        np.testing.assert_allclose(again.bid, tight.bid, atol=1e-7)
        np.testing.assert_allclose(again.ask, tight.ask, atol=1e-7)
        checked += 1


def test_tightest_quotes_are_replication_prices():
    # A costs at most 0.60, B at most 0.30, so nobody pays more than 0.90 for "A or B"
    fs, quotes = ["A", "B", "A | B"], [(0.5, 0.6), (0.2, 0.3), (0.1, 0.99)]
    tight = coherent_quotes(fs, quotes)
    assert tight.widening == 0.0
    np.testing.assert_allclose(tight.bid, [0.5, 0.2, 0.5], atol=1e-8)
    np.testing.assert_allclose(tight.ask, [0.6, 0.3, 0.9], atol=1e-8)
    # selling below the tight bid is an arbitrage for the buyer, selling at it is not
    for ask, coherent in ((0.49, False), (0.50, True)):
        assert audit([*fs, "A | B"], quotes=[*quotes, (None, ask)]).coherent is coherent


def test_quotes_with_a_dutch_book_are_widened_by_the_profit():
    fs, quotes = ["A", "~A"], [(0.45, 0.47), (0.42, 0.45)]
    with pytest.raises(IncoherentForecastsError):
        coherent_quotes(fs, quotes)
    r = coherent_quotes(fs, quotes, widen=True)
    assert r.widening == pytest.approx(0.04)
    np.testing.assert_allclose(r.ask, [0.51, 0.49], atol=1e-6)
    np.testing.assert_allclose(r.bid, [0.51, 0.49], atol=1e-6)
    assert audit(fs, quotes=Quotes(r.bid - 1e-6, r.ask + 1e-6)).coherent


def test_extension_bounds_with_quotes(rng):
    fs, W = ["A", "B"], world_space(["A", "B", "A & B"]).W
    for _ in range(20):
        quotes = as_quotes(Quotes(*random_quotes(rng, 2)))  # two free events never conflict
        b = extension_bounds(fs, None, "A & B", quotes=quotes)
        low, high = range_by_vertices(W[:, :2], quotes.lower, quotes.upper, W[:, 2])
        assert b.lower == pytest.approx(low, abs=1e-8)
        assert b.upper == pytest.approx(high, abs=1e-8)
    with pytest.raises(IncoherentForecastsError):
        extension_bounds(["A", "~A"], None, "B", quotes=[(None, 0.4), (None, 0.5)])
    with pytest.raises(ValueError, match="either forecasts or quotes"):
        extension_bounds(["A"], [0.5], "B", quotes=[(0.1, 0.2)])


# --- column generation -----------------------------------------------------------------------


@pytest.mark.parametrize("norm", ["l1", "linf", "l2"])
def test_column_generation_with_quotes_matches_enumeration(rng, norm):
    atoms = [f"x{i}" for i in range(6)]
    incoherent = 0
    for _ in range(12):
        fs = random_formulas(rng, atoms, 7)
        quotes = Quotes(*random_quotes(rng, 7))
        ref = audit(fs, quotes=quotes, stake_norm=norm, method="enumerate")
        cg = audit(fs, quotes=quotes, stake_norm=norm, method="column-generation")
        assert cg.book.profit == pytest.approx(ref.book.profit, abs=1e-7)
        assert cg.coherent is ref.coherent
        incoherent += not cg.coherent
    assert incoherent >= 3
    with pytest.raises(ValueError, match="either forecasts or quotes"):
        find_dutch_book_cg(["A"], [0.5], quotes=as_quotes([(0.1, 0.2)]))


# --- stacked programs ------------------------------------------------------------------------


@pytest.mark.parametrize("norm", ["linf", "l1"])
def test_stacked_programs_equal_separate_ones(rng, norm, monkeypatch):
    W = world_space(["A", "B", "A & B", "A | C"]).W
    boxes = [as_quotes(Quotes(*random_quotes(rng, 4))) for _ in range(60)]
    lower, upper = np.array([b.lower for b in boxes]), np.array([b.upper for b in boxes])
    single = [quote_distance(W, b, norm).value for b in boxes]
    for limit in (200_000, 500):
        monkeypatch.setattr("dutchbook.batch.MAX_NONZEROS", limit)
        values, stakes = box_distances(W, lower, upper, norm)
        np.testing.assert_allclose(values, single, atol=1e-10)
        # the multipliers are an optimal book: they reach the value in the worst world
        payoff = (
            np.maximum(stakes, 0) @ W.T
            - (np.maximum(stakes, 0) * upper).sum(axis=1, keepdims=True)
            + (np.maximum(-stakes, 0) * lower).sum(axis=1, keepdims=True)
            - np.maximum(-stakes, 0) @ W.T
        )
        np.testing.assert_allclose(payoff.min(axis=1), values, atol=1e-8)
    with pytest.raises(ValueError, match="norm"):
        box_distances(W, lower, upper, "l2")


# --- input validation ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("quotes", "message"),
    [
        ([(0.6, 0.5)], "above the ask"),
        ([(None, None)], "needs a bid"),
        ([(0.1, 1.2)], "outside"),
        ([(0.1, 0.2, 0.3)], "pair"),
        (["0.5"], "pair"),
        ([0.5, 0.5], "expected 1"),
    ],
)
def test_bad_quotes(quotes, message):
    with pytest.raises(ValueError, match=message):
        audit(["A"], quotes=quotes)


def test_forecasts_and_quotes_exclude_each_other():
    with pytest.raises(ValueError, match="either forecasts or quotes"):
        audit(["A"], [0.5], quotes=[(0.4, 0.6)])
    with pytest.raises(ValueError, match="either forecasts or quotes"):
        audit(["A"])


# --- many worlds -----------------------------------------------------------------------------


def test_tightest_quotes_with_generated_worlds_equal_the_full_programs(rng, monkeypatch):
    names = [f"x{i}" for i in range(6)]
    for k in range(6):
        fs = random_formulas(rng, names, 8)
        measure = rng.dirichlet(np.full(world_space(fs).W.shape[0], 0.2))
        mid = np.clip(world_space(fs).W.T @ measure + (k % 2) * rng.normal(0, 0.15, 8), 0, 1)
        quotes = Quotes(np.clip(mid - 0.04, 0, 1), np.clip(mid + 0.04, 0, 1))
        full = coherent_quotes(fs, quotes, widen=True)  # at most 64 worlds: all at once
        monkeypatch.setattr(tighten, "FEW_WORLDS", 0)
        listed = coherent_quotes(fs, quotes, widen=True)
        monkeypatch.setattr(tighten, "ENUMERATION_ATOMS", 0)
        generated = coherent_quotes(fs, quotes, widen=True)
        monkeypatch.undo()
        for other in (listed, generated):
            np.testing.assert_allclose(other.bid, full.bid, atol=1e-8)
            np.testing.assert_allclose(other.ask, full.ask, atol=1e-8)
            assert other.widening == pytest.approx(full.widening, abs=1e-9)


def test_tightest_quotes_and_bounds_for_thirty_outcomes(rng):
    names = [f"x{i}" for i in range(30)]
    share = rng.dirichlet(np.ones(30))
    bid, ask = np.clip(share - 0.01, 0, 1), np.clip(share + 0.01, 0, 1)
    known = [exactly_one(names)]
    tight = coherent_quotes(names, Quotes(bid, ask), given=known)
    low, high = exclusive_outcomes_range(bid, ask)
    np.testing.assert_allclose(tight.bid, low, atol=1e-8)
    np.testing.assert_allclose(tight.ask, high, atol=1e-8)
    b = extension_bounds(names[:29], share[:29], "x28 | x29", given=known)
    assert b.lower == pytest.approx(share[28:].sum(), abs=1e-8)
    assert b.upper == pytest.approx(share[28:].sum(), abs=1e-8)
    assert b.lower_measure @ b.space.W[:, 29] == pytest.approx(b.lower)
    # independent events: the Fréchet bounds
    b = extension_bounds(names[:20], np.full(20, 0.6), "x0 & x1")
    assert (b.lower, b.upper) == (pytest.approx(0.2), pytest.approx(0.6))
    with pytest.raises(IncoherentForecastsError):
        extension_bounds([*names[:20], "x0 & x1"], [0.1] * 20 + [0.5], "x2")


def test_no_bet_on_a_side_that_is_not_quoted():
    """The projection leaves stakes of about 1e-11 there, which have no price."""
    names = [f"e{i}" for i in range(17)]
    fs = [*names, "e0 & e1", "e2 | e3", "e4 -> e5"]
    bid = [None, None, 0.6, 0.6, None, None, 0.28, 0.59, 0.79, None, 0.66, None, 0.4, 0.73]
    bid += [None, 0.28, None, 0.7001, 0.84, None]
    ask = [0.7, 0.76, None, 0.6, 0.43, 0.49, 0.28, 0.59, None, 0.76, 0.66, 0.63, None, 0.73]
    ask += [0.1, 0.28, 0.37, None, None, 0.78]
    a = audit(fs, quotes=list(zip(bid, ask, strict=True)), stake_norm="l2")
    assert a.book.profit == pytest.approx(1e-4 / np.sqrt(2), abs=1e-9)
    assert np.isfinite(a.book.payoffs).all()
    assert a.book.payoffs.min() >= a.book.profit - 1e-14
    assert [o.label for o in a.book.orders(a.forecasts, fs)] == ["e0", "e0 & e1"]


def test_dust_without_a_price_is_dropped():
    W = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    quotes = Quotes(np.array([np.nan, 0.8]), np.array([0.3, np.nan]))
    book = quote_book(W, quotes, np.array([-1e-6, -1.0]), "l1", np.full(4, 0.25), -1.0)
    assert book.stakes.tolist() == [0.0, -1.0]
    np.testing.assert_allclose(book.payoffs, [-0.2, 0.8, -0.2, 0.8])
