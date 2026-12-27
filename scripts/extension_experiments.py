"""Validation of quotes, background knowledge, weights, conflicts and generated worlds.

Writes the section ``extensions`` of ``docs/results.json`` with its own metadata; every other
section stays as it is. The reference solvers live in ``tests/reference.py`` and share no code
with the package.
"""

from __future__ import annotations

import sys

import numpy as np
from _common import ROOT, log, update_results

sys.path.insert(0, str(ROOT / "tests"))

from dutchbook import (
    ContradictoryKnowledgeError,
    Quotes,
    audit,
    coherent_quotes,
    exactly_one,
    find_dutch_book,
    find_dutch_book_cg,
    minimal_conflict,
    repair,
    world_space,
)
from dutchbook.quotes import find_quote_book
from reference import (
    box_distance_by_lp,
    box_distance_by_vertices,
    exclusive_outcomes_profit,
    exclusive_outcomes_range,
    predicate,
    random_formulas,
    random_quotes,
    range_by_vertices,
    truth_table,
)

SEED = 20261227
ATOMS = ["A", "B", "C"]


def quotes_section(rng: np.random.Generator, n: int) -> dict[str, float]:
    """Profit against quotes and the tightest coherent quotes against vertex enumeration."""
    profit = tight = 0.0
    point = {"l1": 0.0, "linf": 0.0, "l2": 0.0}
    n_book = n_tight = 0
    for _ in range(n):
        fs = random_formulas(rng, ATOMS[:2], int(rng.integers(2, 5)))
        W = truth_table(2, [predicate(f, ATOMS[:2]) for f in fs])
        bid, ask = random_quotes(rng, W.shape[1])
        a = audit(fs, quotes=Quotes(bid, ask))
        lo, hi = np.nan_to_num(bid, nan=0.0), np.nan_to_num(ask, nan=1.0)
        profit = max(profit, abs(a.book.profit - box_distance_by_vertices(W, lo, hi)))
        q = rng.random(W.shape[1])
        for norm in point:  # the program for quotes against the one for single forecasts
            quoted, single = find_quote_book(W, Quotes(q, q), norm), find_dutch_book(W, q, norm)
            point[norm] = max(point[norm], abs(quoted.profit - single.profit))
        if not a.coherent:
            n_book += 1
            continue
        n_tight += 1
        got = coherent_quotes(fs, Quotes(bid, ask))
        for j in range(W.shape[1]):
            ref = range_by_vertices(W, lo, hi, W[:, j])
            assert ref is not None
            tight = max(tight, abs(got.bid[j] - ref[0]), abs(got.ask[j] - ref[1]))
    closed = 0.0
    for _ in range(n):
        k = int(rng.integers(2, 9))
        names = [f"x{i}" for i in range(k)]
        bid, ask = random_quotes(rng, k)
        a = audit(names, quotes=Quotes(bid, ask), given=[exactly_one(names)])
        lo, hi = np.nan_to_num(bid, nan=0.0), np.nan_to_num(ask, nan=1.0)
        closed = max(closed, abs(a.book.profit - exclusive_outcomes_profit(lo, hi)))
    return {
        "instances": n,
        "instances_with_a_dutch_book": n_book,
        "max_abs_error_profit_vs_vertex_enumeration": profit,
        "max_abs_difference_bid_equal_ask_vs_point_program": point,
        "instances_tightest_quotes": n_tight,
        "max_abs_error_tightest_quotes_vs_vertex_enumeration": tight,
        "exclusive_outcome_instances": n,
        "max_abs_error_exclusive_outcomes_vs_bisection": closed,
    }


def knowledge_section(rng: np.random.Generator, n: int) -> dict[str, float]:
    """Both methods against a truth table of its own, and the guarantee in the admissible worlds."""
    done = contradictions = 0
    cg = reference = 0.0
    margin = np.inf
    while done < n:
        fs = random_formulas(rng, ATOMS, int(rng.integers(2, 6)))
        given = random_formulas(rng, ATOMS, int(rng.integers(1, 3)))
        q = rng.random(len(fs))
        try:
            a = audit(fs, q, given=given)
        except ContradictoryKnowledgeError:
            contradictions += 1
            continue
        done += 1
        book = find_dutch_book_cg(fs, q, given=given).book
        cg = max(cg, abs(book.profit - a.book.profit))
        table = truth_table(
            3, [predicate(f, ATOMS) for f in fs], [predicate(f, ATOMS) for f in given]
        )
        expected = box_distance_by_lp(table, q, q)
        reference = max(reference, abs(a.book.profit - expected), abs(book.profit - expected))
        r = repair(fs, q, given=given)
        W = world_space(fs, given=given).W
        gain = ((W - q) ** 2).sum(1) - ((W - r.repaired) ** 2).sum(1)
        margin = min(margin, float((gain - ((r.repaired - q) ** 2).sum()).min()))
    return {
        "instances": done,
        "contradictions_reported": contradictions,
        "max_abs_difference_column_generation_vs_enumeration": cg,
        "max_abs_error_vs_reference_program": reference,
        "min_dominance_margin_admissible_worlds": margin,
    }


def weights_section(rng: np.random.Generator, n: int) -> dict[str, float]:
    """The guarantee in the weighted Brier score, and equal weights against no weights."""
    margin, equal = np.inf, 0.0
    worse = 0
    for _ in range(n):
        fs = random_formulas(rng, ATOMS, int(rng.integers(2, 6)))
        q, w = rng.random(len(fs)), rng.uniform(0.1, 10.0, len(fs))
        r = repair(fs, q, weights=w)
        W = r.space.W
        gain = ((W - q) ** 2 @ w) - ((W - r.repaired) ** 2 @ w)
        margin = min(margin, float((gain - (r.repaired - q) ** 2 @ w).min()))
        plain = ((W - q) ** 2).sum(1) - ((W - r.repaired) ** 2).sum(1)
        worse += bool((plain < -1e-9).any())
        same = repair(fs, q, weights=np.ones(len(fs))).repaired - repair(fs, q).repaired
        equal = max(equal, float(np.abs(same).max()))
    return {
        "instances": n,
        "min_dominance_margin_weighted_brier": margin,
        "instances_where_the_unweighted_score_rises_in_some_world": worse,
        "max_abs_difference_weights_of_one_vs_none": equal,
    }


def _profit(fs: list[str], q: np.ndarray, part: list[int]) -> float:
    """Guaranteed profit against some of the forecasts, without code of the package."""
    if not part:
        return 0.0
    table = truth_table(len(ATOMS), [predicate(fs[j], ATOMS) for j in part])
    return box_distance_by_lp(table, q[part], q[part])


def conflict_section(rng: np.random.Generator, n: int) -> dict[str, int]:
    """Every reported conflict is incoherent and every proper part of it is coherent."""
    done = failures = 0
    while done < n:
        fs = random_formulas(rng, ATOMS, int(rng.integers(3, 8)))
        q = np.round(rng.random(len(fs)), 2)
        if audit(fs, q).coherent:
            continue
        done += 1
        idx = list(minimal_conflict(fs, q))
        ok = _profit(fs, q, idx) > 1e-9
        for j in idx:
            ok &= _profit(fs, q, [i for i in idx if i != j]) <= 1e-9
        failures += not ok
    return {"instances": done, "failures": failures}


def generated_section(rng: np.random.Generator, n: int) -> dict[str, float]:
    """17 to 25 events, where worlds are generated: cases with a known answer.

    Independent events are coherent with any forecasts, so no book may be found and a repair,
    weighted or not, must not move them. For exactly one of many outcomes the tightest quotes
    have a closed form.
    """
    false_books = 0
    moved = tight = profit = 0.0
    for _ in range(n):
        k = int(rng.integers(17, 26))
        names = [f"x{i}" for i in range(k)]
        q = np.round(rng.random(k), 2)
        false_books += not audit(names, q, stake_norm="l2").coherent
        weights = 10.0 ** rng.uniform(0, 5, k)
        for w in (None, weights):
            moved = max(moved, float(np.abs(repair(names, q, weights=w).repaired - q).max()))
        known = [exactly_one(names)]
        point = np.round(q / 10, 3)
        found = audit(names, point, given=known).book.profit
        profit = max(profit, abs(found - exclusive_outcomes_profit(point, point)))
        share = rng.dirichlet(np.ones(k))
        half = rng.uniform(0, 0.02, k)
        bid, ask = np.clip(share - half, 0, 1), np.clip(share + half, 0, 1)
        got = coherent_quotes(names, Quotes(bid, ask), given=known)
        low, high = exclusive_outcomes_range(bid, ask)
        tight = max(tight, np.abs(got.bid - low).max(), np.abs(got.ask - high).max())
    return {
        "instances": n,
        "false_dutch_books_euclidean_stakes": false_books,
        "max_change_of_coherent_forecasts_by_repair": moved,
        "max_abs_error_profit_exclusive_outcomes": profit,
        "max_abs_error_tightest_quotes_exclusive_outcomes": float(tight),
    }


def main() -> None:
    seeds = np.random.SeedSequence(SEED).spawn(5)
    parts = {}
    steps = (
        ("quotes", quotes_section, 1000),
        ("background_knowledge", knowledge_section, 300),
        ("weights", weights_section, 1000),
        ("minimal_conflicts", conflict_section, 500),
        ("generated_worlds", generated_section, 100),
    )
    for (name, run, n), seed in zip(steps, seeds, strict=True):
        parts[name] = run(np.random.default_rng(seed), n)
        log(f"{name}: {parts[name]}")
    update_results("extensions", {"seed": SEED, **parts}, own_meta=True)


if __name__ == "__main__":
    main()
