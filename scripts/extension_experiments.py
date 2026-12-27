"""Validation of quotes, background knowledge, weights and conflicts, and the threshold ties.

Writes the section ``extensions`` of ``docs/results.json`` with its own metadata; every other
section stays as it is. The reference solvers live in ``tests/reference.py`` and share no code
with the package.
"""

from __future__ import annotations

import sys

import numpy as np
from _common import CACHE, RAW, ROOT, log, update_results

sys.path.insert(0, str(ROOT / "tests"))

from forecastbench_experiment import included_mask

from dutchbook import (
    ContradictoryKnowledgeError,
    Quotes,
    audit,
    coherent_quotes,
    exactly_one,
    find_dutch_book_cg,
    minimal_conflict,
    repair,
    world_space,
)
from dutchbook import benchmark as bm
from dutchbook import forecastbench as fb
from reference import (
    box_distance_by_vertices,
    exclusive_outcomes_profit,
    random_formulas,
    random_quotes,
    range_by_vertices,
)

SEED = 20261227
ATOMS = ["A", "B", "C"]


def quotes_section(rng: np.random.Generator, n: int) -> dict[str, float]:
    """Profit against quotes and the tightest coherent quotes against vertex enumeration."""
    profit = tight = point = 0.0
    n_book = n_tight = 0
    for _ in range(n):
        fs = random_formulas(rng, ATOMS[:2], int(rng.integers(2, 5)))
        W = world_space(fs).W
        bid, ask = random_quotes(rng, W.shape[1])
        a = audit(fs, quotes=Quotes(bid, ask))
        lo, hi = np.nan_to_num(bid, nan=0.0), np.nan_to_num(ask, nan=1.0)
        profit = max(profit, abs(a.book.profit - box_distance_by_vertices(W, lo, hi)))
        q = rng.random(W.shape[1])
        point = max(
            point, abs(audit(fs, quotes=Quotes(q, q)).book.profit - audit(fs, q).book.profit)
        )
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
        "max_abs_difference_bid_equal_ask_vs_point": point,
        "instances_tightest_quotes": n_tight,
        "max_abs_error_tightest_quotes_vs_vertex_enumeration": tight,
        "exclusive_outcome_instances": n,
        "max_abs_error_exclusive_outcomes_vs_bisection": closed,
    }


def knowledge_section(rng: np.random.Generator, n: int) -> dict[str, float]:
    """Column generation against enumeration, and the guarantee in the admissible worlds."""
    done = contradictions = 0
    cg = 0.0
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
        r = repair(fs, q, given=given)
        W = world_space(fs, given=given).W
        gain = ((W - q) ** 2).sum(1) - ((W - r.repaired) ** 2).sum(1)
        margin = min(margin, float((gain - ((r.repaired - q) ** 2).sum()).min()))
    return {
        "instances": done,
        "contradictions_reported": contradictions,
        "max_abs_difference_column_generation_vs_enumeration": cg,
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
        ok = not audit([fs[j] for j in idx], q[idx]).coherent
        for j in idx:
            rest = [i for i in idx if i != j]
            ok &= not rest or audit([fs[i] for i in rest], q[rest]).coherent
        failures += not ok
    return {"instances": done, "failures": failures}


def threshold_section() -> dict[str, dict[str, float]] | None:
    """Tuples whose profit equals a materiality threshold up to solver precision.

    The published shares compare the solver output with the threshold directly, so such a tuple
    is counted or not depending on the last bits. This section states the effect.
    """
    if not (RAW / fb.SNAPSHOT_NAME).exists():
        log("no snapshot in data/raw: threshold ties skipped")
        return None
    table = fb.load_tuples(RAW, CACHE)
    metrics = bm.cached_metrics(table, list(table.rounds), CACHE, fb.snapshot_digest(RAW))
    mask, _ = included_mask(table)
    out = {}
    for name, x in (("as_stated", metrics.linf[mask]), ("renormalised", metrics.linf_renorm[mask])):
        for t in bm.MATERIAL_THRESHOLDS:
            out[f"{name}_{t:g}"] = {
                "share_published": float((x >= t).mean()),
                "share_counting_all_ties": float((x >= t - 1e-9).mean()),
                "tuples_at_the_threshold": int((np.abs(x - t) < 1e-9).sum()),
            }
    return out


def main() -> None:
    seeds = np.random.SeedSequence(SEED).spawn(4)
    parts = {}
    steps = (
        ("quotes", quotes_section, 1000),
        ("background_knowledge", knowledge_section, 300),
        ("weights", weights_section, 1000),
        ("minimal_conflicts", conflict_section, 500),
    )
    for (name, run, n), seed in zip(steps, seeds, strict=True):
        parts[name] = run(np.random.default_rng(seed), n)
        log(f"{name}: {parts[name]}")
    ties = threshold_section()
    if ties is not None:
        parts["threshold_ties"] = ties
        log(f"threshold ties: {ties}")
    update_results("extensions", {"seed": SEED, **parts}, own_meta=True)


if __name__ == "__main__":
    main()
