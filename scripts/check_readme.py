"""Check that the numbers quoted in the documentation match docs/results.json.

Every expected string is formatted from the results file; the script fails if one of them is
missing from the page that quotes it, which happens when the results change and the text is stale.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any

import numpy as np
from _common import ROOT, load_results

from dutchbook.forecastbench import snapshot_date


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}%"


def comparison(section: dict[str, Any]) -> dict[str, str]:
    """The numbers of the published and of another snapshot, as the page quotes them."""
    everything, one, two = (
        section["headline"][k] for k in ("published", "published_shared_configurations", "other")
    )
    shared, configurations = section["tuples_of_shared_configurations"], section["configurations"]
    assert configurations["only_other"] == shared["only_other"] == 0
    assert shared["with_different_forecasts"] == 0

    def both(key: str, form: Callable[[float], str]) -> str:
        return f"{form(one[key])} and {form(two[key])}"

    out = {
        "sizes of the other archive": f"{section['other_snapshot']['size']:,} bytes",
        "missing configurations": f"{configurations['only_published']} of the "
        f"{everything['n_models']} configurations",
        "shared configurations": f"other {one['n_models']} configurations are in both",
        "tuples of both archives": both("n_tuples", "{:,}".format),
        "resolved of both archives": both("n_resolved", "{:,}".format),
        "missing tuples": f"{shared['only_published']:,} tuples are missing",
        "changed outcomes": f"{shared['with_different_outcomes']:,} have another outcome",
    }
    for key in ("share_arbitrage_ge_5pct", "share_arbitrage_ge_10pct"):
        out[key] = both(key, pct)
        out[f"{key} renormalised"] = both(f"{key}_after_renorm", pct)
    for key in ("mean_arbitrage", "mean_arbitrage_after_renorm"):
        out[f"{key} of both archives"] = both(key, "{:.3f}".format)
    for key in ("brier_raw", "brier_projected"):
        out[f"{key} of both archives"] = both(key, "{:.4f}".format)
    return out


def main() -> int:
    res = load_results()
    fb = res["forecastbench"]
    o = fb["overall"]
    ci = o["ci95"]
    zero = sorted(
        (
            m
            for m in fb["models"]
            if m["variant"] == "zero shot"
            and m["n_tuples"] >= 1000
            and m["share_independence_constructed"] < 0.9
        ),
        key=lambda m: m["mean_arbitrage"],
    )
    mean_arb = np.array([m["mean_arbitrage"] for m in zero])
    renorm = np.array([m["mean_arbitrage_after_renorm"] for m in zero])
    resolved = o["n_resolved"]
    assert o["dominance_violations"] == 0
    assert o["share_projection_worsens"] == 0.0
    expected = {
        "tuples": f"{o['n_tuples']:,} tuples",
        "configurations": f"{o['n_models']} model configurations",
        "resolved": f"{resolved:,}",
        "rounds": f"{o['n_rounds']} rounds",
        "sum of cells": f"{o['mean_sum_joint_cells']:.2f}",
        "mean arbitrage": f"**{o['mean_arbitrage']:.3f}**",
        "mean arbitrage ci": f"{ci['mean_arbitrage']['ci95'][0]:.3f} to "
        f"{ci['mean_arbitrage']['ci95'][1]:.3f}",
        "renormalised mean": f"**{o['mean_arbitrage_after_renorm']:.3f}**",
        "renormalised ci": f"{ci['mean_arbitrage_after_renorm']['ci95'][0]:.3f} to "
        f"{ci['mean_arbitrage_after_renorm']['ci95'][1]:.3f}",
        "bookable": pct(o["share_dutch_bookable"], 2),
        "5pct": pct(o["share_arbitrage_ge_5pct"]),
        "5pct ci": f"{pct(ci['share_arbitrage_ge_5pct']['ci95'][0])} to "
        f"{pct(ci['share_arbitrage_ge_5pct']['ci95'][1])}",
        "10pct": pct(o["share_arbitrage_ge_10pct"]),
        "5pct renormalised": pct(o["share_arbitrage_ge_5pct_after_renorm"]),
        "5pct renormalised ci": f"{pct(ci['share_arbitrage_ge_5pct_after_renorm']['ci95'][0])} to "
        f"{pct(ci['share_arbitrage_ge_5pct_after_renorm']['ci95'][1])}",
        "10pct renormalised": pct(o["share_arbitrage_ge_10pct_after_renorm"]),
        "brier raw": f"**{o['brier_raw']:.4f}**",
        "brier projected": f"**{o['brier_projected']:.4f}**",
        "brier renormalised": f"{o['brier_renormalised']:.4f}",
        "brier gain": f"gain {ci['brier_gain_projection']['mean']:.4f}",
        "brier gain ci": f"{ci['brier_gain_projection']['ci95'][0]:.4f} to "
        f"{ci['brier_gain_projection']['ci95'][1]:.4f}",
        "cells raw": f"{o['brier_cells_raw']:.4f}",
        "cells projected": f"{o['brier_cells_projected']:.4f}",
        "cells worsen": pct(o["share_cells_worsen_under_projection"]),
        "renormalisation worsens": pct(o["share_renormalisation_worsens"]),
        "projection worsens": "in none",
        "zero shot count": f"{len(zero)} zero-shot configurations",
        "zero shot min": f"{mean_arb.min():.3f} ({zero[0]['model'].replace(' (zero shot)', '')}",
        "zero shot max": f"{mean_arb.max():.3f} ({zero[-1]['model'].replace(' (zero shot)', '')}",
        "zero shot median": f"median of {np.median(mean_arb):.3f}",
        "renormalised range": f"between {renorm.min():.3f} and {renorm.max():.3f}",
        "rounding raw": pct(fb["rounding_note"]["share_arbitrage_below_0.005"]),
        "rounding renormalised": pct(
            fb["rounding_note"]["share_arbitrage_below_0.005_after_renorm"]
        ),
        "download date": fb["snapshot"]["downloaded"],
        "snapshot date": f"snapshot of {snapshot_date(fb['snapshot'])}",
        "last resolution": fb["data_vintage"]["last_resolution_date_observed"],
        "hero sum": f"{fb['hero_tuple']['sum_joint_cells']:.2f}",
        "violations": f"{o['n_tuples']:,} tuples and each of its four",
    }
    pw = res["pairwise_graphs"]["configurations"].values()
    forests = sum(c["forests"]["components"] for c in pw)
    cyclic = sum(c["with_cycles"]["components"] for c in pw)
    bad = sum(c["with_cycles"]["globally_incoherent"] for c in pw)
    skipped = sum(c["components_skipped_over_max_atoms"] for c in pw)
    assert sum(c["forests"]["globally_incoherent"] for c in pw) == 0
    expected.update(
        {
            "pairwise components": f"{forests + cyclic:,} components with at most "
            f"{res['pairwise_graphs']['max_atoms_per_component']} questions",
            "pairwise skipped": f"{skipped} larger components",
            "pairwise forests": f"**{forests:,} components that are trees admit no Dutch book "
            "at all**",
            "pairwise cycles": f"**{bad} of the {cyclic} components with a cycle "
            f"({pct(bad / cyclic)})**",
            "pairwise max profit": "up to "
            f"{max(c['with_cycles']['max_global_profit'] for c in pw):.3f}",
        }
    )
    expected.update(comparison(res["snapshot_comparison"]))
    ext = res["extensions"]
    ties = fb["thresholds"]["tuples_exactly_at"]
    expected["ties"] = (
        f"{ties['0.05']:,} lie exactly at 5% as stated and {ties['0.05_after_renorm']:,} after "
        "renormalising"
    )
    val, quotes = res["validation"], ext["quotes"]
    knowledge, conflicts = ext["background_knowledge"], ext["minimal_conflicts"]
    assert conflicts["failures"] == 0
    many = ext["generated_worlds"]
    assert many["false_dutch_books_euclidean_stakes"] == 0
    errors = [
        many[f"max_abs_error_{kind}_exclusive_outcomes"] for kind in ("profit", "tightest_quotes")
    ]
    assert ext["weights"]["max_abs_difference_weights_of_one_vs_none"] == 0.0
    worse = ext["weights"]["instances_where_the_unweighted_score_rises_in_some_world"]
    shared = res["snapshot_comparison"]["headline"]["other"]["n_models"]
    readme = {
        "tuples": expected["tuples"],
        "configurations": expected["configurations"],
        "resolved": expected["resolved"],
        "rounds": expected["rounds"],
        "sum of cells": expected["sum of cells"],
        "zero shot count": f"{len(zero)} zero-shot configurations",
        **{
            k: expected[k]
            for k in (
                "mean arbitrage",
                "mean arbitrage ci",
                "renormalised mean",
                "renormalised ci",
                "bookable",
                "5pct",
                "5pct renormalised",
                "brier raw",
                "brier projected",
                "brier renormalised",
                "brier gain",
                "brier gain ci",
                "renormalisation worsens",
                "violations",
                "download date",
                "snapshot date",
                "missing configurations",
            )
        },
        "shared configurations": f"The {shared} configurations in both archives",
        "duality": f"{val['random_instances']:,} instances: largest difference "
        f"{max(val['max_abs_duality_error'].values()):.1e}",
        "projection": f"{val['projection_instances_vs_brute_force']:,} instances against exact "
        f"enumeration: largest difference {val['max_abs_error_projection_vs_brute_force']:.1e}",
        "bid equal to ask": f"{quotes['instances']:,} instances: largest difference "
        f"{max(quotes['max_abs_difference_bid_equal_ask_vs_point_program'].values()):.1e}",
        "quotes": f"{quotes['instances']:,} instances against vertex enumeration: largest "
        f"difference {quotes['max_abs_error_profit_vs_vertex_enumeration']:.1e}",
        "knowledge": f"{knowledge['instances']} instances, with listed and with generated worlds: "
        f"largest difference {knowledge['max_abs_error_vs_reference_program']:.1e}",
        "generated": f"{many['instances']} instances with a known answer: no false Dutch book; "
        f"largest error of profit and tightest quotes {max(errors):.1e}",
        "conflicts": f"Conflicts, {conflicts['instances']} instances",
        "weights": f"In {worse} of {ext['weights']['instances']:,} random instances",
    }
    missing = 0
    for name, wanted in (("README.md", readme), ("docs/forecastbench.md", expected)):
        text = " ".join((ROOT / name).read_text(encoding="utf-8").split())
        for k, v in wanted.items():
            if v not in text:
                missing += 1
                print(f"missing in {name}: {k}: {v!r}")
        print(f"{name}: {len(wanted)} quoted numbers checked")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
