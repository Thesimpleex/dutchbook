"""Compare the published headline numbers with those of another ForecastBench snapshot.

The archive offered for download changes. This script audits another copy of it and reports the
pooled numbers three times: for the published snapshot, for its configurations that the other one
also has, and for the other one. It writes the section ``snapshot_comparison`` of
``docs/results.json`` and changes nothing else::

    python scripts/compare_snapshots.py --raw-dir DIR --cache-dir DIR

``DIR`` is a folder with the archive and its manifest, as ``dutchbook forecastbench --raw-dir``
leaves them.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from _common import CACHE, RAW, log, open_snapshot, snapshot_options, update_results
from forecastbench_experiment import included_mask

from dutchbook import benchmark as bm
from dutchbook import forecastbench as fb

HEADLINE = (
    "n_tuples",
    "n_resolved",
    "mean_sum_joint_cells",
    "share_dutch_bookable",
    "mean_arbitrage",
    "mean_arbitrage_after_renorm",
    "share_arbitrage_ge_5pct",
    "share_arbitrage_ge_10pct",
    "share_arbitrage_ge_5pct_after_renorm",
    "share_arbitrage_ge_10pct_after_renorm",
    "brier_raw",
    "brier_projected",
    "brier_renormalised",
    "dominance_violations",
)


def rows_by_key(table: fb.TupleTable, mask: np.ndarray) -> dict[tuple[Any, ...], int]:
    """Row of every tuple; open questions carry the date of the snapshot, here ``"open"``."""
    resolved = table.resolved
    return {
        (
            table.rounds[table.round_idx[i]],
            table.models[table.model_idx[i]],
            str(table.pair[i]),
            str(table.resolution_date[i]) if resolved[i] else "open",
        ): int(i)
        for i in np.where(mask)[0]
    }


def headline(table: fb.TupleTable, metrics: bm.TupleMetrics, mask: np.ndarray) -> dict[str, Any]:
    summary = bm.summarise(table, metrics, mask)
    return {
        "n_models": int(np.unique(table.model_idx[mask]).size),
        **{k: summary[k] for k in HEADLINE},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--raw-dir", type=Path, required=True, help="folder with the other snapshot")
    ap.add_argument("--cache-dir", type=Path, required=True, help="folder for its caches")
    ap.add_argument("--workers", type=int, default=None)
    snapshot_options(ap)
    args = ap.parse_args()
    if not (args.raw_dir / fb.SNAPSHOT_NAME).exists():
        ap.error(f"{args.raw_dir / fb.SNAPSHOT_NAME}: file not found")
    manifest, table = open_snapshot(args)
    other = fb.load_tuples(args.raw_dir, args.cache_dir)
    log(f"{len(table):,} published tuples, {len(other):,} in {args.raw_dir}")
    digests = fb.snapshot_digest(RAW), fb.snapshot_digest(args.raw_dir)
    metrics = bm.cached_metrics(table, list(table.rounds), CACHE, digests[0], args.workers)
    metrics_other = bm.cached_metrics(
        other, list(other.rounds), args.cache_dir, digests[1], args.workers
    )
    mask, mask_other = included_mask(table)[0], included_mask(other)[0]
    shared = [i for i, m in enumerate(table.models) if m in set(other.models)]
    same = mask & np.isin(table.model_idx, shared)
    gone = {table.models[i] for i in np.unique(table.model_idx[mask & ~same])}
    here, there = rows_by_key(table, same), rows_by_key(other, mask_other)
    both = [k for k in there if k in here]
    a, b = np.array([here[k] for k in both]), np.array([there[k] for k in both])
    changed = table.resolved[a] & (table.outcome[a] != other.outcome[b]).any(axis=1)
    update_results(
        "snapshot_comparison",
        {
            "other_snapshot": fb.describe_snapshot(args.raw_dir),
            "last_resolution_date_observed": {
                "published": max(table.resolution_date[table.resolved].tolist()),
                "other": max(other.resolution_date[other.resolved].tolist()),
            },
            "configurations": {
                "only_published": len(gone),
                "only_published_by_variant": dict(
                    Counter(bm.split_model_name(name)[1] for _, name, _ in gone).most_common()
                ),
                "only_other": len({other.models[i] for i in np.unique(other.model_idx[mask_other])})
                - int(np.unique(table.model_idx[same]).size),
            },
            "tuples_of_shared_configurations": {
                "in_both": len(both),
                "only_published": len(here) - len(both),
                "only_other": len(there) - len(both),
                "with_different_forecasts": int((table.q[a] != other.q[b]).any(axis=1).sum()),
                "with_different_outcomes": int(changed.sum()),
            },
            "headline": {
                "published": headline(table, metrics, mask),
                "published_shared_configurations": headline(table, metrics, same),
                "other": headline(other, metrics_other, mask_other),
            },
        },
        own_meta=True,
    )
    log(f"compared {manifest['sha256'][:8]} with {digests[1][:8]}")


if __name__ == "__main__":
    main()
