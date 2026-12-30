"""Falsify a fixed industry accumulation order. No order is saved or reused.

We compare complete, unchanged small industries with independently reconstructed
20-session returns. Report one count per industry-day, not per stock. Scores
are diagnostic lower bounds on mismatches, never factor predictions.
"""

import argparse
from collections import defaultdict
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

from ashare_daily.common import data_dir, list_partition_dates, partition_path
from audit_l1_market_axis import TARGET, return_panels

FIELD = "ind_dispersion_20"


def welford(returns, orders):
    """Rows of returns are days, rows of orders are permutations of members."""
    n = returns.shape[1]
    mean = np.zeros((len(orders), len(returns)))
    moment = np.zeros_like(mean)
    for count, ids in enumerate(orders.T, start=1):
        x = returns[:, ids].T
        delta = x - mean
        mean += delta / count
        moment += delta * (x - mean)
    return np.sqrt(moment / (n - 1))


def bounds(returns, target, blocks):
    """Check every ordering without recording which order best fit a reference."""
    values = np.asarray(returns, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if (
        values.ndim != 2
        or not 2 <= values.shape[1] <= 7
        or not len(values)
        or target.shape != (len(values),)
        or not np.isfinite(values).all()
        or not np.isfinite(target).all()
        or (target <= 0).any()
    ):
        raise ValueError("Expected complete returns and positive sample deviations")
    orders = np.asarray(list(permutations(range(values.shape[1]))))
    stats = {}
    for label, mask in blocks.items():
        if np.shape(mask) != (len(values),) or np.asarray(mask).dtype != bool:
            raise ValueError("Invalid diagnostic window")
        if np.any(mask):
            stats[label] = [
                np.zeros(len(orders), dtype=int),
                np.ones(int(np.sum(mask)), dtype=bool),
            ]
    for start in range(0, len(orders), 256):
        subset = orders[start : start + 256]
        different = welford(values, subset) != target
        for label, (misses, unreachable) in stats.items():
            errors = different[:, blocks[label]]
            misses[start : start + len(subset)] = errors.sum(axis=1)
            unreachable &= errors.all(axis=0)
    return [
        {
            "window": label,
            "days": len(unreachable),
            "orders": len(misses),
            "code_order": int(misses[0]),
            "min_fixed_order": int(misses.min()),
            "exact_orders": int((misses == 0).sum()),
            "unreachable": int(unreachable.sum()),
        }
        for label, (misses, unreachable) in stats.items()
    ]


def eligible(returns, groups, target):
    if (
        not target.index.is_unique
        or not returns.index.is_unique
        or not groups.index.equals(returns.index)
    ):
        raise ValueError("Invalid industry universe")
    dispersion = target[FIELD]
    lower, upper = dispersion.min(), dispersion.max()
    avg = returns.groupby(groups).mean()
    strength = returns - groups.map(avg)
    for name, ret in returns.groupby(groups):
        if not 4 <= len(ret) <= 7 or not np.isfinite(ret).all():
            continue
        symbols = ret.sort_index().index
        ref = target.reindex(symbols)
        d = ref[FIELD]
        # Skip ambiguous winsorization and groups missing an input or a reference.
        if (
            d.nunique(dropna=False) != 1
            or not lower < d.iloc[0] < upper
            or not ret.reindex(symbols).equals(ref.mom_ret_20d)
        ):
            continue
        yield (
            (name, tuple(symbols)),
            (
                ret.reindex(symbols).to_numpy(),
                d.iloc[0],
                strength.reindex(symbols).equals(ref.ind_strength_20),
            ),
        )


def audit(root, days, split, focus):
    samples = defaultdict(list)
    for day, returns, groups, _ in return_panels(root, days):
        target = pd.read_parquet(
            partition_path(root, TARGET, day),
            columns=["symbol", "mom_ret_20d", "ind_strength_20", FIELD],
        ).set_index("symbol")
        for key, row in eligible(returns, groups, target):
            samples[key].append((day, *row))
    for (industry, symbols), rows in sorted(samples.items()):
        dates, values, target, valid = map(np.array, zip(*rows, strict=True))
        if not np.any(dates >= focus):
            continue
        masks = {
            "prior": dates < split,
            "recent": dates >= split,
            "focus": dates >= focus,
            "recent_strength_exact": (dates >= split) & valid,
        }
        for record in bounds(values, target, masks):
            taken = dates[masks[record["window"]]]
            yield dict(
                industry=industry,
                members=len(symbols),
                start=taken[0],
                end=taken[-1],
                **record,
                symbols=",".join(symbols),
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=data_dir())
    p.add_argument("--start", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--focus", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--report", required=True, type=Path)
    args = p.parse_args()
    days = [
        d
        for d in list_partition_dates(args.data_dir, TARGET)
        if args.start <= d <= args.end
    ]
    if (
        not args.start < args.split < args.focus <= args.end
        or args.report.suffix != ".tsv"
        or not {args.start, args.split, args.focus, args.end}.issubset(days)
    ):
        p.error("Expected increasing session dates and a TSV report")
    report = pd.DataFrame(audit(args.data_dir, days, args.split, args.focus))
    if report.empty:
        p.error("No comparable small industries")
    report.to_csv(args.report, sep="\t", index=False)
    print(
        report.groupby("window")[
            ["days", "code_order", "min_fixed_order", "unreachable"]
        ].sum()
    )


if __name__ == "__main__":
    main()
