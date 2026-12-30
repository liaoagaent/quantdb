"""Estimate small membership changes from TDX board quotes, for audits only.

Require a unique solution among one- and two-stock changes. Optionally try
three changes only when neither simpler case fits. Larger changes and
untraded constituents are not identifiable by this test. Price and size
rounding applies only to vendor inputs. No factor values enter this module.
"""

from itertools import combinations_with_replacement

import numpy as np
import pandas as pd

# TDX broadcasts rounded board totals. The tolerance is for those inputs only.
_QUOTE_RESOLUTION = 1e-6


def _candidates(x, delta, limit):
    """Find signed one- or two-row sums matching volume, cash and both counts."""
    volume = x[:, 0]
    for i in np.flatnonzero(abs(volume - delta[0]) < limit[0]):
        if abs(x[i, 1] - delta[1]) < limit[1] and np.array_equal(x[i, 2:], delta[2:]):
            yield (i,)
    order = volume.argsort()
    sorted_volume = volume[order]
    residual = delta[0] - volume
    left = sorted_volume.searchsorted(residual - limit[0])
    right = sorted_volume.searchsorted(residual + limit[0], side="right")
    for i in np.flatnonzero(right > left):
        for j in order[left[i] : right[i]]:
            if i >= j:
                continue
            diff = x[i] + x[j] - delta
            if (abs(diff[:2]) < limit).all() and (diff[2:] == 0).all():
                yield (i, j)


def _triples(x, delta, limit):
    """Partition by signed breadth before looking up the third stock by volume."""
    if np.abs(delta[2:]).sum() > 3:
        return
    groups = {}
    for up, down in ((1, 0), (-1, 0), (0, 1), (0, -1), (0, 0)):
        rows = np.flatnonzero((x[:, 2] == up) & (x[:, 3] == down))
        if len(rows):
            groups[up, down] = rows
    # Iterate pairs from the two smaller buckets. Bound peak memory even if
    # all members have the same price direction.
    keys = sorted(groups, key=lambda k: len(groups[k]))
    for a, b, c in combinations_with_replacement(keys, 3):
        if not np.array_equal(np.sum([a, b, c], axis=0), delta[2:]):
            continue
        first, second, third = groups[a], groups[b], groups[c]
        order = third[x[third, 0].argsort()]
        volumes = x[order, 0]
        for start in range(0, len(first), 32):
            left = first[start : start + 32]
            target = delta[0] - x[left, 0, None] - x[second, 0]
            lo = volumes.searchsorted(target - limit[0])
            hi = volumes.searchsorted(target + limit[0], side="right")
            for s, t in zip(*np.nonzero(hi > lo), strict=True):
                i, j = left[s], second[t]
                if a == b and i >= j:
                    continue
                for k in order[lo[s, t] : hi[s, t]]:
                    if b == c and j >= k:
                        continue
                    if (abs(x[i, :2] + x[j, :2] + x[k, :2] - delta[:2]) < limit).all():
                        yield tuple(sorted((i, j, k)))


def estimate_changes(members, stock, change, bars, close, *, protected, triples=False):
    """Recheck all non-formula boards, retaining the original on ambiguity."""
    if (
        not stock.index.is_unique
        or not stock.index.equals(change.index)
        or not bars.index.is_unique
        or not close.index.is_unique
        or not bars.index.equals(close.index)
        or not close.time.eq(1500).all()
        or not change.columns.is_unique
        or 1500 not in change
        or members.duplicated(["SectorCode", "Symbol"]).any()
    ):
        raise ValueError("Invalid board inputs")
    active = stock.volume.gt(0) & stock.amount.gt(0)
    # An absent 15:00 mark is not evidence of an unchanged price.
    live = change[1500]
    raw = pd.DataFrame(
        {
            "volume": stock.volume.astype(float) / 100,
            "amount": stock.amount.astype(float) * 10000,
            "up": live.gt(0),
            "down": live.lt(0),
        }
    )
    quotes = bars[["volume", "amount"]].join(close[["up", "down"]])
    if (
        not np.isfinite(quotes).all().all()
        or not np.isfinite(raw.loc[active]).all().all()
    ):
        raise ValueError("Non-finite board inputs")
    counts = quotes[["up", "down"]]
    if counts.lt(0).any().any() or counts.mod(1).ne(0).any().any():
        raise ValueError("Invalid closing breadth")
    universe = raw[active & live.notna()]
    x = universe.to_numpy(dtype=float)
    by_board = members.groupby("SectorCode")
    totals = raw.reindex(members.Symbol).groupby(members.SectorCode.values).sum()
    changes, audit = {}, []
    for code, frame in by_board:
        if code in protected or code not in quotes.index:
            continue
        quote = quotes.loc[code].to_numpy(dtype=float)
        delta = quote - totals.loc[code].to_numpy(dtype=float)
        limit = quote[:2] * _QUOTE_RESOLUTION
        if (limit <= 0).any() or (abs(delta[:2]) < limit).all():
            continue
        inside = universe.index.isin(frame.Symbol)
        signs = np.where(inside, -1, 1)
        values = x * signs[:, None]
        possible = _candidates(values, delta, limit)
        match = next(possible, None)
        if next(possible, None) is not None:
            continue
        if triples and match is None:
            # The larger search has many accidental matches. Require tighter
            # agreement (float32 precision plus one board lot for volume).
            precision = np.minimum(limit, quote[:2] * 1e-7 + [1.0, 0.0])
            larger = _triples(values, delta, precision)
            match = next(larger, None)
            if next(larger, None) is not None:
                continue
        if match is None:
            continue
        flip = set(universe.index[list(match)])
        before = set(frame.Symbol)
        after = sorted(before ^ flip)
        if not after:
            continue
        changes[code] = pd.DataFrame(
            {
                "SectorCode": code,
                "SectorName": frame.SectorName.iloc[0],
                "Symbol": after,
            }
        )
        audit.append(
            {
                "code": code,
                "sector": frame.SectorName.iloc[0],
                "before": len(before),
                "after": len(after),
                "added": ",".join(sorted(flip - before)),
                "removed": ",".join(sorted(flip & before)),
            }
        )
    revised = pd.concat(
        [members[~members.SectorCode.isin(changes)], *changes.values()],
        ignore_index=True,
    )
    return revised, pd.DataFrame(
        audit, columns=["code", "sector", "before", "after", "added", "removed"]
    )
