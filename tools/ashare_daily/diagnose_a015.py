"""Read-only WQ015 audit. Exact tie classes are diagnostics, never predictions."""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from ashare_daily import factor_dictionary as fd

sys.path.insert(0, str(fd.REPO_ROOT))


def integer_ranks(pct):
    """Recover average ranks on one integer scale even if daily counts differ."""
    counts = np.isfinite(pct).sum(axis=1).tolist()
    scale = math.lcm(*(n for n in counts if n))
    return [
        [round(2 * n * x) * (scale // n) if np.isfinite(x) else None for x in row]
        for n, row in zip(counts, pct, strict=True)
    ]


def corr_key(x, y):
    """Exact sign(rho) * rho². Follow the engine's constant-series fallback."""
    pairs = [
        (a, b) for a, b in zip(x, y, strict=True) if a is not None and b is not None
    ]
    n = len(pairs)
    if n < 2:
        return None
    u, v = zip(*pairs, strict=True)
    xx = n * sum(a * a for a in u) - sum(u) ** 2
    yy = n * sum(b * b for b in v) - sum(v) ** 2
    xy = n * sum(a * b for a, b in pairs) - sum(u) * sum(v)
    return Fraction(xy * abs(xy), xx * yy) if xx and yy else Fraction(0)


def tie_groups(x, y, corr):
    """Give each exact tie all the ordinal positions it can occupy."""
    groups = defaultdict(list)
    xs = zip(*integer_ranks(x), strict=True)
    ys = zip(*integer_ranks(y), strict=True)
    for i, (a, b) in enumerate(zip(xs, ys, strict=True)):
        if np.isfinite(corr[i]):
            key = corr_key(a, b)
            if key is None:
                raise ValueError("finite rolling correlation without two paired ranks")
            groups[key].append(i)
    lo = np.full(len(corr), np.nan)
    hi = lo.copy()
    pos = 1
    for key in sorted(groups):
        ids = groups[key]
        lo[ids] = pos
        pos += len(ids)
        hi[ids] = pos - 1
    return groups, lo, hi


def remaining_slots(positions, required):
    """Enumerate one possible contiguous tie per day. Use doubled ordinals."""
    n = len(positions)
    # A crossing from another class would make this block non-contiguous.
    offset = positions - pd.Series(positions).rank().to_numpy()
    if not np.all(offset == offset[0]) or not offset[0].is_integer():
        return
    first = int(offset[0]) + 1
    for width in range(1, n + 1):
        for start in range(1 if width == 1 else n - width + 1):
            slots = [2 * (first + j) for j in range(n)]
            slots[start : start + width] = [2 * (first + start) + width - 1] * width
            pool = Counter(slots)
            pool.subtract(required)
            if min(pool.values()) >= 0:
                yield width, +pool


def zero_solutions(ranks, zero_ids, delta):
    """Keep day three fixed. Unknown symbols can occupy any unused slots."""
    a, b = map(set, zero_ids)
    common = [i for i in a & b if np.isfinite(delta[i])]
    required = [
        [int(2 * ranks[t, i] + delta[i]) for i in ids if np.isfinite(delta[i])]
        for t, ids in enumerate((a - b, b - a))
    ]
    sums = {i: int(2 * (ranks[0, i] + ranks[1, i]) + delta[i]) for i in common}

    def match(left, right, pending):
        if not pending:
            return True
        i, *rest = pending
        for u in left:
            v = sums[i] - u
            if left[u] and right[v]:
                left[u] -= 1
                right[v] -= 1
                found = match(left, right, rest)
                left[u] += 1
                right[v] += 1
                if found:
                    return True
        return False

    # Only a small diagnostic search. Decline large or underconstrained cases.
    if len(common) > 12 or not all(required) or max(len(a), len(b)) > 40:
        return
    pools = [
        remaining_slots(ranks[t, list(ids)], required[t])
        for t, ids in enumerate((a, b))
    ]
    for (w, left), (v, right) in product(*pools):
        order = sorted(common, key=lambda i: sum(sums[i] - u in right for u in left))
        if match(left, right, order):
            yield w, v


def check_permutations(groups, ranks, target, bad, symbols):
    """Check for a joint explanation, with no correction to the input or output."""
    counts = np.isfinite(ranks).sum(axis=1)
    if not bad.any() or not np.all(counts == counts[0]):
        return
    n = int(counts[0])
    delta = np.rint(2 * (-target * n - ranks.sum(axis=0)))
    known = np.isfinite(target)
    if not np.array_equal((delta != 0) & known, bad) or not np.all(
        np.abs((ranks.sum(axis=0) + delta / 2) / n + target)[known] < 1e-5
    ):
        return
    zeros = [g.get(0, []) for g in groups[:2]]
    involved = set(zeros[0]) | set(zeros[1])
    pending = set(np.flatnonzero(bad)) - involved
    print(f"zero_group_errors={len(set(np.flatnonzero(bad)) & involved)}")
    for t, day in enumerate(groups):
        for key, ids in day.items():
            pair = pending.intersection(ids)
            if key and len(pair) == 2:
                i, j = pair
                if delta[i] == -delta[j] == 2 * (ranks[t, j] - ranks[t, i]):
                    print(
                        f"possible_swap day={t + 1} signed_rho_sq={key} "
                        f"{symbols[i]} {symbols[j]}"
                    )
                    pending -= pair
    if not pending and all(zeros):
        widths = list(zero_solutions(ranks, zeros, delta))
        print(f"compatible_zero_tie_widths_days_1_2={widths}")


def read_inputs(panel, universe_days, *, legacy_active_mask=False):
    if legacy_active_mask and universe_days != fd.HISTORY_DAYS:
        raise ValueError("legacy active mask requires the full historical universe")
    with np.load(panel, allow_pickle=False) as data:
        start, keep, close = fd._panel_selection(data, universe_days)
        dates = data["dates"][start:].astype(str)
        symbols = data["symbols"][keep].astype(str)
        variables = {
            k: data["W_" + name][start:, keep]
            for k, name in (("h", "high"), ("l", "low"), ("v", "volume"))
        }
    if len(dates) < 5:
        raise ValueError("need at least five sessions")
    active = fd._rank_mask(dates, close, legacy_active_mask=legacy_active_mask)
    ev = fd._nested_rank_evaluator(variables, active[None, :], symbols, 8)
    x = ev.evaluate("R(h)")[-5:].copy()
    y = ev.evaluate("R(v)")[-5:].copy()
    corr = ev.evaluate("CORR(R(h),R(v),3)")[-3:].copy()
    pred = ev.evaluate("-1 * SUM(R(CORR(R(h),R(v),3)),3)")[-1].astype("f")
    return dates[-3:], symbols, x, y, corr, pred


def audit(panel, reference, universe_days, *, legacy_active_mask=False):
    dates, symbols, x, y, corr, pred = read_inputs(
        panel, universe_days, legacy_active_mask=legacy_active_mask
    )
    col = "feat_wq_a015"
    ref = pd.read_parquet(reference, columns=["symbol", "date", col])
    if (
        ref.empty
        or ref.attrs.get("source") == "self_built_ashare_daily"
        or ref.symbol.duplicated().any()
        or not ref.symbol.isin(symbols).all()
        or not pd.to_datetime(ref.date).dt.strftime("%Y%m%d").eq(dates[-1]).all()
    ):
        raise ValueError("need an independent reference with matching date and symbols")
    target = ref.set_index("symbol")[col].reindex(symbols).to_numpy(dtype=float)
    visible = np.isin(symbols, ref.symbol)
    bad = np.isfinite(pred) & np.isfinite(target) & (pred != target)
    missing = visible & (np.isfinite(pred) != np.isfinite(target))
    print(f"{dates[-1]} rows={len(ref)} missing={missing.sum()} errors={bad.sum()}")
    groups_by_day, midpoints = [], []
    ranks = pd.DataFrame(corr).rank(axis=1).to_numpy()
    for t, date in enumerate(dates):
        groups, lo, hi = tie_groups(x[t : t + 3], y[t : t + 3], corr[t])
        count = sum(map(len, groups.values()))
        if not count:
            raise ValueError(f"{date} has no finite correlations")
        groups_by_day.append(groups)
        midpoints.append((lo + hi) / (2 * count))
        crossed = (ranks[t] < lo) | (ranks[t] > hi)
        print(f"{date} count={count} outside_exact_order={crossed.sum()}")
        for key, ids in groups.items():
            if len(ids) > 1 and bad[ids].any():
                members = " ".join(symbols[ids])
                print(
                    f"  signed_rho_sq={key} ranks={lo[ids[0]]:g}..{hi[ids[0]]:g} {members}"
                )
    exact = -np.sum(midpoints, axis=0).astype("f")
    complete = np.isfinite(exact) & np.isfinite(target)
    print(
        f"complete={complete.sum()} exact_midrank_errors="
        f"{(complete & (exact != target)).sum()}"
    )
    if complete.sum() == len(ref) and not missing.any():
        check_permutations(groups_by_day, ranks, target, bad, symbols)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--universe-days", type=int, default=fd.HISTORY_DAYS)
    parser.add_argument("--legacy-active-mask", action="store_true")
    args = parser.parse_args()
    audit(
        args.panel,
        args.reference,
        args.universe_days,
        legacy_active_mask=args.legacy_active_mask,
    )
