"""Estimate TDX lunch timing intervals from in-memory packet observations.

The inputs contain only packet availability and clock metadata. These functions
perform no file access and do not decide which frames to change.
"""

import numpy as np

MINUTES = np.arange(20, 60)
GRID = np.arange(1001)
FIRST_1253 = 1000
LAST_1253 = 2000
WIDTH_1253 = 7000
WIDTH_1255 = 15000


def bounds_1253(marks, minute):
    """Intersect votes across active sets, channel omissions and all tied starts."""
    if minute not in MINUTES:
        raise ValueError("Invalid control minute")
    # Use 16 neighbours, shifting the window back near the afternoon open.
    # The actual 12:53 test uses 12:43 through 12:59 except 12:53 itself.
    start = min(minute - 10, 43)
    controls = [m for m in range(start, start + 17) if m != minute]
    sample = marks[marks.joint.between(FIRST_1253, LAST_1253 + WIDTH_1253 - 1)]
    if sample.empty:
        return None
    reports = sample[[minute, *controls]]
    if reports.isna().any().any() or not all(
        t == np.dtype(bool) for t in reports.dtypes
    ):
        raise ValueError("Expected boolean observations")
    seen = reports.to_numpy()
    present, neighbours = seen[:, 0], seen[:, 1:]
    counts = neighbours.sum(axis=1)
    # The central criterion is >=8/16. Perturb by one observation in both
    # directions and drop each control minute in turn (>=8/15).
    voters = np.vstack(
        [counts >= 7, counts >= 8, counts >= 9, counts - neighbours.T >= 8]
    )
    ch = sample.channel.to_numpy()
    channels = np.unique(ch)
    if len(channels) < 3:
        return None
    membership = channels[:, None] == ch
    support = np.any((voters & present)[:, None, :] & membership, axis=2)
    if np.any(support.sum(axis=1) < 3):
        return None
    keep = np.vstack([np.ones(len(sample), dtype=bool), ~membership])
    masks = (voters[:, None, :] & keep).reshape(-1, len(sample))
    t = sample.joint.to_numpy(dtype=np.int64)
    # At integer milliseconds the half-open window changes only just after
    # crossing a quote at either end. Include both ends of every flat region.
    grid = np.unique(
        np.r_[FIRST_1253, LAST_1253, t, t + 1, t - WIDTH_1253, t - WIDTH_1253 + 1]
    )
    grid = grid[(grid >= FIRST_1253) & (grid <= LAST_1253)]
    within = ((t[:, None] >= grid) & (t[:, None] < grid + WIDTH_1253)).astype(np.int64)
    total = masks @ within
    if np.any(total < 5):
        return None
    hits = (masks & present) @ within
    j = np.argmin(hits / total, axis=1)
    row = np.arange(len(j))
    tied = hits * total[row, j, None] == total * hits[row, j, None]
    optima = grid[tied.any(axis=0)]
    return int(optima[0]), int(optima[-1])


def bounds_1255(marks, minute):
    """Minimize the reported fraction. Keep ALL equal optima, including outages."""
    sample = marks[marks.joint.between(0, 15999)]
    if sample.loc[sample[minute], "channel"].nunique() < 3:
        return None

    def count(t):
        v = np.sort(t)
        return v.searchsorted(GRID + 15000) - v.searchsorted(GRID)

    best = []
    for omit in [None, *sample.channel.unique()]:
        part = sample if omit is None else sample[sample.channel.ne(omit)]
        counts = count(part.joint)
        hits = count(part.joint[part[minute]])
        if np.any(counts == 0):
            return None
        j = int(np.argmin(hits / counts))
        tied = GRID[hits * counts[j] == counts * hits[j]]
        best.extend([int(tied[0]), int(tied[-1])])
    return min(best), max(best)


def edge_bounds(marks, minute):
    """Maximize the contrast between complementary edges for all channel folds.

    An observation before the proposed start should survive at the first
    edge and be missing at the last. Counts on the two sides can differ, so
    compare fractions. Take the union of all optimal starts across voters.
    """
    if minute not in range(60):
        raise ValueError("Invalid control minute")
    edges = marks[marks.joint.between(0, 999) | marks.joint.between(15000, 15999)]
    if edges.empty:
        return None
    data = edges[list(range(minute - 10, minute + 1))]
    if data.isna().any().any() or not all(t == np.dtype(bool) for t in data.dtypes):
        raise ValueError("Expected boolean observations")
    seen = data.to_numpy()
    present = seen[:, -1]
    past = seen[:, :-1].sum(axis=1)
    ms = edges.joint.to_numpy()
    first = ms < 1000
    channel = edges.channel.to_numpy()
    if any(len(np.unique(channel[present & side])) < 3 for side in (first, ~first)):
        return None
    # Raw presence, departure from the prior ten beats, historical weighting,
    # and the subset that was visible on at least half of those beats.
    votes = np.stack(
        [present, 10 * present - past, past * present, present & (past >= 5)]
    ).astype(np.int64)
    offset = ms % 15000
    grid = np.unique(np.r_[0, 1000, offset, offset + 1])
    earlier = (offset[:, None] < grid).astype(np.int64)
    lo, hi = 1000, 0
    for omit in [None, *np.unique(channel)]:
        keep = np.ones(len(ms), dtype=bool) if omit is None else channel != omit
        n_first, n_last = (keep & first).sum(), (keep & ~first).sum()
        # Multiplying by both denominators preserves ties exactly.
        weights = keep * np.where(first, n_last, -n_first)
        score = (votes * weights) @ earlier
        tied = (score == score.max(axis=1, keepdims=True)).any(axis=0)
        lo, hi = min(lo, int(grid[tied][0])), max(hi, int(grid[tied][-1]))
    return lo, hi


def envelopes(marks, channels, today, recent, older):
    """One start envelope per minute, including all three historical votes.

    Use the same instruments for both lags. Compare current presence to the
    previous two sessions' mean, a 2:1 recency-weighted mean, and the union of
    their reports. Work with counts so equal optima survive floating rounding.
    """
    data = (today, recent, older)
    if any(a.shape != today.shape or a.dtype != np.dtype(bool) for a in data):
        raise ValueError("Expected matching boolean observations")
    if (
        today.ndim != 2
        or marks.shape != (len(today),)
        or channels.shape != marks.shape
        or not np.issubdtype(marks.dtype, np.integer)
        or np.any((marks < 0) | (marks >= 16000))
        or np.any(channels <= 0)
    ):
        raise ValueError("Invalid phase sample")
    out = [None] * today.shape[1]
    peers = np.unique(channels)
    if len(peers) < 3:
        return out
    # Only time slots are compared. Do not silently interpret a stock absent
    # from an earlier inventory as a missing quote.
    support = np.stack([(recent | older)[channels == c].any(axis=0) for c in peers])
    valid = (support.sum(axis=0) >= 3) & recent.any(axis=0) & older.any(axis=0)
    if not valid.any():
        return out
    order = np.argsort(marks, kind="stable")
    t = marks[order]
    channel = channels[order]
    now, a, b = [v[order].astype(np.int64) for v in data]
    values = np.stack(
        [2 * now - a - b, 3 * now - 2 * a - b, now - np.maximum(a, b)], axis=2
    )
    # Endpoints of all constant regions in an integer-ms half-open scan.
    grid = np.unique(np.r_[0, 1000, t, t + 1, t - WIDTH_1255, t - WIDTH_1255 + 1])
    grid = grid[(grid >= 0) & (grid <= 1000)]
    left, right = t.searchsorted(grid), t.searchsorted(grid + WIDTH_1255)
    lo = np.full(today.shape[1], 1000)
    hi = np.zeros(today.shape[1], dtype=int)
    for drop in [None, *peers]:
        use = np.ones(len(t), dtype=bool) if drop is None else channel != drop
        counts = np.r_[0, use.cumsum()]
        n = counts[right] - counts[left]
        if np.any(n == 0):
            return out
        prefix = np.concatenate(
            [np.zeros_like(values[:1]), (values * use[:, None, None]).cumsum(axis=0)]
        )
        sums = prefix[right] - prefix[left]
        j = np.argmin(sums / n[:, None, None], axis=0)
        optimum = np.take_along_axis(sums, j[None, :, :], axis=0)
        tied = (sums * n[j] == optimum * n[:, None, None]).any(axis=2)
        lo = np.minimum(lo, grid[tied.argmax(axis=0)])
        hi = np.maximum(hi, grid[-1 - tied[::-1].argmax(axis=0)])
    for i in np.flatnonzero(valid):
        out[i] = int(lo[i]), int(hi[i])
    return out
