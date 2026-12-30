"""Recover residual shares in TDX lot snapshots using same-day order events."""

from __future__ import annotations

import numpy as np
import pandas as pd

_TOTALS = ("total_volume_shares", "total_bid_volume_shares", "total_ask_volume_shares")


def _own_best(prices, order_rows, delta, own, bid):
    """Resolve Shenzhen U orders at the same side's best resting price."""
    grid, levels = np.unique(prices, return_inverse=True)
    levels = levels.ravel()
    book = np.zeros(len(grid), dtype=np.int64)
    # Group executions by parent so that later cancels use the same price.
    group = np.argsort(order_rows, kind="stable")
    sorted_ids = order_rows[group]
    start = 0
    for j in own:
        np.add.at(book, levels[start:j], delta[start:j])
        live = np.flatnonzero((book > 0) & (grid > 0))
        if live.size:
            left = sorted_ids.searchsorted(order_rows[j])
            right = sorted_ids.searchsorted(order_rows[j], side="right")
            levels[group[left:right]] = live[-1 if bid else 0]
        start = j
    return grid[levels]


def _parent_ids(tck, bid, new):
    """Use the Shenzhen message sequence for new orders only."""
    ids = tck["buy_order_id" if bid else "sell_order_id"].to_numpy()
    if "seq" not in tck:
        return ids
    # A damaged order can have zero IDs or a stale ID on the opposite
    # side. Trades and cancels still reference the order's original seq.
    # SH has a separate order ID and must never use this mapping.
    kind = tck["order_type_or_side"].to_numpy()
    side = tck["exec_type_or_side"].to_numpy()
    seq = tck["seq"].to_numpy()
    sz = new & np.isin(kind, (49, 50, 85)) & np.isin(side, (66, 83)) & (seq > 0)
    expected = np.where(side == (66 if bid else 83), seq, 0)
    return np.where(sz, expected, ids)


def _market_remainders(tck, rows, parent, price, size, levels):
    """Locate SZ market orders converted to resting limits after partial fills."""
    kind = tck["order_type_or_side"].to_numpy()
    fills = np.flatnonzero((kind[parent] == 49) & (rows > parent) & (price[rows] > 0))
    if not len(fills):
        return
    # Later passive fills must not move a resting order. Only the immediate
    # executions establish a price, even when the order has a protection price.
    time = tck["time_ms"].to_numpy()
    ex = tck["exec_type_or_side"].to_numpy()
    fills = fills[(time[rows[fills]] == time[parent[fills]]) & (ex[rows[fills]] != 67)]
    if not len(fills):
        return
    fills = fills[np.argsort(parent[fills], kind="stable")]
    ends = np.r_[np.flatnonzero(np.diff(parent[fills])), len(fills) - 1]
    last = fills[ends]
    filled = np.add.reduceat(size[rows[fills]], np.r_[0, ends[:-1] + 1])
    last = last[filled < size[parent[last]]]
    if len(last):
        # Assign the same price to the parent and all its subsequent debits.
        # The final snapshot must still pass both total and lot checks.
        pos = pd.Index(parent[last]).get_indexer(parent)
        found = pos >= 0
        levels[found] = price[rows[last[pos[found]]]]


def _events(tck, bid, new, valid, price, size):
    ids = _parent_ids(tck, bid, new)
    orders = np.flatnonzero(new & (ids > 0))
    rows = np.flatnonzero(valid & (ids > 0))
    index = pd.Index(ids[orders])
    if not index.is_unique or not len(orders):
        return None
    pos = index.get_indexer(ids[rows])
    # SH active fills may precede the order announcing only the unfilled
    # remainder. Such prints must not be subtracted from that remainder.
    keep = (pos >= 0) & (orders[pos] <= rows)
    rows = rows[keep]
    parent = orders[pos[keep]]
    levels = price[parent]
    delta = np.where(new[rows], size[rows], -size[rows])
    kind = tck["order_type_or_side"].to_numpy()[rows]
    if (kind == 49).any():
        _market_remainders(tck, rows, parent, price, size, levels)
    # The nonzero price of a U order can be its protection price, not the
    # price where it joins the book. Resolve both forms from live orders.
    own = np.flatnonzero(new[rows] & (kind == 85))
    if own.size:
        levels = _own_best(levels, parent, delta, own, bid)
    return rows, levels, delta


def clock_offset(at, volumes, marks, printed):
    """Fit a single intra-second clock offset to continuous trade intervals."""
    best = clock_candidates(at, volumes, marks, printed)
    return None if best is None else best[(len(best) - 1) // 2]


def clock_candidates(at, volumes, marks, printed):
    """Keep the full set of equally supported millisecond cuts."""
    if len(at) < 2:
        return None
    pos = volumes.searchsorted(printed)
    rows = np.flatnonzero(
        (pos < len(at) - 1) & (marks >= 34200000) & (marks < 53820000)
    )
    rows = rows[volumes[pos[rows]] == printed[rows]]
    if not len(rows):
        return None
    # A quote with this total includes the last trade but excludes the next.
    # Count votes for each millisecond within a 3-second quote cycle.
    lo = (at[pos[rows]] - marks[rows]).clip(0, 3000)
    hi = (at[pos[rows] + 1] - marks[rows]).clip(0, 3000)
    votes = (np.bincount(lo, minlength=3001) - np.bincount(hi, minlength=3001)).cumsum()
    if votes.max() < len(rows) / 2:
        return None
    return np.flatnonzero(votes == votes.max())


def _locate(states, raw, target, *, times=None, quote_ms=None):
    """Find the nearest event boundary with exactly matching three totals."""
    # All rows, including unchanged totals, are possible event boundaries.
    cuts = np.r_[np.arange(len(states)), target]
    totals = np.vstack((states, raw))
    order = np.lexsort((cuts, totals[:, 2], totals[:, 1], totals[:, 0]))
    is_query = order >= len(states)
    rank = np.flatnonzero(is_query)
    q = order[rank] - len(states)
    before = (~is_query).cumsum()[rank] - 1
    events = order[~is_query]
    chosen = target.copy()
    distance = np.full(len(raw), len(states))
    for ix in (before, before + 1):
        candidate = events[ix.clip(0, len(events) - 1)]
        diff = np.abs(candidate - target[q])
        better = diff < distance[q]
        if times is not None and quote_ms is not None:
            # A cancel and replacement can restore all three totals. If the
            # two cuts are equally far in messages, compare the time intervals
            # during which the book actually had those totals. Cut k covers
            # [times[k-1], times[k]). Retain the earlier cut on an exact tie.
            ties = np.flatnonzero((diff == distance[q]) & (candidate > target[q]))
            prev = chosen[q[ties]]
            mark = quote_ms[q[ties]]
            better[ties] = times[candidate[ties] - 1] - mark < mark - times[prev]
        ok = (states[candidate] == raw[q]).all(axis=1) & better
        chosen[q[ok]] = candidate[ok]
        distance[q[ok]] = diff[ok]
    return chosen, distance < len(states)


def _depth(events, levels, cut, base):
    # Sort events by price then message position. A prefix difference gives
    # the shares still resting at one quote price through the selected cut.
    rows, price, delta = events
    keys = price * base + rows + 1
    order = keys.argsort()
    keys = keys[order]
    sums = np.r_[0, delta[order].cumsum()]
    start = levels * base
    return (
        sums[keys.searchsorted(start + cut[:, None], "right")]
        - sums[keys.searchsorted(start)]
    )


def _auction(events, levels, cut, bid):
    """Cumulative qualifying orders at the indicative auction price."""
    rows, price, delta = events
    grid, col = np.unique(levels, return_inverse=True)
    bins = grid.searchsorted(price, side="right" if bid else "left")
    if bid:
        bins = len(grid) - bins
        col = len(grid) - 1 - col
    table = np.zeros((len(cut) + 1, len(grid) + 1), dtype=np.int64)
    order = cut.argsort()
    step = cut[order].searchsorted(rows, "right")
    valid = price > 0
    np.add.at(table, (step[valid], bins[valid]), delta[valid])
    table.cumsum(axis=0, out=table)
    table.cumsum(axis=1, out=table)
    out = np.empty(len(cut), dtype=np.int64)
    out[order] = table[np.arange(len(cut)), col[order]]
    return out


def _auction_sizes(buy, sell):
    matched = np.minimum(buy, sell)
    return np.column_stack(
        (matched, matched, (buy - sell).clip(0), (sell - buy).clip(0))
    )


def _nearby_auction(sides, level, amounts, cut, times, quote_ms, traded, total, lots):
    """Recover a missing-total quote only if nearby cuts imply unique sizes."""
    # Search at most 100 ms either side of the fitted clock. Accumulate
    # changes relative to the original cut instead of replaying the day.
    first = times.searchsorted(quote_ms - 100)
    last = times.searchsorted(quote_ms + 100, "right")
    valid = traded[first : last + 1] == total
    if not valid.any() or first == last:
        return None
    nearby = []
    for bid, events, base in zip((True, False), sides, amounts, strict=True):
        rows, price, delta = events
        a, b = rows.searchsorted([first, last])
        p = price[a:b]
        eligible = (p > 0) & ((p >= level) if bid else (p <= level))
        changes = np.zeros(last - first + 1, dtype=np.int64)
        changes[rows[a:b][eligible] - first + 1] = delta[a:b][eligible]
        changes.cumsum(out=changes)
        nearby.append(base + changes[valid] - changes[cut - first])
    sizes = _auction_sizes(*nearby)
    fits = sizes[((sizes >= lots) & (sizes < lots + 100)).all(axis=1)]
    if len(fits) and (fits == fits[0]).all():
        return fits[0]
    return None


def _resolve_ties(states, raw, target, cut, regular, sides, books):
    """Disambiguate equal totals after a cancel and replacement at another price."""
    bad = np.zeros(len(cut), dtype=bool)
    for levels, old, volume in books:
        bad |= ((levels > 0) & ((volume < old) | (volume >= old + 100))).any(axis=1)
    queries, choices = [], []
    traded = states[:, 0]
    for i in np.flatnonzero(regular & bad):
        # Cumulative trades are monotone. Only consider cuts between the
        # same two executions, including simultaneous orders and cancels.
        lo = traded.searchsorted(raw[i, 0])
        hi = traded.searchsorted(raw[i, 0], side="right")
        same = (states[lo:hi, 1:] == raw[i, 1:]).all(axis=1)
        candidates = lo + np.flatnonzero(same)
        candidates = candidates[candidates != cut[i]]
        if len(candidates):
            choices.append(candidates)
            queries.append(np.full(len(candidates), i))
    if not choices:
        return
    q, alternative = np.concatenate(queries), np.concatenate(choices)
    ok = np.ones(len(q), dtype=bool)
    volumes = []
    for events, (levels, old, _) in zip(sides, books, strict=True):
        v = _depth(events, levels[q], alternative, len(states))
        ok &= ((levels[q] <= 0) | ((v >= old[q]) & (v < old[q] + 100))).all(axis=1)
        volumes.append(v)
    if not ok.any():
        return
    valid = np.flatnonzero(ok)
    distance = np.abs(alternative[valid] - target[q[valid]])
    ranked = valid[np.lexsort((distance, q[valid]))]
    best = ranked[np.r_[True, np.diff(q[ranked]) != 0]]
    for (_, _, volume), v in zip(books, volumes, strict=True):
        volume[q[best]] = v[best]


def _missing_sz_cuts(times, marks, offset, states, raw, new, sides, books):
    """Find missing SZ updates. A None cut means only the order count changed."""
    if len(marks) < 2 or (np.diff(marks) < 0).any():
        return []
    grid = np.r_[34203000:41400000:3000, 46803000:53820000:3000]
    pos = marks.searchsorted(grid, "right") - 1
    keep = (pos >= 0) & (pos + 1 < len(marks)) & (marks[pos] < grid)
    keep &= grid - marks[pos] < 60000
    grid, pos = grid[keep], pos[keep]
    hi = times.searchsorted(grid + offset, "right")
    lo = times.searchsorted(grid + offset - 3000, "right")
    # Same cumulative trades and resting shares on both sides, before
    # and after the three-second interval, as on the preceding raw quote.
    before = (states[lo] == raw[pos]).all(axis=1)
    same = (states[hi] == raw[pos]).all(axis=1)
    result = []
    for j in np.flatnonzero(before & same & (hi - lo >= 3)):
        a, b = lo[j], hi[j]
        if 2 * new[a:b].sum() == b - a:
            continue
        # A replacement at another price or outside the displayed levels
        # cannot justify carrying this book. Require a single visible level
        # accounting for every event and zero net change in shares.
        for (rows, price, delta), (levels, _, _) in zip(sides, books, strict=True):
            start, end = rows.searchsorted([a, b])
            if end - start != b - a:
                continue
            p = price[start]
            if (
                p > 0
                and p in levels[pos[j]]
                and (price[start:end] == p).all()
                and delta[start:end].sum() == 0
            ):
                result.append((pos[j], grid[j] // 1000, None))
                break
    # A feed gap can also hide a changed book. Require the next actual
    # quote to confirm the replay. Avoid ambiguous boundary messages.
    for j in np.flatnonzero(before & ~same & (hi > lo)):
        nxt = pos[j] + 1
        if marks[nxt] - grid[j] >= 60000:
            continue
        at = grid[j] + offset
        end = times.searchsorted(marks[nxt] + offset, "right")
        if at - times[hi[j] - 1] < 100 or (
            hi[j] < len(times) and times[hi[j]] - at < 100
        ):
            continue
        if np.array_equal(states[end], raw[nxt]):
            result.append((pos[j], grid[j] // 1000, hi[j]))
    return result


def _live_depth(events, cut, bid):
    """Aggregate the live book up to an event boundary in exchange price order."""
    ix, price, delta = events
    end = ix.searchsorted(cut)
    levels, codes = np.unique(price[:end], return_inverse=True)
    quantity = np.zeros(len(levels), dtype=np.int64)
    np.add.at(quantity, codes, delta[:end])
    if (quantity < 0).any() or ((levels <= 0) & (quantity > 0)).any():
        return None
    live = np.flatnonzero(quantity > 0)
    if bid:
        live = live[::-1]
    return levels[live[:10]] / 10000, quantity[live[:10]]


def _sz_clock_interval(times, marks, raw, states, offset):
    """Intersection of the observed event-cut intervals, in milliseconds.

    This only refines an already fitted offset. Refuse the entire refinement
    if any continuous-session record disagrees with the replayed totals.
    """
    valid = ((marks >= 34200000) & (marks < 41400000)) | (
        (marks >= 46800000) & (marks < 53820000)
    )
    reported = marks[valid]
    if len(reported) < 100 or (np.diff(marks) < 0).any():
        return None
    cuts = times.searchsorted(reported + offset, "right")
    if not np.array_equal(states[cuts], raw[valid]):
        return None
    left, right = cuts > 0, cuts < len(times)
    if not left.any() or not right.any():
        return None
    lo = int((times[cuts[left] - 1] - reported[left]).max())
    hi = int((times[cuts[right]] - reported[right]).min())
    if not 0 <= lo <= offset < hi <= 3000:
        return None
    return lo, hi


def _agrees_with_depth(snap, row, sides, cut):
    for side, events in zip(("bid", "ask"), sides, strict=True):
        depth = _live_depth(events, cut, side == "bid")
        if depth is None:
            return False
        px, qty = depth
        for k in range(10):
            if snap[f"{side}_price{k + 1}"].iat[row] != (px[k] if k < len(px) else 0):
                return False
            if snap[f"{side}_vol{k + 1}"].iat[row] != (qty[k] if k < len(qty) else 0):
                return False
    return True


def _visible_count_change(snap, row, sides, start, mid):
    """Check for replacements that changed order counts at several visible levels."""
    if mid - start < 5:
        return False
    for side, (index, price, change) in zip(("bid", "ask"), sides, strict=True):
        a, b = index.searchsorted([start, mid])
        if b - a != mid - start:
            continue
        px, qty = price[a:b], change[a:b]
        if (qty == 0).any() or np.sign(qty).sum() == 0:
            continue
        levels = np.unique(px)
        if len(levels) < 2:
            continue
        visible = {snap[f"{side}_price{j}"].iat[row] for j in range(1, 11)}
        if all(
            p > 0 and p / 10000 in visible and qty[px == p].sum() == 0 for p in levels
        ):
            return True
    return False


def _verified_sz_cuts(snap, times, marks, offset, states, raw, sides, existing):
    """Recover one changed slot bounded by exact native books.

    A suppressed static interval may surround a lost update. Every possible
    offset must give identical cuts at both anchors and every interior slot.
    Require exactly one interior slot with events. A move between prices can
    change depth even when both side totals remain unchanged.
    """
    left, right = marks[:-1], marks[1:]
    span = right - left
    same_session = ((left >= 34200000) & (right < 41400000)) | (
        (left >= 46800000) & (right < 53820000)
    )
    gaps = np.flatnonzero(
        same_session
        & (span >= 6000)
        & (span < 60000)
        & (left % 3000 == 0)
        & (right % 3000 == 0)
    )
    if not len(gaps):
        return []
    bounds = _sz_clock_interval(times, marks, raw, states, offset)
    if bounds is None:
        return []
    lo, hi = bounds
    # Flatten the variable-length grids. Empty intervals must stay empty
    # across the full uncertainty window, even before the first event.
    lengths = span[gaps] // 3000 + 1
    starts = lengths.cumsum() - lengths
    group = np.repeat(np.arange(len(gaps)), lengths)
    slot = np.arange(len(group)) - starts[group]
    stamps = marks[gaps[group]] + 3000 * slot
    cuts = times.searchsorted(stamps + lo, "right")
    stable = cuts == times.searchsorted(stamps + hi - 1, "right")
    certain = np.logical_and.reduceat(stable, starts)
    event = (slot > 0) & (slot < lengths[group] - 1) & (np.diff(cuts, prepend=0) > 0)
    unique = np.add.reduceat(event, starts) == 1
    result = []
    for i in np.flatnonzero(event & (certain & unique)[group]):
        k = group[i]
        previous = gaps[k]
        second = int(stamps[i] // 1000)
        if second in existing:
            continue
        start, mid, end = cuts[starts[k]], cuts[i], cuts[starts[k] + lengths[k] - 1]
        if not _agrees_with_depth(
            snap, previous, sides, start
        ) or not _agrees_with_depth(snap, previous + 1, sides, end):
            continue
        if (
            np.array_equal(states[start], states[mid])
            and _agrees_with_depth(snap, previous, sides, mid)
            and not _visible_count_change(snap, previous, sides, start, mid)
        ):
            continue
        result.append((previous, second, mid))
    return result


def _restore_quote(snap, previous, second, cut, sides, states, trade, price):
    row = snap.iloc[previous].to_dict()
    row["seconds"] = float(second)
    if cut is None:
        return row
    row["cum_volume"] = float(states[cut, 0])
    if row["cum_volume"] != snap.cum_volume.iloc[previous]:
        fills = price[:cut][trade[:cut]] / 10000
        if not len(fills):
            return None
        row.update(price=fills[-1], high=fills.max(), low=fills.min())
    for side, events in zip(("bid", "ask"), sides, strict=True):
        depth = _live_depth(events, cut, side == "bid")
        if depth is None:
            return None
        prices, volumes = depth
        for k in range(10):
            row[f"{side}_price{k + 1}"] = prices[k] if k < len(prices) else 0.0
            row[f"{side}_vol{k + 1}"] = float(volumes[k]) if k < len(prices) else 0.0
    if 0 < row["ask_price1"] <= row["bid_price1"]:
        return None
    return row


def recover_shares(snap, tck, img, seconds, *, sz_updates=None):
    """Refine share counts in-place only if replay agrees with reported lots."""
    if not set(_TOTALS).issubset(img) or len(img) == 0 or tck.empty:
        return
    times = np.rint(seconds * 1000).astype(np.int64)
    if (np.diff(times) < 0).any():
        return
    new = tck["rec_type"].to_numpy() == 0
    ex = tck["exec_type_or_side"].to_numpy()
    valid = ex != 80
    trade = ~new & valid & (ex != 67)
    price = np.rint(tck["price"].to_numpy() * 10000).astype(np.int64)
    size = tck["volume_shares"].to_numpy(dtype=np.int64)
    states = np.zeros((len(tck) + 1, 3), dtype=np.int64)
    states[1:, 0] = np.where(trade, size, 0).cumsum()
    raw = img[list(_TOTALS)].to_numpy(dtype=np.int64)
    marks = np.rint(snap.seconds.to_numpy() * 1000).astype(np.int64)
    valid_total = np.ones(len(raw), dtype=bool)
    if "totals_valid_2" in img:
        valid_total = img["totals_valid_2"].to_numpy(dtype=bool)
    offset = clock_offset(
        times[trade], states[1:, 0][trade], marks[valid_total], raw[valid_total, 0]
    )
    if offset is None:
        return
    sides = []
    for j, bid in enumerate((True, False), 1):
        events = _events(tck, bid, new, valid, price, size)
        if events is None:
            return
        rows, _, delta = events
        states[rows + 1, j] = delta
        states[:, j] = states[:, j].cumsum()
        sides.append(events)

    # With all twenty sizes supplied, fitting the clock and detecting missing
    # Shenzhen updates are still necessary. Reconstructing each size is not.
    flags = [
        f"{side}_shares_valid_{i}" for side in ("bid", "ask") for i in range(1, 11)
    ]
    complete = flags[0] in img and img[flags].to_numpy(dtype=bool).all()
    if not complete:
        _recover_lots(snap, img, times, marks, states, raw, offset, valid_total, sides)
    if sz_updates is not None:
        books = [(_price_grid(snap, side), None, None) for side in ("bid", "ask")]
        cuts = _missing_sz_cuts(times, marks, offset, states, raw, new, sides, books)
        if complete and all(
            f"totals_valid_{j}" in img and img[f"totals_valid_{j}"].all()
            for j in (2, 3, 4)
        ):
            cuts.extend(
                _verified_sz_cuts(
                    snap,
                    times,
                    marks,
                    offset,
                    states,
                    raw,
                    sides,
                    {s for _, s, _ in cuts},
                )
            )
        for previous, second, at in cuts:
            row = _restore_quote(
                snap, previous, second, at, sides, states, trade, price
            )
            if row is not None:
                sz_updates.append(row)
    return offset


def _price_grid(snap, side):
    prices = snap[[f"{side}_price{i}" for i in range(1, 11)]].to_numpy()
    return np.rint(prices * 10000).astype(np.int64)


def _recover_lots(snap, img, times, marks, states, raw, offset, valid_total, sides):
    target = times.searchsorted(marks + offset, "right")
    cut, matched = _locate(states, raw, target, times=times, quote_ms=marks + offset)
    # SZ auction snapshots omit total outstanding quantities. In this case
    # use the fitted clock, with both indicative lots checked below.
    missing = (raw[:, 1:] == 0).all(axis=1) & valid_total
    if "totals_valid_3" in img:
        matched &= (
            valid_total
            & img[["totals_valid_3", "totals_valid_4"]].all(axis=1).to_numpy()
        )
    cut[missing] = target[missing]
    auction = (snap.bid_price1 == snap.ask_price1) & (snap.bid_price1 > 0)
    call = np.flatnonzero(auction & (matched | missing))
    regular = matched & ~missing & ~auction.to_numpy()
    amounts = []
    books = []
    columns = []
    exact = {}
    for side, events in zip(("bid", "ask"), sides, strict=True):
        levels = _price_grid(snap, side)
        volume = _depth(events, levels, cut, len(times) + 1)
        cols = [f"{side}_vol{i}" for i in range(1, 11)]
        old = snap[cols].to_numpy(copy=True)
        flags = [f"{side}_shares_valid_{i}" for i in range(1, 11)]
        if flags[0] in img:
            mask = img[flags].to_numpy(dtype=bool)
            exact.update(zip(cols, mask.T, strict=True))
            # Tie selection and auction checks compare lot intervals, not odd lots.
            old[mask] = (old[mask] // 100) * 100
        books.append((levels, old, volume))
        columns.append(cols)
        if len(call):
            amounts.append(_auction(events, levels[call, 0], cut[call], side == "bid"))
    _resolve_ties(states, raw, target, cut, regular, sides, books)
    for cols, (levels, old, volume) in zip(columns, books, strict=True):
        ok = regular[:, None] & (levels > 0) & (volume >= old) & (volume < old + 100)
        if exact:
            mask = np.column_stack([exact[c] for c in cols])
            ok &= ~mask
            old[mask] = snap[cols].to_numpy()[mask]
        snap[cols] = np.where(ok, volume, old)
    if len(call):
        buy, sell = amounts
        sizes = _auction_sizes(buy, sell)
        cols = ["bid_vol1", "ask_vol1", "bid_vol2", "ask_vol2"]
        old = snap[cols].to_numpy(copy=True)
        if exact:
            mask = np.column_stack([exact[c] for c in cols])
            original = old[mask].copy()
            old[mask] = (original // 100) * 100
        ok = ((sizes >= old[call]) & (sizes < old[call] + 100)).all(axis=1)
        old[call[ok]] = sizes[ok]
        for j in np.flatnonzero(~ok & missing[call]):
            i = call[j]
            recovered = _nearby_auction(
                sides,
                books[0][0][i, 0],
                (buy[j], sell[j]),
                cut[i],
                times,
                marks[i] + offset,
                states[:, 0],
                raw[i, 0],
                old[i],
            )
            if recovered is not None:
                old[i] = recovered
        if exact:
            old[mask] = original
        snap[cols] = old
