"""TDX-only evidence for the last static sample of a session.

A packet count describes the original IMG, never a reconstructed clock.
The extended tests run only for the weighted daily clock or its replay.
"""

import numpy as np


def same_book(book, prior, repeats):
    indices = np.r_[prior, repeats]
    if any(
        not np.all(values[indices])
        for name, values in book.items()
        if name.endswith("_valid")
    ):
        return False
    return all(
        np.all(values[repeats] == values[prior])
        for name, values in book.items()
        if name != "time_ms"
    )


def terminal_repeat(book):
    """Require every real 15:01:30 packet to repeat the preceding whole-second book."""
    ms = book["time_ms"]
    terminal = np.flatnonzero(ms == 150130000)
    prior = np.flatnonzero((ms >= 150000000) & (ms < 150130000) & (ms % 1000 == 0))
    if not len(terminal) or not len(prior) or prior[-1] >= terminal[0]:
        return False
    whole = ms[(ms >= 150000000) & (ms % 1000 == 0)]
    if np.any(whole[1:] < whole[:-1]):
        return False
    return same_book(book, prior[-1], terminal)


def bracketed_count(book):
    """Count terminal copies. A missing packet is usable only between static anchors."""
    ms = book["time_ms"]
    ids = np.flatnonzero((ms >= 150030000) & (ms <= 150200000) & (ms % 1000 == 0))
    stamps = ms[ids]
    if (
        np.count_nonzero(stamps == 150030000) < 2
        or np.count_nonzero(stamps == 150200000) < 2
        or np.any(stamps[1:] < stamps[:-1])
        or not same_book(book, ids[0], ids[1:])
    ):
        return -1
    return int(np.count_nonzero(stamps == 150130000))


def terminal_gap(book):
    """Require an unbroken closing book up to a real quote past the missing slot."""
    ms = book["time_ms"]
    ids = np.flatnonzero((ms >= 150000000) & (ms % 1000 == 0))
    stamps = ms[ids]
    if (
        not len(ids)
        or stamps[0] != 150000000
        or stamps[-1] <= 150130000
        or np.any(stamps == 150130000)
        or np.any(stamps[1:] < stamps[:-1])
    ):
        return False
    end = stamps.searchsorted(150130000)
    stop = stamps.searchsorted(stamps[end], side="right")
    return same_book(book, ids[0], ids[1:stop])


def early_close(sh):
    """An early tail may support a real terminal quote, never a deletion."""
    channels = sh.channel.unique()
    if len(channels) < 3 or sh.delay_ms.isna().any():
        return False
    for drop in [None, *channels]:
        values = (
            sh.delay_ms if drop is None else sh.loc[sh.channel.ne(drop), "delay_ms"]
        )
        if len(values) < 100 or values.quantile(0.05) >= 1000:
            return False
    return True


def channel_close(sh):
    """Test a shared last beat on the ambiguous side of the SH closing cutoff."""
    boundary = sh[
        sh.phase.eq(0) & sh.wait_phase.eq(0) & sh.delayed.eq(0) & sh.offset_ms.lt(500)
    ]
    selected = set()
    for channel, peers in boundary.groupby("channel"):
        first = sh.loc[sh.channel.eq(channel), "delay_ms"]
        # Require two independent peers outside the cohort to confirm
        # the lower tail, even if the fastest observation disappears.
        outside = sh.loc[
            sh.channel.eq(channel) & ~sh.symbol.isin(peers.symbol), "delay_ms"
        ]
        if (
            len(peers) < 3
            or len(first) < 100
            or first.isna().any()
            or first.min() <= 0
            or peers.offset_min.min() < 200
            or peers.offset_max.max() >= 500
            or (outside + peers.offset_max.max() < 1000).sum() < 2
            or not peers.bracketed_count.ge(0).all()
            or not peers.bracketed_count.gt(0).eq(peers.terminal_repeat).all()
        ):
            continue
        double = peers.bracketed_count.ge(2)
        if 2 * double.sum() > len(peers):
            selected.update(peers.symbol)
    return selected


def early_gaps(current):
    """Only extend an early close across channels that share terminal repeats."""
    edge = current[
        current.phase.eq(90 % current.step)
        & current.wait_phase.eq(current.phase)
        & current.delayed.eq(0)
        & current.offset_min.ge(200)
        & current.offset_max.lt(500)
    ]
    support = edge[edge.terminal_repeat].groupby("step").channel.nunique()
    return set(
        edge.loc[
            edge.terminal_gap & edge.step.isin(support[support >= 3].index), "symbol"
        ]
    )


def late_close(history):
    """Test a market-wide delay relative to both previous SH sessions."""
    if len(history) < 3:
        return False
    tails = []
    for session in history[-3:]:
        sh = session[session.step.eq(30)]
        by = sh.groupby("channel")
        if (
            by.ngroups < 3
            or by.size().min() < 100
            or sh.delay_ms.isna().any()
            or sh.delay_ms.le(0).any()
        ):
            return False
        tails.append(by.delay_ms.quantile(0.01))
    if not all(t.index.equals(tails[0].index) for t in tails[1:]):
        return False
    # The usual terminal slot is included for offsets below 200 ms.
    # Require every channel to cross the complementary 800 ms boundary
    # and to be later than every prior channel. A slow day alone is unsafe.
    return tails[-1].min() > max(800, tails[0].max(), tails[1].max())
