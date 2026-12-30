"""Same-day TDX clock evidence for compressed Shanghai heartbeats.

Only feed timing is shared. A restored repeat must be backed by the same
instrument's static book. No outside schedules or reference factors are accepted.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from . import l2, l2_io
from .book_replay import clock_candidates
from backend.shared.stock_utils import StockCodeUtil


@dataclass(frozen=True)
class Evidence:
    phase: int
    members: tuple[str, ...]
    # Nominal 30-second heartbeat -> observed second (nominal or nominal + 1).
    marks: dict[int, int]
    edge_members: tuple[str, ...] = ()
    edge_marks: dict[int, int] = field(default_factory=dict)
    offset_ms: int | None = None
    lunch_members: tuple[str, ...] = ()
    lunch_add: int | None = None
    lunch_witnesses: tuple[str, ...] = ()
    lunch_target: str | None = None
    channel_members: tuple[str, ...] = ()

    def matches(self, symbol, attrs):
        if attrs.get("tdx_phase") != self.phase:
            return False
        if self.offset_ms is not None and attrs.get("tdx_offset_ms") != self.offset_ms:
            return False
        if self.channel_members:
            if (
                symbol not in self.channel_members
                or attrs.get("tdx_delayed") is not True
            ):
                return False
        if self.edge_marks and symbol not in self.edge_members + self.channel_members:
            return False
        if self.lunch_add is not None:
            return (
                (self.phase, self.lunch_add) in ((8, 46388), (15, 46515))
                and self.lunch_target == symbol
                and self.offset_ms is not None
                and attrs.get("tdx_delayed") is False
                and len(set(self.lunch_witnesses)) >= 2
                and not self.lunch_members
            )
        if self.lunch_members:
            return (
                symbol in self.lunch_members
                and self.phase == 0
                and attrs.get("tdx_delayed") is False
                and self.offset_ms is not None
                and 350 <= self.offset_ms < 450
            )
        return symbol in self.members + self.edge_members + self.channel_members


def _trading(t):
    return ((t >= 34200) & (t < 41400)) | ((t >= 46800) & (t < 54000))


def _signature(seconds):
    t = np.unique(seconds)
    early = t[t < 33300]
    if not len(early):
        return None
    phase = int(early[-1]) % 30
    t = t[_trading(t)]
    if len(t) < 100 or (t % 1).any():
        return None
    t = t.astype(np.int64)
    drift = (t - phase) % 3
    # Only clocks alternating between seconds on opposite sides of a boundary.
    if min((drift == 0).mean(), (drift == 1).mean()) < 0.05:
        return None
    keep = drift < 2
    nominal = t[keep] - drift[keep]
    if len(np.unique(nominal)) != len(nominal):
        return None
    return phase, dict(zip(nominal.tolist(), t[keep].tolist(), strict=True))


def _consensus(phase, group):
    if len(group) < 3:
        return {}
    observed = {}
    counts = defaultdict(int)
    for signature in group.values():
        for mark, second in signature.items():
            if observed.setdefault(mark, second) != second:
                return {}
            counts[mark] += 1
    # Require broad overlap with other real updates on the same session.
    if any(sum(counts[k] > 1 for k in sig) < 100 for sig in group.values()):
        return {}
    members = tuple(sorted(group))
    return {
        s: Evidence(
            phase,
            members,
            {
                mark: v
                for mark, v in observed.items()
                if (mark - phase) % 30 == 0 and mark not in sig and counts[mark] >= 2
            },
        )
        for s, sig in group.items()
    }


def _edge_group(root, day, symbol, seconds, cols):
    """Estimate offsets only for late clocks and ambiguous lunch boundaries."""
    t = np.unique(seconds)
    early = t[t < 33300]
    if not len(early):
        return None
    phase = int(early[-1]) % 30
    am = t[(t >= 33300) & (t < 41404)]
    delayed = np.count_nonzero((am - phase) % 3 == 1) > len(am) / 2
    if len(am) <= 10 or (not delayed and phase not in (0, 8, 15)):
        return None
    _, tape = l2_io.read_tck(root / f"dt={day}" / "tck" / f"{symbol}.bin.gz")
    trade = tape.rec_type.eq(1) & ~tape.exec_type_or_side.isin([67, 80])
    printed = tape.loc[trade]
    valid = cols["totals_valid"][:, 1].astype(bool)
    best = clock_candidates(
        np.rint(l2._time_sec(printed.time_ms.to_numpy()) * 1000).astype(np.int64),
        printed.volume_shares.to_numpy(dtype=np.int64).cumsum(),
        np.rint(seconds[valid] * 1000).astype(np.int64),
        cols["total_volume_shares"][valid].astype(np.int64),
    )
    if best is None:
        return None
    offset = int(best[(len(best) - 1) // 2])
    channel = None
    if not delayed and phase == 0 and not 350 <= offset < 450:
        return None
    if delayed or phase in (8, 15):
        channels = tape.loc[tape.time_ms <= 150000000, "channel"].unique()
        if len(channels) == 1 and channels[0] > 0:
            channel = int(channels[0])
        elif not delayed:
            return None
    return (phase, offset, delayed), t, channel, best


def _lunch_additions(phase, group):
    """Infer a missing SH repeat from one channel, never from reference data."""
    if phase not in (8, 15) or len(group) < 3:
        return {}
    by_offset = defaultdict(list)
    idle = {}
    for symbol, (offset, times, _) in group.items():
        lunch = times[(times > 41403) & (times < 46800)]
        if (lunch % 30 != phase).any():
            return {}
        idle[symbol] = lunch
        by_offset[offset].append(symbol)

    result = {}
    if phase == 15:
        # Near the 15.4 s cutoff insist on independent 12:55:15 prints.
        for offset, members in by_offset.items():
            witnesses = tuple(sorted(s for s in members if 46515 in idle[s]))
            if 300 <= offset < 400 and len(witnesses) >= 2:
                for s in members:
                    result[s] = (offset, 46515, witnesses)
        return result

    # One channel can contain multiple offset clusters about 500 ms apart.
    # Only the narrow 8.22-8.24 s cluster votes on this quiet boundary.
    near = [s for s, (ms, _, _) in group.items() if 220 <= ms < 240]
    if (
        len(near) >= 3
        and all(not np.any(idle[s] >= 41460) for s in near)
        and sum(41408 in idle[s] for s in near) >= 2
    ):
        for s in near:
            result[s] = (group[s][0], 46388, tuple(sorted(near)))

    # A wide maximum can straddle 8.24 s. Require a unique repeated offset
    # inside this stock's own maximum and a common cut for all witnesses.
    for s, (offset, _, best) in group.items():
        if offset >= 240 or len(by_offset[offset]) != 1:
            continue
        peers = [
            ms for ms, stocks in by_offset.items() if len(stocks) >= 2 and ms in best
        ]
        if len(peers) != 1 or peers[0] < 240:
            continue
        voters = by_offset[peers[0]]
        shared = best
        for other in voters:
            shared = np.intersect1d(shared, group[other][2])
        if len(shared) and shared.min() >= 240:
            result[s] = (offset, 46388, tuple(sorted(voters)))
    return result


def _edge_votes(phase, group):
    """Vote per slot. No inference across a session boundary or a missing vote."""
    if len(group) < 3:
        return {}
    votes = defaultdict(lambda: [set(), set()])
    for symbol, times in group.items():
        for value in times:
            if value % 1:
                continue
            second = int(value)
            shift = (second - phase) % 30
            if shift > 1:
                continue
            mark = second - shift
            if (33300 <= mark and mark + 1 < 33900) or (
                54003 <= mark and mark + 1 < 54090
            ):
                votes[mark][shift].add(symbol)
    out = defaultdict(dict)
    for mark, (on_time, late) in votes.items():
        if on_time and late:
            continue
        supporters = on_time or late
        if len(supporters) < 2:
            continue
        for s in group.keys() - supporters:
            out[s][mark] = mark + int(bool(late))
    return out


def _lunch_votes(group):
    """Require a common idle clock across the two quiet sessions."""
    if len(group) < 3:
        return {}
    members = defaultdict(list)
    lunch_counts = defaultdict(int)
    confirmed = set()
    for symbol, (offset, times) in group.items():
        lunch = times[(times > 41403) & (times < 46800)]
        wait = times[(times >= 33960) & (times < 34200)]
        # A native 12:55 print or conflicting phase vetoes the entire band.
        if 46500 in lunch or (lunch % 30).any() or (wait % 30).any():
            return {}
        members[offset].append(symbol)
        if len(lunch):
            lunch_counts[offset] += 1
            if len(wait):
                confirmed.add(offset)
    # An instrument with no lunch prints contributes no evidence. It may
    # follow a clock independently established by peers at the same offset.
    return {
        s: (offset, tuple(sorted(peers)))
        for offset, peers in members.items()
        if lunch_counts[offset] >= 3 and offset in confirmed
        for s in peers
    }


def _post_after_common_beat(phase, group):
    """Recover an isolated delayed print after a shared SH closing heartbeat.

    The first post-close beat establishes that the witness and at least one
    other instrument share the same clock. Check each later slot separately.
    A later print can jump a second even if the first one was on time.
    """
    if len(group) < 3 or not 3 <= phase <= 28:
        return {}
    offsets = [ms for ms, _ in group.values()]
    if max(offsets) - min(offsets) > 20:
        return {}
    first = 54000 + phase
    observed = {
        s: set(t[(t >= first) & (t <= first + 61)]) for s, (_, t) in group.items()
    }
    initial = [{s for s, obs in observed.items() if first + k in obs} for k in (0, 1)]
    if all(initial):
        return {}
    peers = initial[0] or initial[1]
    if len(peers) < 2:
        return {}
    result = defaultdict(dict)
    for at in (first + 30, first + 60):
        if any(at in obs for obs in observed.values()):
            continue
        late = {s for s, obs in observed.items() if at + 1 in obs}
        if len(late) != 1 or not late.issubset(peers):
            continue
        for symbol in group.keys() - late:
            result[symbol][at] = at + 1
    return result


def _post_channel_votes(phase, group):
    """Two independent late prints in one delayed SH channel certify that slot."""
    if len(group) < 3 or not 3 <= phase <= 28:
        return {}
    offsets = [ms for ms, _ in group.values()]
    if max(offsets) - min(offsets) > 20:
        return {}
    result = defaultdict(dict)
    for at in range(54000 + phase, 54090, 30):
        if any(at in ticks for _, ticks in group.values()):
            continue
        witnesses = {s for s, (_, ticks) in group.items() if at + 1 in ticks}
        if len(witnesses) >= 2:
            for symbol in group.keys() - witnesses:
                result[symbol][at] = at + 1
    return result


def _channel_marks(phase, group):
    """Find rare second crossings that are not visible in a market-wide vote."""
    if len(group) < 3:
        return {}
    result = defaultdict(dict, _post_after_common_beat(phase, group))
    for symbol, marks in _post_channel_votes(phase, group).items():
        result[symbol].update(marks)
    # Near the second boundary an occasional heartbeat can precede the
    # delayed trading grid. Require two distinct stocks, never two packets.
    early = defaultdict(set)
    late = set()
    for s, (ms, times) in group.items():
        if ms >= 10:
            continue
        trading = times[
            ((times >= 34200) & (times < 41400)) | ((times >= 46800) & (times < 53820))
        ]
        for value in trading[trading % 30 == phase]:
            early[ms, int(value)].add(s)
        for value in trading[(trading - 1) % 30 == phase]:
            late.add((ms, int(value - 1)))
    for (ms, mark), supporters in early.items():
        if len(supporters) < 2 or (ms, mark) in late:
            continue
        for s, (offset, _) in group.items():
            if offset == ms and s not in supporters:
                result[s][mark] = mark

    # The second post-close observation is outside the factor window.
    # It can corroborate a delayed final slot without extending the frame.
    offsets = [ms for ms, _ in group.values()]
    end = 54060 + phase
    if (
        1 <= phase <= 28
        and max(offsets) - min(offsets) <= 10
        and not any(end in t or end + 30 in t for _, t in group.values())
        and any(end + 1 in t and end + 31 in t for _, t in group.values())
    ):
        for s, (_, times) in group.items():
            if end + 1 not in times:
                result[s][end] = end + 1
    return result


def session_clocks(root, day, symbols):
    groups = defaultdict(dict)
    edge_groups = defaultdict(dict)
    lunch_group = {}
    channels = defaultdict(dict)
    delayed_channels = defaultdict(dict)
    for symbol in symbols:
        if StockCodeUtil.exchange(symbol) != "SH":
            continue
        h, cols = l2_io.read_img_arrays(root / f"dt={day}" / "img" / f"{symbol}.bin.gz")
        if h["version"] != 2:
            raise ValueError(f"{symbol}: expected v2 TDX snapshot")
        seconds = l2._time_sec(cols["time_ms"])
        edge = _edge_group(root, day, symbol, seconds, cols)
        if edge is not None:
            (phase, offset, delayed), values, channel, best = edge
            if delayed:
                edge_groups[phase, offset][symbol] = values
                if channel is not None:
                    delayed_channels[phase, channel][symbol] = (offset, values)
            elif channel is not None:
                channels[phase, channel][symbol] = (offset, values, best)
            else:
                lunch_group[symbol] = (offset, values)
        signature = _signature(seconds)
        if signature is not None:
            phase, slots = signature
            groups[phase][symbol] = slots
    clocks = {}
    for phase, group in groups.items():
        clocks.update(_consensus(phase, group))
    for (phase, offset), group in edge_groups.items():
        for symbol, marks in _edge_votes(phase, group).items():
            old = clocks.get(symbol)
            clocks[symbol] = Evidence(
                phase,
                old.members if old else (),
                old.marks if old else {},
                tuple(sorted(group)),
                marks,
                offset,
            )
    for (phase, _), group in delayed_channels.items():
        for s, extra in _channel_marks(phase, group).items():
            old = clocks.get(s, Evidence(phase, (), {}))
            marks, edges = old.marks.copy(), old.edge_marks.copy()
            for mark, value in extra.items():
                target = edges if mark >= 54000 else marks
                target.setdefault(mark, value)
            clocks[s] = replace(
                old,
                marks=marks,
                edge_marks=edges,
                channel_members=tuple(sorted(group)),
                offset_ms=group[s][0],
            )
    for symbol, (offset, peers) in _lunch_votes(lunch_group).items():
        old = clocks.get(symbol, Evidence(0, (), {}))
        clocks[symbol] = replace(old, offset_ms=offset, lunch_members=peers)
    for (phase, _), group in channels.items():
        for s, (ms, at, witnesses) in _lunch_additions(phase, group).items():
            old = clocks.get(s, Evidence(phase, (), {}))
            clocks[s] = replace(
                old,
                offset_ms=ms,
                lunch_add=at,
                lunch_witnesses=witnesses,
                lunch_target=s,
            )
    return clocks


def _omit_lunch_repeat(frame):
    """Only omit an inferred, static, zero-print repeat between matching quotes."""
    i = frame.seconds.searchsorted(46500)
    if i == 0 or i + 1 >= len(frame):
        return
    rows = frame.iloc[i - 1 : i + 2]
    if (
        rows.seconds.tolist() != [46470, 46500, 46530]
        or rows["_row_source"].iloc[1] != "clock"
        or rows.volume.iloc[1] != 0
        or ("amount" in rows and rows.amount.iloc[1] != 0)
    ):
        return
    fields = rows.drop(
        columns=["seconds", "_row_source", "volume", "amount"], errors="ignore"
    )
    if not len(fields.columns) or not (
        fields.iloc[0].equals(fields.iloc[1]) and fields.iloc[1].equals(fields.iloc[2])
    ):
        return
    frame.drop(index=frame.index[i], inplace=True)
    frame.reset_index(drop=True, inplace=True)
    frame.attrs["tdx_lunch_omitted"] = 1


def _restore_lunch_repeat(frame, at):
    """Fill a single grid slot only between identical static, zero-trade rows."""
    i = frame.seconds.searchsorted(at)
    if not 0 < i < len(frame):
        return frame
    pair = frame.iloc[i - 1 : i + 1]
    if pair.seconds.tolist() != [at - 30, at + 30]:
        return frame
    if not pair["_row_source"].eq("clock").all() or pair.volume.ne(0).any():
        return frame
    if "amount" in pair and pair.amount.ne(0).any():
        return frame
    state = pair.drop(
        columns=["seconds", "_row_source", "volume", "amount"], errors="ignore"
    )
    if state.empty or not state.iloc[0].equals(state.iloc[1]):
        return frame
    restored = pd.concat(
        [frame.iloc[:i], pair.iloc[:1].assign(seconds=float(at)), frame.iloc[i:]],
        ignore_index=True,
    )
    restored.attrs.update(frame.attrs, tdx_lunch_added=at)
    return restored


def factor_frames(tck, img, symbol, evidence):
    """Share the audited single-source reconstruction with the shadow builder."""
    snap, deal, order = l2._build_frames(tck, img, symbol, trace=True)
    if snap.empty or not snap.seconds.is_unique:
        raise ValueError(f"{symbol}: empty or duplicated factor clock")
    prior = snap.seconds.to_numpy(copy=True)
    adjusted = apply_clock(snap, symbol, evidence)
    if evidence is not None and evidence.lunch_add is not None:
        snap = _restore_lunch_repeat(snap, evidence.lunch_add)
    # In the quiet interval a native quote can be unchanged. Its presence
    # still matters for row-weighted statistics. Reject silent suppression.
    raw = l2._time_sec(img.time_ms.to_numpy())
    wait = raw[(raw >= 33960) & (raw < 34200)]
    observed = snap.loc[snap["_row_source"].eq("reported"), "seconds"]
    if len(np.setdiff1d(wait, observed.to_numpy())):
        raise ValueError(f"{symbol}: missing TDX update during auction wait")
    return snap, deal, order, prior, adjusted


def apply_clock(frame, symbol, evidence):
    """Adjust inferred heartbeats only, preserving real updates and replayed trades."""
    if evidence is None:
        return 0
    if not evidence.matches(symbol, frame.attrs):
        raise ValueError(f"{symbol}: inconsistent TDX clock evidence")
    ts = frame.seconds.to_numpy()
    pos = np.flatnonzero(frame["_row_source"].to_numpy() == "clock")
    changes = {}
    for i in pos:
        if i == 0 or ts[i] % 1:
            continue
        at = int(ts[i])
        delta = (at - evidence.phase) % 30
        if delta > 1:
            continue
        mark = at - delta
        edge = (33300 <= mark and mark + 1 < 33900) or (
            54003 <= mark and mark + 1 < 54090
        )
        if not edge and not (_trading(mark) and _trading(mark + 1)):
            continue
        other = (evidence.edge_marks if edge else evidence.marks).get(mark)
        if other is None or other == at:
            continue
        if other not in (mark, mark + 1):
            raise ValueError("Invalid TDX heartbeat shift")
        if ts[i - 1] < mark and (i + 1 == len(ts) or mark + 1 < ts[i + 1]):
            changes[i] = other
    if changes:
        frame.iloc[list(changes), frame.columns.get_loc("seconds")] = list(
            changes.values()
        )
        if not frame.seconds.is_monotonic_increasing or not frame.seconds.is_unique:
            raise ValueError("Non-unique or reversed TDX clock")
    if evidence.lunch_members:
        _omit_lunch_repeat(frame)
    return len(changes)
