"""Out-of-sample clock attribution. No factor values enter the time search."""

from dataclasses import dataclass

import numpy as np

from ashare_daily import l2, snapshot_clock
from audit_auction_sample import _seconds
from audit_idle_sample import LUNCH, _position
from audit_l2_clock_effect import sample_static


@dataclass(frozen=True)
class OpenSample:
    anchors: frozenset
    slots: dict


def read_first(root, day, symbol):
    with (root / symbol / "行情.csv").open("rb") as stream:
        next(stream)
        code, _, date, value, _ = next(stream).split(b",", 4)
        if code != symbol.encode() or date != day.encode():
            raise ValueError("Unexpected pre-open identity")
        return _seconds(int(value))


def open_sample(clocks, read):
    """Estimate the start of the archived pre-open coverage in a single session."""
    candidates = {}
    for c in sorted(clocks, key=lambda item: item.symbol):
        if (c.step, c.phase) not in ((30, 7), (60, 6)):
            continue
        key = 1000 * (c.phase + int(c.delayed)) + c.offset_ms
        candidates.setdefault(key, []).append(c)
    positions = sorted(candidates)
    if not positions:
        return OpenSample(frozenset(), {})
    seen = {}

    def present(k):
        c = candidates[positions[k]][0]
        if c.symbol not in seen:
            t = read(c.symbol)
            first = 33120 + c.phase
            if t not in (first, first + c.step):
                raise ValueError("Unexpected pre-open grid")
            seen[c.symbol] = t == first
        return seen[c.symbol]

    lo, hi = -1, len(positions)
    if present(0):
        if not present(hi - 1):
            raise ValueError("Nonmonotonic opening sample")
        hi = 0
    elif present(hi - 1):
        lo, hi = 0, hi - 1
        while hi - lo > 1:
            mid = (hi + lo) // 2
            if present(mid):
                hi = mid
            else:
                lo = mid
    slots = {
        c.symbol: {33120 + c.phase: i >= hi}
        for i, k in enumerate(positions)
        for c in candidates[k]
    }
    return OpenSample(frozenset(seen), slots)


def needs_replay(c, slots, evidence):
    """Conservatively skip clocks that already have every requested slot."""
    if c.phase != c.wait_phase or (
        evidence is not None
        and (evidence.lunch_members or evidence.lunch_add is not None)
    ):
        return True
    grid = snapshot_clock._lunch_grid(c.step, c.phase, c.offset_ms, delayed=c.delayed)
    if c.delayed and c.phase == c.step - 1:
        grid -= c.step
    for at, present in slots.items():
        if at == 54090:
            current = c.offset_ms < 200 and not c.delayed
        elif at in (33126, 33127):
            current = at >= snapshot_clock._preopen_floor(
                c.step, c.offset_ms, compressed=True, delayed=c.delayed
            )
        else:
            current = at in grid
        if bool(current) != bool(present):
            return True
    return False


def adjust(frame, slots, img, clock):
    """Change repeats on a diagnostic copy only. Never extend past native IMG."""
    seconds = frame.seconds.to_numpy()
    target = set(seconds)
    for at, present in slots.items():
        if at == 54090:
            raw = l2._time_sec(img.time_ms.to_numpy())
            can_extend = (
                len(raw) > 0
                and max(raw) >= at
                and clock.phase == at % clock.step
                and (
                    clock.step == 30
                    or at in raw
                    or not np.any((raw > at - clock.step) & (raw < at) & (raw % 1 == 0))
                )
            )
            if present and not can_extend:
                continue
        elif at in (33126, 33127):
            if (clock.step, clock.phase, at) not in ((60, 6, 33126), (30, 7, 33127)):
                raise ValueError("Slot outside pre-open clock")
        else:
            mark, shift = _position(clock)
            if not -3000 <= mark <= 19000 or at - shift not in LUNCH:
                raise ValueError("Slot outside audited windows")
            nearby = seconds[np.abs(seconds - at) <= 1]
            if len(nearby) > 1:
                continue
            if len(nearby):
                at = int(nearby[0])
        if present:
            target.add(at)
        else:
            target.discard(at)
    return sample_static(frame, np.array(sorted(target)))
