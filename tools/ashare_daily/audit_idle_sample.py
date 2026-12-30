"""Sample Wind timestamps to audit two lunch gaps and the last close repeat.

This experiment only proposes presence/absence of static slots. The caller
still needs to check the original TDX book, prints and session coverage before
trying a change on a copy. The fitted clock alone cannot certify a quiet book.
"""

from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

from audit_auction_sample import _seconds, _validate_id


LUNCH = (46380, 46500)  # 12:53 and 12:55
LAST = 54090  # 15:01:30


def read_idle(wind_root, day, symbol):
    """Return sorted seconds for the two adjacent lunch windows and the close."""
    _validate_id(day, symbol)
    ticks = []
    last = -1
    with (Path(wind_root) / symbol / "行情.csv").open("rb") as stream:
        next(stream, None)
        for line in stream:
            if not line.strip():
                continue
            code, _, date, tick, _ = line.split(b",", 4)
            if code != symbol.encode() or date != day.encode():
                raise ValueError("Wind identity mismatch")
            sec = _seconds(int(tick))
            if not last < sec <= LAST:
                raise ValueError("Unordered clock or legacy Wind export")
            if 46260 <= sec < 46620 or sec >= 54000:
                ticks.append(sec)
            last = sec
    if last < 54000 or not ticks or ticks[0] >= 46380:
        raise ValueError("Missing lunch or closing session")
    return tuple(ticks)


@dataclass(frozen=True)
class IdleResult:
    anchors: frozenset[str]
    slots: dict[str, dict[int, bool]]
    bounds: dict[str, tuple[int | None, ...]]
    uncertain: dict[str, frozenset[int]]
    reason: str = ""


def _position(clock):
    # Wrap the phase immediately preceding the minute to its negative side.
    # SH phase 29 delayed by one second may actually belong to the next minute.
    width = clock.step * 1000
    raw = (clock.phase + int(clock.delayed)) * 1000 + clock.offset_ms
    turns = (raw + width - 20000) // width
    return raw - turns * width, clock.wait_phase - turns * clock.step


def _present(ticks, sec):
    # A one-second clock displacement is a present slot. Do not count such
    # a displacement as an extra repeat or use it to predict a missing row.
    nearby = sum(t in ticks for t in (sec - 1, sec, sec + 1))
    if nearby > 1:
        raise ValueError("Ambiguous idle tick")
    return bool(nearby)


def calibrate_idle(clocks, read_times):
    """Infer same-day presence of supported repeats from a sparse time sample.

    read_times(symbol) returns ordered seconds, like read_idle. Bounds are
    observed brackets in milliseconds. Lunch uses (last present, first absent,
    last absent, first present); the close uses (last present, first absent).
    Unverified or conflicting slots are left out of the proposal.
    """
    clocks = sorted(clocks, key=lambda c: c.symbol)
    if not clocks:
        return IdleResult(frozenset(), {}, {}, {}, "no clocks")
    if len({c.day for c in clocks}) != 1 or len({c.symbol for c in clocks}) != len(
        clocks
    ):
        raise ValueError("Expected one day with distinct symbols")
    if {c.step for c in clocks} != {30, 60}:
        return IdleResult(frozenset(), {}, {}, {}, "both markets required")

    lunch, close = defaultdict(list), defaultdict(list)
    for c in clocks:
        mark, shift = _position(c)
        if -3000 <= mark <= 19000:
            lunch[mark].append((c, shift))
        if c.phase == LAST % c.step:
            close[1000 * int(c.delayed) + c.offset_ms].append((c, 0))

    anchors, cache, bounds = set(), {}, {}
    slots = {c.symbol: {} for c in clocks}
    uncertain = defaultdict(set)

    def sample(member, event):
        c, shift = member
        if c.symbol not in cache:
            anchors.add(c.symbol)
            times = tuple(read_times(c.symbol))
            if (
                not times
                or not 54000 <= times[-1] <= LAST
                or any(int(t) != t for t in times)
                or any(a >= b for a, b in pairwise(times))
                or not any(46260 <= t < 46380 for t in times)
            ):
                raise ValueError("Insufficient or unordered anchor clock")
            cache[c.symbol] = frozenset(times)
        ticks = cache[c.symbol]
        if event == LAST:
            return LAST in ticks
        at = event + shift
        if not all(_present(ticks, t) for t in (at - c.step, at + c.step)):
            raise ValueError("Missing adjacent lunch heartbeat")
        return _present(ticks, at)

    def infer(groups, event, label):
        marks = sorted(groups)
        observed = {}

        def probe(i):
            if i not in observed:
                observed[i] = sample(groups[marks[i]][0], event)
            return observed[i]

        def cut(left, right):
            if probe(left) == probe(right):
                raise ValueError("Unbracketed edge")
            while right - left > 1:
                middle = (left + right) // 2
                if probe(middle) == probe(left):
                    left = middle
                else:
                    right = middle
            return marks[left], marks[right]

        end = len(marks) - 1
        if event == LAST:
            if end < 2:
                raise ValueError("Insufficient closing phases")
            start_seen, end_seen = probe(0), probe(end)
            if not start_seen and end_seen:
                raise ValueError("Inverted closing edge")
            if start_seen == end_seen:
                if probe(end // 2) != start_seen:
                    raise ValueError("Nonmonotone closing edge")
                edges = (marks[-1], None) if start_seen else (None, marks[0])
            else:
                edges = cut(0, end)
            present = {m for m in marks if edges[0] is not None and m <= edges[0]}
        else:
            if end < 4 or marks[0] >= 0 or marks[-1] < 17000:
                raise ValueError("Insufficient lunch phases")
            middle = min(range(len(marks)), key=lambda i: abs(marks[i] - 5000))
            if not probe(0) or probe(middle) or not probe(end):
                raise ValueError("Missing evidence for a single lunch gap")
            edges = (*cut(0, middle), *cut(middle, end))
            if edges[1] == edges[2]:
                raise ValueError("Isolated missing sample")
            present = {m for m in marks if m < edges[1] or m > edges[2]}

        bounds[label] = edges
        # Check the opposite end of each boundary cohort. A contradiction
        # vetoes the whole cohort, including both directly observed names.
        mixed = set()
        for m in edges:
            if m is not None and len(groups[m]) > 1:
                if sample(groups[m][-1], event) != (m in present):
                    mixed.add(m)
        for m, members in groups.items():
            for c, shift in members:
                if m in mixed:
                    uncertain[c.symbol].add(event + shift)
                else:
                    slots[c.symbol][event + shift] = m in present

    try:
        infer(lunch, LUNCH[0], "12:53")
        infer(lunch, LUNCH[1], "12:55")
        infer(close, LAST, "15:01:30")
        # A stock sampled at one edge also checks any other proposed slot
        # on its clock. Do not query additional symbols for this cross-check.
        for symbol, ticks in cache.items():
            for sec, expected in slots[symbol].items():
                seen = LAST in ticks if sec == LAST else _present(ticks, sec)
                if expected != seen:
                    raise ValueError("Other anchor evidence contradicts the interval")
    except (OSError, TypeError, ValueError, OverflowError) as exc:
        return IdleResult(frozenset(anchors), {}, {}, {}, str(exc))
    return IdleResult(
        frozenset(anchors),
        slots,
        bounds,
        {s: frozenset(times) for s, times in uncertain.items()},
    )
