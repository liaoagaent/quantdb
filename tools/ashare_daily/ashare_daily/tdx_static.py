"""Infer static sampling windows from TDX IMG/TCK observations only.

The daily builder uses the weighted estimates. Independent trials can also
run the conservative clock. An individual missing packet is never sufficient.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from . import l2, l2_io, tdx_close, tdx_only
from .book_replay import clock_candidates
from .snapshot_clock import _sh_wait_phase, _lunch_grid
from .static_sampling import sample_static
from .tdx_close import early_close as _early_close
from .tdx_close import terminal_repeat as _terminal_repeat
from .tdx_lunch import bounds_1253, bounds_1255, edge_bounds, envelopes
from .tdx_wait import stable_center_window, wait_windows
from backend.shared.stock_utils import StockCodeUtil


def _lunch_repeat(book, seconds, at):
    """Check every packet at this time against an earlier raw lunch book."""
    ids = np.flatnonzero(seconds == at)
    if not len(ids) or not ids[0]:
        return False
    prev = ids[0] - 1
    if not 41403 < seconds[prev] < at or np.any(np.diff(ids) != 1):
        return False
    return tdx_close.same_book(book, prev, ids)


def observation(root: Path, day: str, symbol: str):
    """Recover the trade offset and count native packets before reconstruction."""
    folder = root / f"dt={day}"
    header, book = l2_io.read_img_arrays(folder / "img" / f"{symbol}.bin.gz")
    meta, tape = l2_io.read_colbin(folder / "tck" / f"{symbol}.bin.gz")
    if header["version"] != 2 or any(
        h["symbol"] != symbol or str(h["date"]) != day for h in (header, meta)
    ):
        raise ValueError(f"{day} {symbol}: unexpected input identity or version")
    step = {"SH": 30, "SZ": 60}[StockCodeUtil.exchange(symbol)]
    ticks = tape["time_ms"]
    channels = np.unique(tape["channel"][ticks <= 150000000])
    t = l2._time_sec(book["time_ms"])
    times = np.unique(t)
    early = times[times < 33300]
    if len(channels) != 1 or channels[0] <= 0 or not len(early):
        raise ValueError(f"{day} {symbol}: ambiguous channel or missing pre-open clock")
    phase = int(early[-1]) % step
    am = times[(times >= 33300) & (times < 41404)]
    delayed = int(
        step == 30
        and len(am) > 10
        and np.count_nonzero((am - phase) % 3 == 1) > len(am) / 2
    )
    wait_phase = _sh_wait_phase(times, phase) if step == 30 and not delayed else phase
    trade = (tape["rec_type"] == 1) & ~np.isin(tape["exec_type_or_side"], [67, 80])
    valid = book["totals_valid"][:, 1].astype(bool)
    cuts = clock_candidates(
        np.rint(l2._time_sec(ticks[trade]) * 1000).astype(np.int64),
        tape["volume_shares"][trade].astype(np.int64).cumsum(),
        np.rint(t[valid] * 1000).astype(np.int64),
        book["total_volume_shares"][valid].astype(np.int64),
    )
    if cuts is None or not len(cuts) or cuts[0] < 0 or cuts[-1] >= 3000:
        raise ValueError(f"{day} {symbol}: missing TDX clock offset")
    offset = int(cuts[(len(cuts) - 1) // 2])
    ms = (phase + delayed) * 1000 + int(offset)
    half = step // 2
    slot = 34020 + (wait_phase + half) % step - half
    shift = phase - step * int(ms >= 20000)
    raw_ms = book["time_ms"]
    fractional = t[(raw_ms > 150000000) & (raw_ms % 1000 != 0)]
    pulses = [np.count_nonzero(t == slot + delta) for delta in (-60, -30, 0, 30, 60)]
    obs = {
        "day": day,
        "symbol": symbol,
        "channel": int(channels[0]),
        "step": step,
        "phase": phase,
        "delayed": delayed,
        "offset_ms": int(offset),
        "offset_min": int(cuts[0]),
        "offset_max": int(cuts[-1]),
        "wait_phase": wait_phase,
        "mark": (ms + half * 1000) % (step * 1000) - half * 1000,
        "slot": slot,
        "joint": shift * 1000 + delayed * 1000 + int(offset),
        "shift": shift,
        "pulse60": 2 * pulses[2] - pulses[0] - pulses[4],
        "pulse30": 2 * pulses[2] - pulses[1] - pulses[3],
        "delay_ms": round((fractional[0] - 54000) * 1000) if len(fractional) else None,
        "terminal_repeat": bool(phase == 90 % step and _terminal_repeat(book)),
        "terminal_gap": bool(
            phase == 90 % step
            and not delayed
            and 200 <= offset < 500
            and tdx_close.terminal_gap(book)
        ),
        "bracketed_count": (
            tdx_close.bracketed_count(book)
            if step == 30 and phase == wait_phase == 0 and not delayed and offset < 500
            else -1
        ),
    }
    # Require one heartbeat per slot even when a supplier sends duplicate packets.
    noon = times[(times > 41403) & (times < 46800)]
    probes = 43200 + np.arange(60) * 60 + shift
    hits = np.isin(probes, noon)
    if step == 30:
        hits |= np.isin(probes - 1, noon) | np.isin(probes + 1, noon)
    obs.update(enumerate(hits.tolist()))
    joint = obs["joint"]
    obs["repeat53"] = bool(
        hits[53] and 1000 <= joint < 9000 and _lunch_repeat(book, t, 46380 + phase)
    )
    obs["repeat55"] = bool(
        hits[55]
        and (0 <= joint < 1000 or 15000 <= joint < 16000)
        and _lunch_repeat(book, t, 46500 + shift)
    )
    return obs


def scan(root, day, active, workers):
    read = partial(observation, root, day)
    if workers <= 1:
        return pd.DataFrame([read(symbol) for symbol in active])
    with ProcessPoolExecutor(workers) as pool:
        return pd.DataFrame(list(pool.map(read, active, chunksize=6)))


def read_session(root, day, workers):
    active, _ = tdx_only.inventory(root, day, require_v2=True)
    return scan(root, day, active, workers)


@dataclass(frozen=True)
class Proposal:
    symbol: str
    phase: int
    offset_ms: int
    wait_phase: int
    delayed: bool
    # second, desired presence, source of the estimate
    slots: tuple[tuple[int, bool, str], ...]
    # Only the separate weighting experiment may skip a native wait repeat.
    weight_reported_wait: bool = False


def _historical_bounds(history, sh):
    if len(history) < 3:
        return None
    a, b = [q[q.step.eq(30)].set_index("symbol") for q in history[-3:-1]]
    cur = sh[sh.joint.between(0, 15999)].set_index("symbol")
    idx = cur.index.intersection(a.index).intersection(b.index)
    if not len(idx):
        return None
    g = cur.loc[idx]
    return envelopes(
        g.joint.to_numpy(),
        g.channel.to_numpy(),
        g[[55]].to_numpy(),
        b.loc[idx, [55]].to_numpy(),
        a.loc[idx, [55]].to_numpy(),
    )[0]


def _lunch_gap(mark, span, width):
    """The gap must cover the mark for all tied starts or for none."""
    if span is not None:
        lo, hi = span
        if hi <= mark < lo + width:
            return True
        if mark < lo or mark >= hi + width:
            return False
    return None


def _lunch_slots(c, spans, *, weighted=False):
    if c.phase != c.wait_phase:
        return []
    ms = c.joint
    requests = []
    if 1000 <= ms < 9000:
        requests.append((46380 + c.phase, 7000, ["sz_1253"]))
    if 0 <= ms < 1000 or 15000 <= ms < 16000:
        names = ["edge_1255"] if c.step == 30 else ["sh_1255", "prior_1255", "sz_1255"]
        requests.append((46500 + c.shift, 15000, names))
    if not requests:
        return []
    grid = _lunch_grid(c.step, c.phase, c.offset_ms, delayed=c.delayed)
    if c.delayed and c.phase == c.step - 1:
        grid -= c.step
    slots = []
    for at, width, names in requests:
        choices = {name: _lunch_gap(ms, spans.get(name), width) for name in names}
        definite = [(k, v) for k, v in choices.items() if v is not None]
        if definite and len({v for _, v in definite}) == 1:
            name, gap = definite[0]
            if gap:
                # The base grid may already label an IMG packet "clock".
                # Weighting needs a separate check on the actual IMG book.
                native = c.native53 if width == 7000 else c.native55
                if native:
                    if not weighted or not (
                        c.repeat53 if width == 7000 else c.repeat55
                    ):
                        continue
            # For cross-market extrapolation the SH trough and the contrast
            # between its two edges must agree, including when adding a beat.
            if (
                name == "sh_1255"
                and _lunch_gap(ms, spans.get("edge_1255"), width) != gap
            ):
                continue
            if (at in grid) == gap:
                if gap and native:
                    name = "repeat_" + name
                slots.append((int(at), not bool(gap), name))
    return slots


def _weight_windows(wait, spans, sh):
    """Optional estimates, kept separate from the conservative clock."""
    windows = {}
    if "history" in wait and len(wait) >= 2:
        left = max(lo for lo, _ in wait.values())
        right = min(hi for _, hi in wait.values())
        if left < right:
            mid = (left + right) // 2
            # Use only the inner half of the shortest 2 s search window
            # when agreement comes from two variants of the same history.
            windows["core"] = (mid - 500, mid + 500)
            # Anchor the shortest search width at the latest supported
            # right edge. Keep the narrower rules for all other cuts.
            end = max(hi for _, hi in wait.values())
            windows["wait_tail"] = (end - 2000, end)
            if "stability" in wait:
                # Phase controls and same-instrument history both detected
                # the gap. Test the middle of the three search widths on SH.
                center = sum(wait["history"]) // 2
                windows["sh_wait"] = (center - 1125, center + 1125)
    prior = spans.get("prior_1255")
    if prior is not None:
        windows["sh_prior"] = prior
        # With no SH heartbeat at the 12:53 probes, a shared outage
        # origin is a hypothesis. Require SZ evidence for an earlier cut
        # than the baseline 1.25 s and keep the 7 s window length fixed.
        sz = spans.get("sz_1253")
        if not sh[53].any() and sz is not None and sz[1] < 1250:
            mid = sum(prior) // 2
            windows["sh_sparse"] = (mid, mid + 7000)
    return windows


def _weighted_edges(history, sh, sz, spans):
    """Additional 12:55 hypotheses, kept out of the ordinary lunch votes."""
    current = spans["sh_1255"]
    if current is None:
        return {}
    if spans["edge_1255"] is None:
        other = bounds_1255(sz, 55)
        if other and max(current[0], other[0]) > min(current[1], other[1]):
            # With no two-sided SH contrast, test equal market weights.
            # Retain the uncertainty on both endpoints, including half ticks.
            return {
                "balanced": tuple(
                    (a + b) / 2 for a, b in zip(current, other, strict=True)
                )
            }
        return {}
    prior = _historical_bounds(history, sh)
    if prior and max(current[0], prior[0]) <= min(current[1], prior[1]):
        return {"joint_1255": (min(current[0], prior[0]), max(current[1], prior[1]))}
    return {}


def _cut_range(c, mark):
    return mark + c.offset_min - c.offset_ms, mark + c.offset_max - c.offset_ms


def _covered(c, mark, window):
    if window is None:
        return False
    start, end = _cut_range(c, mark)
    return window[0] <= start <= end < window[1]


def _extra_lunch(c, spans, windows, slots, *, late=False):
    """Do not let a single median tick decide an ambiguous edge."""
    if c.phase != c.wait_phase or not windows.keys() & {
        "sh_prior",
        "balanced",
        "joint_1255",
    }:
        return
    ms = c.joint
    if not 0 <= ms < 16000:
        return
    lo, hi = _cut_range(c, ms)
    grid = _lunch_grid(c.step, c.phase, c.offset_ms, delayed=c.delayed)
    if c.delayed and c.phase == c.step - 1:
        grid -= c.step
    used = {at for at, _, _ in slots}
    at = 46500 + c.shift
    if at not in used and (0 <= lo <= hi < 1000 or 15000 <= lo <= hi < 16000):
        if "balanced" in windows:
            remove = at in grid
            if all(
                _lunch_gap(t, windows["balanced"], 15000) == remove for t in (lo, hi)
            ) and (not remove or not c.native55 or c.repeat55):
                name = "repeat_balanced" if remove and c.native55 else "balanced"
                slots.append((at, not remove, name))
        if (
            "joint_1255" in windows
            and _lunch_gap(ms, spans.get("edge_1255"), 15000) is None
            and c.phase == 15
            and at not in grid
            and lo >= 15000 + windows["joint_1255"][1]
        ):
            slots.append((at, True, "joint_1255"))
    if "sh_prior" not in windows:
        return
    if c.step == 60:
        # Only consider the unresolved front edge. A direct SZ decision
        # always takes precedence over the cross-market hypothesis.
        at = 46380 + c.phase
        if (
            1000 <= lo <= hi < 1250
            and at not in used
            and at in grid
            and _covered(c, ms, windows.get("sh_sparse"))
            and _lunch_gap(ms, spans.get("sz_1253"), 7000) is None
            and (not c.native53 or c.repeat53)
        ):
            slots.append((at, False, "repeat_sz_edge" if c.native53 else "sz_edge"))
        return
    at = 46500 + c.shift
    # At phase zero the same clock fit can put a stock on the uncertain
    # 15:01:30 boundary. Only a joint late-close decision may cross it.
    opening = (0 if late else 200) <= lo <= hi < 1000
    closing = 15000 <= lo <= hi < 16000
    if (
        at not in used
        and (opening or closing)
        and _lunch_gap(ms, spans.get("edge_1255"), 15000) is None
    ):
        start, end = windows["sh_prior"]
        if lo >= end and hi < start + 15000:
            if at in grid and not c.native55:
                slots.append((at, False, "sh_prior"))
        elif (hi < start or lo >= end + 15000) and at not in grid:
            slots.append((at, True, "sh_prior"))
    at = 46380 + c.phase
    if at in used or "sh_sparse" not in windows:
        return
    start, end = windows["sh_sparse"]
    if start <= lo and hi < 2000 and at in grid and not c.native53:
        slots.append((at, False, "sh_sparse"))
    elif end <= lo and hi < 9000 and at not in grid:
        slots.append((at, True, "sh_sparse"))


def _wait_source(c, stable_sh, wait, windows, slots):
    tail = windows.get("wait_tail")
    if tail and (stable_sh or c.step == 60):
        # A near-zero phase may also sit at the 12:55 front edge. Do not
        # reweight that edge in isolation. Both historical and current
        # boundaries must support it for the entire trade-clock interval.
        joint = windows.get("joint_1255")
        if (
            joint
            and c.phase == c.wait_phase == 0
            and not c.delayed
            and _covered(c, c.joint, (joint[1], 1000))
            and _covered(c, c.mark, (tail[1] - 2250, tail[1]))
            and not any(at == 46500 for at, _, _ in slots)
            and 46500 in _lunch_grid(c.step, c.phase, c.offset_ms)
        ):
            if c.native55 and not c.repeat55:
                # The raw book vetoes the pair, including its wait half.
                return None
            label = "repeat_joint_1255" if c.native55 else "joint_1255"
            slots.append((46500, False, label))
            return "wait_tail"
        if _covered(c, c.mark, tail):
            return "wait_tail"
    for source, (lo, hi) in wait.items():
        if (source == "stability" or stable_sh) and lo <= c.mark < hi:
            return source
    if _covered(c, c.mark, windows.get("core")):
        return "core"
    if stable_sh:
        for name in ("sh_wait", "sh_median"):
            if _covered(c, c.mark, windows.get(name)):
                return name
    return None


def infer(history, *, weighted=False):
    """Use only current and preceding native session observations."""
    if not history or any(
        x.empty or x.symbol.duplicated().any() or x.day.nunique() != 1 for x in history
    ):
        raise ValueError("Expected a unique active universe for each date")
    days = [str(x.day.iat[0]) for x in history]
    if days != sorted(set(days)):
        raise ValueError("Expected increasing TDX sessions")
    current = history[-1]
    sh, sz = current[current.step.eq(30)], current[current.step.eq(60)]
    spans = {"sz_1253": bounds_1253(sz, 53), "sh_1255": bounds_1255(sh, 55)}
    if spans["sh_1255"] is not None:
        spans["edge_1255"] = edge_bounds(sh, 55)
    else:
        spans["sz_1255"] = edge_bounds(sz, 55)
        spans["edge_1255"] = spans["sz_1255"]
        spans["prior_1255"] = _historical_bounds(history, sh)
    early = _early_close(sh)
    late = bool(weighted and not early and tdx_close.late_close(history))
    closing = (
        tdx_close.channel_close(sh) if weighted and not early and not late else set()
    )
    gaps = tdx_close.early_gaps(current) if weighted and early else set()
    wait = wait_windows(history)
    # Disjoint estimates imply conflicting evidence about a single outage.
    if wait and max(lo for lo, _ in wait.values()) >= min(
        hi for _, hi in wait.values()
    ):
        wait = {}
    windows = _weight_windows(wait, spans, sh) if weighted else {}
    if weighted:
        windows.update(_weighted_edges(history, sh, sz, spans))
    if "sh_wait" in windows:
        median = stable_center_window(history)
        if median is not None:
            windows["sh_median"] = median
    stable = (
        set.intersection(
            *[set(zip(x.symbol, x.channel, strict=True)) for x in history[-3:]]
        )
        if len(history) >= 3
        else set()
    )
    proposals = {}
    rows = current.assign(native53=current[53], native55=current[55])
    for c in rows.itertuples(index=False):
        slots = _lunch_slots(c, spans, weighted=weighted)
        omit_close = (
            late
            and c.phase == c.wait_phase == 90 % c.step
            and not c.delayed
            and 0 <= c.offset_min <= c.offset_max < 200
        )
        if weighted:
            _extra_lunch(c, spans, windows, slots, late=omit_close)
        stable_sh = c.step == 30 and (c.symbol, c.channel) in stable
        source = _wait_source(c, stable_sh, wait, windows, slots)
        if source:
            slots.append((int(c.slot), False, source))
        reweight = source == "wait_tail" or (
            c.step == 60
            and "sh_wait" in windows
            and _covered(c, c.mark, wait.get("stability"))
        )
        if (
            early
            and c.phase == 90 % c.step
            and not c.delayed
            and 200 <= c.offset_ms < 500
            and c.terminal_repeat
        ):
            slots.append((54090, True, "early_close"))
        elif c.symbol in closing:
            slots.append((54090, True, "channel_close"))
        elif c.symbol in gaps:
            slots.append((54090, True, "early_gap"))
        elif omit_close:
            slots.append(
                (54090, False, "late_repeat" if c.terminal_repeat else "late_clock")
            )
        if slots:
            proposals[c.symbol] = Proposal(
                c.symbol,
                c.phase,
                c.offset_ms,
                c.wait_phase,
                bool(c.delayed),
                tuple(slots),
                reweight,
            )
    return proposals, {
        "days": days,
        "peers": len(current),
        "lunch": spans,
        "wait": wait,
        "early_close": early,
        "candidates": len(proposals),
        **(
            {
                "weight_windows": windows,
                "channel_close": len(closing),
                "early_gap": len(gaps),
                "late_close": late,
            }
            if weighted
            else {}
        ),
    }


def plan(raw_root, day, peers, workers, prior_days=(), *, weighted=False):
    days = [*prior_days, day]
    if days != sorted(set(days)) or any(
        len(d) != 8 or datetime.strptime(d, "%Y%m%d").strftime("%Y%m%d") != d
        for d in days
    ):
        raise ValueError("Expected unique earlier TDX dates in ascending order")
    history = [read_session(raw_root, d, workers) for d in prior_days]
    history.append(scan(raw_root, day, peers, workers))
    return infer(history, weighted=weighted)


def apply(snap, deal, order, symbol, proposal):
    """Reweight only verified static repeats. Preserve the native frame."""
    info = {"added": 0, "removed": 0, "reported_removed": 0}
    if proposal is None:
        return snap, info
    if symbol != proposal.symbol or any(
        snap.attrs.get("tdx_" + k) != getattr(proposal, k)
        for k in ("phase", "delayed", "offset_ms", "wait_phase")
    ):
        raise ValueError(f"{symbol}: stale TDX timing evidence")
    t = snap.seconds.to_numpy()
    target = set(t)
    events = np.r_[deal.seconds.to_numpy(), order.seconds.to_numpy()]
    inferred = set(t[snap._row_source.eq("clock").to_numpy()])
    for at, present, name in proposal.slots:
        native_wait = (
            proposal.weight_reported_wait
            and 33960 <= at < 34200
            and (
                name == "wait_tail"
                or (name == "stability" and StockCodeUtil.exchange(symbol) == "SZ")
            )
        )
        native_close = at == 54090 and name == "late_repeat"
        if not present and at not in inferred and not (native_wait or native_close):
            continue
        if 33960 <= at < 34200:
            if present or np.any((events >= 33960) & (events < 34200)):
                continue
        elif 41404 <= at < 46800:
            if np.any((events > 41403) & (events < 46800)):
                continue
            step = 30 if StockCodeUtil.exchange(symbol) == "SH" else 60
            if at - step not in target or at + step not in target:
                continue
            if not present and snap.attrs.get("tdx_lunch_added") == at:
                continue
        elif at == 54090:
            if np.any((events > 54000) & (events <= at)):
                continue
            if present:
                if (
                    name not in {"early_close", "channel_close", "early_gap"}
                    or not 54000 <= t[-1] < at
                ):
                    continue
            elif name not in {"late_repeat", "late_clock"} or t[-1] != at:
                continue
        else:
            raise ValueError("Unsupported static sampling window")
        if present:
            target.add(at)
        else:
            target.discard(at)
    if target == set(t):
        return snap, info
    view, edits = sample_static(snap, np.asarray(sorted(target)))
    if view is not snap:
        added = int(view._row_source.eq("trial").sum())
        skipped = set(t) - set(view.seconds)
        # Treat a linked pair as one decision. A veto in either static
        # window must also protect the other from a partial correction.
        if len(proposal.slots) > 1 and any(
            name in {"joint_1255", "repeat_joint_1255", "late_clock", "late_repeat"}
            for _, _, name in proposal.slots
        ):
            actual = set(view.seconds)
            if any((at in actual) != present for at, present, _ in proposal.slots):
                return snap, info
        # Native lunch rows were normalized to "clock" upstream. Count
        # these once as native when a verified repeat receives zero weight.
        native_lunch = sum(
            name.startswith("repeat_") and at in skipped and at in inferred
            for at, _, name in proposal.slots
        )
        info.update(
            added=added,
            removed=len(snap) + added - len(view),
            reported_removed=native_lunch
            + sum(v for k, v in edits.items() if k.endswith("_reported")),
        )
    return view, info
