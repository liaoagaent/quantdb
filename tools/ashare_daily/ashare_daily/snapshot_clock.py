"""Align the auction and lunch clocks used by the L2 snapshot factors."""

import sys

import numpy as np
import pandas as pd

from .common import REPO_ROOT

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.shared.stock_utils import StockCodeUtil  # noqa: E402


def _in_auction_gap(step, phase, delayed, offset_ms, gap_ms):
    """A recorded gap is scoped to one session and one minute of feed time."""
    if gap_ms is None or offset_ms is None:
        return False
    start, end = gap_ms
    if not 0 <= start < end <= 60000:
        raise ValueError("Expected 0 <= auction gap start < end <= 60000 ms")
    # Shanghai repeats twice a minute, Shenzhen once. An offset can wrap
    # the phase back across a heartbeat boundary.
    period = step * 1000
    tick = ((phase + int(delayed)) * 1000 + offset_ms) % period
    return start <= tick < end or (step == 30 and start <= tick + period < end)


def legacy_gap_second(step, phase, delayed, offset_ms, gap_ms, minute):
    """Locate one repeat, if uniquely identified by the recorded legacy gap."""
    if minute not in range(26, 30) or gap_ms is None:
        raise ValueError("Expected a legacy Wind gap in 09:26 through 09:29")
    if not _in_auction_gap(step, phase, delayed, offset_ms, gap_ms):
        return None
    start, end = gap_ms
    candidates = [
        t
        for t in range(phase, 60, step)
        if start <= (t + int(delayed)) * 1000 + offset_ms < end
    ]
    if len(candidates) != 1:
        return None
    return 32400 + minute * 60 + candidates[0]


def _lunch_grid(step: int, phase: int, offset_ms=None, *, delayed=False) -> np.ndarray:
    # Estimate the number of repeated quotes from the feed clock. The end
    # of the grid also determines the interpolated mid at afternoon trades.
    # Counts are empirical (see the 20261218 replay), not exchange rules.
    if step == 30:
        count = 179 if not phase else 177 + sum(phase >= x for x in (4, 8, 15))
    else:
        count = 88 if not phase else 87 + sum(phase >= x for x in (9, 15))
    if offset_ms is not None:
        # The time field is whole seconds. Use the inferred fractional
        # offset only for boundary decisions, never for deal interpolation.
        clock = phase + offset_ms / 1000
        if step == 60:
            count = 89 - int(0.35 <= clock < 15.4) - int(1.25 <= clock < 8.3)
        elif phase == 0:
            count = 179 if 0.04 <= clock < 0.45 else 178
        elif phase == 1:
            count = 178 if 1.04 <= clock < 1.25 else 177
        elif phase == 29:
            count = 180 if clock >= 29.04 else 179
        else:
            # A late Shanghai trading clock can cross a lunch cutoff even
            # though the static quotes keep their original integer seconds.
            # 8.234 s and 8.249 s bracket the middle cutoff on two replays.
            count = 177 + sum(clock + int(delayed) >= x for x in (4.04, 8.24, 15.4))
    # Full exports show the gaps at 12:55 and then 12:53. Omitting the
    # first one or two repeats instead preserves the row count but changes
    # the time weights used by micro_qsp_time.
    if step == 60:
        start = 41460
    else:
        # At phase 29 the missing slot is a boundary repeat. The caller
        # may also shift the whole grid back one step across the open.
        boundary = phase <= 3 or (phase == 29 and count == 179)
        start = 41430 if boundary else 41400
    grid = np.arange(start + phase, 46800, step)
    gaps = np.array([46500, 46380]) + phase
    return grid[~np.isin(grid, gaps[: len(grid) - count])]


def _sh_lunch_marks(marks, seconds):
    """Anchor each SH lunch slot independently to a unique nearby IMG time."""
    raw = np.unique(seconds[(seconds > 41403) & (seconds < 46800)])
    if not len(raw):
        return marks
    # Duplicated queue packets are a single observation. A conflicting
    # second, a fractional tick or an empty slot gives no authority to move.
    lo = raw.searchsorted(marks - 1)
    hi = raw.searchsorted(marks + 1, side="right")
    idx = np.flatnonzero(hi - lo == 1)
    observed = raw[lo[idx]]
    move = (observed % 1 == 0) & (marks[idx] > 41403) & (observed != marks[idx])
    result = marks.copy()
    result[idx[move]] = observed[move]
    return result


def _sh_lunch_endpoint(marks, phase, wait_phase):
    """Use the confirmed idle phase for the last carry before 13:00 only."""
    # _sh_wait_phase requires a native idle anchor, no conflicting idle ticks
    # and a stable morning cadence. Preserve all per-slot anchors and counts.
    # The last carry is the interpolation endpoint for the first PM prints.
    if wait_phase != phase - 1 or not len(marks) or marks[-1] != 46770 + phase:
        return marks
    result = marks.copy()
    result[-1] = 46770 + wait_phase
    return result


def _carry(row: pd.DataFrame, marks: np.ndarray) -> pd.DataFrame:
    if len(row) == 1:
        row = row.iloc[np.zeros(len(marks), dtype=int)]
    out = row.copy()
    out["seconds"] = marks.astype(float)
    if "_row_source" in out:
        out["_row_source"] = "clock"
    if "time" in out:
        out["time"] = (
            marks // 3600 * 10000 + marks // 60 % 60 * 100 + marks % 60
        ) * 1000
    # Wind reports a cumulative trade count, including on static repeats.
    for col in ("volume", "amount"):
        if col in out:
            out[col] = 0
    return out


def _sh_wait_phase(seconds, phase):
    """Confirm an earlier idle phase independently of the AM trading grid."""
    earlier = phase - 1
    if earlier <= 3:
        return phase
    lunch = seconds[(seconds > 41403) & (seconds < 46800)]
    # A compressed book can be silent throughout lunch. In that case
    # require the first static 09:25 beat, after the auction result.
    wait = seconds[(seconds > 33903) & (seconds < 34200)]
    if len(lunch):
        if lunch[0] != 41400 + earlier:
            return phase
    elif not len(wait) or wait[0] != 33900 + earlier:
        return phase
    if (lunch % 30 != earlier).any() or (wait % 30 != earlier).any():
        return phase
    am = seconds[(seconds >= 33300) & (seconds < 41404)]
    if len(am) < 100 or ((am - phase) % 3 == 0).mean() < 0.95:
        return phase
    return earlier


def _sh_post_marks(marks, ts, phase, idle):
    """Use the later idle anchor only for inferred post-close repeats."""
    # During the first minute the feed may still use the trading phase.
    first = ts[(ts >= 54003) & (ts < 54060)]
    start = 54003 if len(first) and (first % 30 == idle).all() else 54060
    # In a mixed first minute an early report still owns its individual
    # slot. Move that mark onto it so the usual deduplication keeps the print.
    early = (marks >= 54003) & np.isin(marks - 1, first)
    mask = ((marks >= start) | early) & (marks < 54090) & (marks % 30 == phase)
    marks[mask] -= 1


def _sh_boundary_grid(ts, am, phase, delayed, offset_ms):
    """Check the SH boundary second separately from the continuous grid."""
    grid = (phase + int(delayed)) % 3
    # A feed straddling seconds 2 and 0 can already be on the zero
    # boundary at the open, even when most morning updates are on 2.
    if grid == 2 and len(am) > 10 and np.count_nonzero(am % 3 == 0) > len(am) / 20:
        grid = 0
    end = phase % 3
    if end != 2 or len(am) < 100:
        return grid, end
    # At a near-second offset, both the morning open and the start of
    # closing auction can land on zero. A real 13:00:02 is then a separate
    # update, not a replacement for the suppressed reopening heartbeat.
    if (
        not delayed
        and offset_ms is not None
        and 990 <= offset_ms < 1000
        and grid == 2
        and 34200 in ts
        and 53820 in ts
        and 46802 in ts
    ):
        return 0, 0
    if (
        delayed
        and np.mean(am % 3 == 0) >= 0.95
        and (am[-4:] % 3 == 0).all()
        and am[-1] < 41400
    ):
        end = 0
    return grid, end


def _shanghai_marks(ts, marks, phase, stop, delayed, offset_ms=None):
    """Match compressed heartbeats to the observed three-second quote grid."""
    # Some feeds advance to the next second during continuous trading.
    # The pre-open, post-auction and lunch heartbeats keep the original clock.
    am = ts[(ts >= 33300) & (ts < 41404)]
    marks = marks[~np.isin(marks, ts) & ~np.isin(marks + 1, ts)]
    if delayed:
        trading = (marks < 33900) | ((marks >= 34199) & (marks < 54000))
        marks = marks + trading.astype(int)
    # .img can suppress an unchanged book at the session boundary. Carry
    # only when there is evidence of a session on both sides of that mark.
    grid, end = _sh_boundary_grid(ts, am, phase, delayed, offset_ms)
    edges = []
    for start in (34200, 46800):
        edge = start + grid
        # Near a second boundary the first quote can arrive before the
        # majority phase. It already occupies the opening three-second slot.
        if np.any((ts >= start) & (ts <= edge)):
            continue
        if ts[0] < edge and np.any((ts > edge) & (ts <= edge + 6)):
            edges.append(edge)
    if len(am) and am[-1] >= 41340 and ts[-1] >= 46800:
        if am[-1] < 41400 or phase == 3:
            edges.append(41400 + end)
        # The final trading quote and first static heartbeat can coexist.
        # Require both the native 11:30 print and its next static heartbeat.
        if phase == 2 and delayed and am[-1] == 41400 and 41432 in ts:
            edges.append(41402)
        if phase == 3:
            edges.append(41403)
    marks = np.union1d(marks, np.asarray(edges, dtype=int))
    return marks[(marks < stop) & ~np.isin(marks, ts)]


def _preopen_floor(step, offset_ms, *, compressed, delayed):
    """First permissible pre-auction second, before applying the phase grid."""
    # A next-second SH trading grid and a small residual offset describe
    # a late slot. Do not shift the static quotes or uncompressed imports.
    if step != 30 or offset_ms is None:
        return 33128
    if compressed and delayed and offset_ms < 200:
        offset_ms += 1000
    # Observed offsets bracket the 09:12:07 threshold at 504..564 ms.
    return 33127 if offset_ms >= 550 else 33128


def prepare_snapshot_frame(
    snap: pd.DataFrame,
    symbol: str | None = None,
    *,
    compressed: bool = True,
    offset_ms=None,
    auction_gap_ms: tuple[int, int] | None = None,
    wind_gap_minute: int | None = None,
):
    """Preserve raw auction prints, replacing redundant lunch heartbeats once."""
    if wind_gap_minute is not None and (
        compressed or auction_gap_ms is None or wind_gap_minute not in range(26, 30)
    ):
        raise ValueError("Expected a legacy Wind gap in 09:26 through 09:29")
    if snap.empty:
        return snap
    out = snap.sort_values("seconds", kind="stable")
    step = {"SH": 30, "SZ": 60}.get(StockCodeUtil.exchange(symbol or ""))
    sec = out["seconds"]
    if not step:
        return out.loc[sec <= 54090].reset_index(drop=True)
    # Wind starts at 09:14, .img typically has a single earlier heartbeat.
    early = out.loc[sec < 33300]
    clock = not early.empty
    phase = int(early["seconds"].iloc[-1]) % step if clock else 0
    delayed = False
    if clock and step == 30:
        am = sec.to_numpy()
        am = am[(am >= 33300) & (am < 41404)]
        delayed = len(am) > 10 and np.count_nonzero((am - phase) % 3 == 1) > len(am) / 2
    wait_phase = phase
    early_idle = False
    if clock and compressed and step == 30 and not delayed:
        raw = sec.to_numpy()
        wait_phase = _sh_wait_phase(raw, phase)
        # Keep 15:30 as timing evidence only. It is never a factor row.
        early_idle = (
            wait_phase != phase
            and 55800 + wait_phase in raw
            and 55800 + phase not in raw
        )
    stop = 54091 if offset_ms is not None and offset_ms < 200 and not delayed else 54090
    if clock:
        if compressed and step == 30:
            # A fractional print can be the only closing-auction result in
            # the first three seconds. Never carry a pre-match book across it.
            closing = sec[(sec >= 54000) & (sec < 54003)]
            close_second = None
            if len(closing) and not (closing % 1 == 0).any():
                close_second = np.floor(closing.iloc[0])
                # A fractional close can cross into the next second. Only
                # move it back when both the fitted clock and the preceding
                # three-second quote cadence independently agree.
                i = sec.searchsorted(54000)
                if i and offset_ms is not None:
                    prev = sec.iloc[i - 1]
                    fitted = np.floor(closing.iloc[0] - offset_ms / 1000)
                    if (
                        53994 <= prev < 54000
                        and fitted == 54000 + prev % 3
                        and fitted == close_second - 1
                    ):
                        close_second = fitted
            elif closing.empty and offset_ms is not None and "cum_volume" in out:
                # A late fractional result may cross 15:00:03 on the feed
                # clock. Require both a volume advance and a fitted time
                # inside the closing slot. Preserve all real whole seconds.
                i = sec.searchsorted(54000)
                if 0 < i < len(sec) and sec.iloc[i] % 1:
                    adjusted = sec.iloc[i] - offset_ms / 1000
                    cum = out["cum_volume"]
                    if 54000 <= adjusted < 54003 and cum.iloc[i] > cum.iloc[i - 1]:
                        closing = sec.iloc[i : i + 1]
                        close_second = np.floor(adjusted)
            if close_second is not None:
                out = out.copy()
                out.loc[closing.index[0], "seconds"] = close_second
                sec = out["seconds"]
        # .img also contains sub-second, non-exchange post-close updates.
        out = out.loc[(sec >= 33300) & (sec < stop) & ((sec <= 54000) | (sec % 1 == 0))]
    else:
        out = out.loc[sec <= 54090]
    if out.empty:
        return out
    parts = []
    if clock:
        # Empty pre-auction books count towards the mean top-level volume.
        start = 33300 - step + phase
        # If the next-second print lands on 09:15:00, the last blank
        # heartbeat is superseded. The lunch grid also ends one step earlier.
        crosses_open = delayed and phase == step - 1
        if crosses_open:
            start -= step
        first = _preopen_floor(step, offset_ms, compressed=compressed, delayed=delayed)
        marks = np.arange(start, first - 1, -step)[::-1]
        if early_idle:
            marks = marks - 1
        parts.append(_carry(early.iloc[[-1]], marks))
    if clock and compressed:
        # Compressed .img omits unchanged books. Shanghai has a regular
        # heartbeat, Shenzhen only sends one after a minute of silence.
        # Wind already contains these rows. Never duplicate an actual print.
        marks = np.arange(33300 + phase, stop, step)
        marks = marks[((marks < 41400) | (marks >= 46800)) & (marks <= sec.iloc[-1])]
        ts = out.seconds.to_numpy()
        if step == 30:
            if wait_phase != phase:
                marks[(marks >= 33900) & (marks < 34200)] += wait_phase - phase
            if early_idle:
                _sh_post_marks(marks, ts, phase, wait_phase)
            marks = _shanghai_marks(ts, marks, phase, stop, delayed, offset_ms)
        pos = ts.searchsorted(marks, side="right") - 1
        keep = (pos >= 0) & (marks - ts[pos] >= (1 if step == 30 else 60))
        if keep.any():
            parts.append(_carry(out.iloc[pos[keep]], marks[keep]))
    # The last morning print can be at 11:30:03. Never copy a PM quote
    # backwards or sum a carried print's incremental volume a second time.
    morning = out.loc[out.seconds <= 41403]
    if not morning.empty and (out.seconds >= 46800).any():
        marks = (
            _lunch_grid(step, phase, offset_ms, delayed=delayed)
            if clock
            else np.arange(41400 if step == 30 else 41460, 46800, step)
        )
        if clock:
            if crosses_open:
                marks -= step
            if early_idle:
                marks -= 1
            marks = marks[marks > morning.seconds.iloc[-1]]
            if compressed and step == 30:
                marks = _sh_lunch_marks(marks, out.seconds.to_numpy())
                marks = _sh_lunch_endpoint(marks, phase, wait_phase)
        out = out.loc[(out.seconds <= 41403) | (out.seconds >= 46800)]
        parts.append(_carry(morning.iloc[[-1]], marks))
    parts.append(out)
    result = pd.concat(parts, ignore_index=True).sort_values(
        "seconds", kind="stable", ignore_index=True
    )
    if clock and _in_auction_gap(step, phase, delayed, offset_ms, auction_gap_ms):
        # A missing static repeat on one day does not imply the same gap
        # on later days. Keep every update with any change or print.
        at = 33960 + phase
        if wind_gap_minute is not None:
            # An interval within a minute alone does not identify which
            # repeat was lost. Preserve the older phase-only mode above.
            at = legacy_gap_second(
                step, phase, delayed, offset_ms, auction_gap_ms, wind_gap_minute
            )
            if at is None:
                return result
        i = result.seconds.searchsorted(at)
        if 0 < i < len(result) and result.seconds.iloc[i] == at:
            fields = [k for k in result if k.startswith(("bid_", "ask_"))]
            cumulative = ("price", "cum_volume", "cum_amount", "deal_count")
            fields += [k for k in cumulative if k in result]
            increments = ("volume", "amount")
            if fields and all(
                k not in result or result[k].iloc[i] == 0 for k in increments
            ):
                pair = result[fields].iloc[i - 1 : i + 1]
                if pair.iloc[0].equals(pair.iloc[1]):
                    result = result.drop(index=i).reset_index(drop=True)
    if "_row_source" in result and clock:
        result.attrs["tdx_phase"] = phase
        result.attrs["tdx_wait_phase"] = wait_phase
        result.attrs["tdx_delayed"] = delayed
    return result
