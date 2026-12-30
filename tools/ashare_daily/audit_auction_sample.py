"""Read-only diagnostic for a single missing Wind repeat near 09:27.

The sample is chosen from one day's TDX v2 clock inventory. Only the selected
Wind timestamps are used for calibration. A separate, optional comparison uses
the complete list of TDX/Wind timestamp differences after the sample is frozen.
No factor table or production writer is used.
"""

import argparse
import json
import sys
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from backend.shared.stock_utils import StockCodeUtil  # noqa: E402

START, CENTER, END = 33960, 34020, 34200  # 09:26, 09:27, 09:30


def _validate_id(day, symbol):
    if (
        not isinstance(day, str)
        or len(day) != 8
        or datetime.strptime(day, "%Y%m%d").strftime("%Y%m%d") != day
        or not isinstance(symbol, str)
        or StockCodeUtil.normalize(symbol) != symbol
        or StockCodeUtil.exchange(symbol) not in ("SH", "SZ")
    ):
        raise ValueError("Expected YYYYMMDD and a canonical SH/SZ symbol")


@dataclass(frozen=True)
class Clock:
    day: str
    symbol: str
    phase: int
    delayed: bool
    offset_ms: int
    wait_phase: int
    wait_n: int

    def __post_init__(self):
        _validate_id(self.day, self.symbol)
        fields = self.phase, self.wait_phase, self.wait_n, self.offset_ms
        if any(not isinstance(v, Integral) or isinstance(v, bool) for v in fields):
            raise ValueError("Expected integer clock fields")
        step = self.step
        if (
            not isinstance(self.delayed, (bool, Integral))
            or self.delayed not in (0, 1)
            or not 0 <= self.offset_ms < 3000
            or not 0 <= self.phase < step
            or not 0 <= self.wait_phase < step
            or (step == 60 and self.delayed)
            or (
                self.wait_phase != self.phase
                and not (
                    step == 30
                    and not self.delayed
                    and self.phase - 1 == self.wait_phase
                )
            )
        ):
            raise ValueError(f"Invalid phase or offset for {self.symbol}")
        # A delayed SH last slot may be superseded by the open.
        short = self.delayed and self.phase == 29 and self.wait_n == 7
        if self.wait_n != (END - START) // step and not short:
            raise ValueError(f"Invalid wait count for {self.symbol}")

    @property
    def step(self):
        return 30 if StockCodeUtil.exchange(self.symbol) == "SH" else 60

    @property
    def mark_ms(self):
        half = self.step * 500
        t = (self.phase + int(self.delayed)) * 1000 + self.offset_ms
        return (t + half) % (2 * half) - half

    @property
    def slot(self):
        # The trading clock can cross a second without moving the idle grid.
        half = self.step // 2
        return CENTER + (self.wait_phase + half) % self.step - half

    @property
    def grid(self):
        return tuple(range(START + self.wait_phase, END, self.step))[: self.wait_n]


def load_clocks(path, day):
    """Accept only timing columns from audit_tdx_only's inputs_YYYYMMDD.tsv."""
    fields = {
        "symbol",
        "date",
        "version",
        "phase",
        "delayed",
        "offset_ms",
        "wait_phase",
        "wait_reported_ms",
        "wait_clock_ms",
        "wait_prints",
        "wait_omitted_times",
    }
    data = pd.read_csv(
        path, sep="\t", usecols=lambda c: c in fields, dtype=str, keep_default_na=False
    )
    if (
        fields - {"wait_phase"} - set(data)
        or data.empty
        or data.symbol.duplicated().any()
    ):
        raise ValueError("Incomplete or duplicate clock inventory")
    clocks = []
    for row in data.itertuples():
        if (row.date, row.version, row.wait_prints, row.wait_omitted_times) != (
            day,
            "2",
            "0",
            "0",
        ):
            raise ValueError("Expected one v2 day with an intact quiet wait")
        parts = (row.wait_reported_ms, row.wait_clock_ms)
        ticks = sorted(int(v) for part in parts if part for v in part.split(","))
        if not ticks or any(t % 1000 for t in ticks):
            raise ValueError("Expected whole-second wait slots")
        # Old inventories did not store wait_phase. The first slot fixes it.
        shift = int(getattr(row, "wait_phase", ticks[0] // 1000 - START))
        clock = Clock(
            day,
            row.symbol,
            int(row.phase),
            int(row.delayed),
            int(row.offset_ms),
            shift,
            len(ticks),
        )
        if ticks != [s * 1000 for s in clock.grid]:
            raise ValueError(f"Inconsistent wait grid for {row.symbol}")
        clocks.append(clock)
    return clocks


def _seconds(tick):
    h, ms = divmod(tick, 10000000)
    m, ms = divmod(ms, 100000)
    s, ms = divmod(ms, 1000)
    if not 0 <= h < 24 or m >= 60 or s >= 60 or ms:
        raise ValueError("Invalid whole-second HHMMSSmmm")
    return h * 3600 + m * 60 + s


def read_wait(wind_root, day, symbol):
    """Read only identity and time up to the first observation after the wait."""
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
            if sec <= last or (last < 0 and sec >= START):
                raise ValueError("Incomplete or unordered Wind clock")
            last = sec
            if sec >= END:
                return tuple(ticks)
            if sec >= START:
                ticks.append(sec)
    raise ValueError("Truncated Wind clock")


@dataclass(frozen=True)
class Result:
    status: str
    anchors: frozenset[str]
    omissions: dict[str, int]
    bounds_ms: tuple[float, float] | None = None
    reason: str = ""


def calibrate(clocks, read_times):
    """Probe one symbol per selected phase. Callback returns ordered wait seconds.

    A no_gap result means no gap was seen on the coarse sample. It cannot
    exclude an unsampled hole. Inconclusive or malformed evidence never yields
    a correction. Never supply the comparison file to this function.
    """
    clocks = list(clocks)
    if not clocks:
        return Result("inconclusive", frozenset(), {}, reason="no clocks")
    if len({c.day for c in clocks}) != 1 or len({c.symbol for c in clocks}) != len(
        clocks
    ):
        raise ValueError("Expected distinct symbols from a single day")
    pool = {}
    for c in sorted(clocks, key=lambda r: r.symbol):
        if -15000 <= c.mark_ms < 15000:
            pool.setdefault(c.mark_ms, c)
    marks = sorted(pool)
    anchors = set()
    flags = {}

    def stop(reason):
        return Result("inconclusive", frozenset(anchors), {}, reason=reason)

    def probe(i):
        if i not in flags:
            c = pool[marks[i]]
            anchors.add(c.symbol)
            raw = tuple(read_times(c.symbol))
            if raw == c.grid:
                flags[i] = False
            elif raw == tuple(s for s in c.grid if s != c.slot):
                flags[i] = True
            else:
                raise ValueError("Unexpected anchor clock or shifted slot")
        return flags[i]

    # One missing band, narrower than a three-second trading tick, is a
    # diagnostic hypothesis. Test the shape instead of forcing a daily width.
    if {c.step for c in clocks} != {30, 60} or not marks:
        return stop("both exchanges required")
    try:
        for aim in range(-15000, 15001, 1500):
            j = bisect_left(marks, aim)
            i = min(
                range(max(0, j - 1), min(j + 1, len(marks))),
                key=lambda k: abs(marks[k] - aim),
            )
            if abs(marks[i] - aim) >= 750:
                return stop("sparse phase coverage")
            probe(i)
        hits = sorted(i for i, value in flags.items() if value)
        if not hits:
            return Result("no_gap", frozenset(anchors), {})
        if hits[0] == min(flags) or hits[-1] == max(flags):
            return stop("unbracketed interval")
        if any(not v and hits[0] < i < hits[-1] for i, v in flags.items()):
            return stop("separated intervals")

        def edge(lo, hi):
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if probe(mid) == flags[lo]:
                    lo = mid
                else:
                    hi = mid
            return (marks[lo] + marks[hi]) / 2

        lower = edge(max(i for i in flags if i < hits[0]), hits[0])
        upper = edge(hits[-1], min(i for i in flags if i > hits[-1]))
    except (OSError, TypeError, ValueError) as exc:
        return stop(str(exc))
    if sum(flags.values()) < 2 or not 1500 <= upper - lower < 3000:
        return stop("unsupported width or isolated sample")
    omissions = {c.symbol: c.slot for c in clocks if lower < c.mark_ms < upper}
    return Result("gap", frozenset(anchors), omissions, (lower, upper))


def sample_static(frame, at):
    """Return a diagnostic copy only if removing a quiet repeat is safe."""
    if at is None:
        return frame
    if not isinstance(at, Integral) or not CENTER - 30 <= at < CENTER + 30:
        raise ValueError("Invalid wait slot")
    if not {"seconds", "_row_source", "volume", "cum_volume"} <= set(frame):
        return frame
    t = frame.seconds.to_numpy()
    if not (np.diff(t) > 0).all():
        raise ValueError("Unordered TDX clock")
    wait = frame.iloc[(t >= START) & (t < END)]
    if (
        len(wait) < 2
        or at not in t
        or not wait._row_source.isin(["reported", "clock"]).all()
    ):
        return frame
    if any(
        not wait[k].eq(0).fillna(False).all() for k in ("volume", "amount") if k in wait
    ):
        return frame
    state = wait.drop(
        columns=["seconds", "_row_source", "volume", "amount"], errors="ignore"
    )
    book = [k for k in state if k.startswith(("bid_", "ask_"))]
    if (
        not book
        or not np.isfinite(state[book + ["cum_volume"]].to_numpy(dtype=float)).all()
    ):
        return frame
    if (state.nunique(dropna=False) > 1).any():
        return frame
    return frame.iloc[t != at].reset_index(drop=True)


def verify_offsets(clocks, result, path):
    """Score held-out symbols only. Requires an exhaustive time-difference file.

    Symbols absent from this sparse file are assumed to have identical clocks.
    Keep count-only changes separate from equal-count clock shifts.
    """
    panel = {c.symbol: c for c in clocks}
    fields = ["day", "symbol", "only", "hms"]
    rows = pd.read_csv(path, sep="\t", usecols=fields, dtype=str)
    missing, extra = defaultdict(set), defaultdict(set)
    for row in rows.itertuples():
        c = panel.get(row.symbol)
        if c is None or row.day != c.day or row.only not in ("tdx", "wind"):
            raise ValueError("Mismatched comparison inventory")
        if not 92600000 <= int(row.hms) < 93000000:
            continue
        sec = _seconds(int(row.hms))
        if (sec in c.grid) != (row.only == "tdx"):
            raise ValueError("Inconsistent comparison grid")
        group = missing if row.only == "tdx" else extra
        if sec in group[c.symbol]:
            raise ValueError("Duplicate comparison time")
        group[c.symbol].add(sec)

    held = panel.keys() - result.anchors
    expected = {s for s in held if len(missing[s]) - len(extra[s]) == 1}
    predicted = held & result.omissions.keys()
    exact = {
        s for s in predicted if missing[s] == {result.omissions[s]} and not extra[s]
    }
    return {
        "held_out": len(held),
        "missing_one": len(expected),
        "false_positives": len(predicted - expected),
        "false_negatives": len(expected - predicted),
        "correct_omission_second": len(exact),
        "remaining_clock_mismatches": sum(
            bool(extra[s])
            or missing[s] != ({result.omissions[s]} if s in predicted else set())
            for s in held
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--day", required=True, help="YYYYMMDD")
    parser.add_argument(
        "--inputs", type=Path, required=True, help="TDX v2 inputs_DAY.tsv"
    )
    parser.add_argument(
        "--wind-root", type=Path, required=True, help="Single day's stock directories"
    )
    parser.add_argument(
        "--offsets",
        type=Path,
        help="Optional exhaustive TDX/Wind offsets_DAY.tsv for scoring only",
    )
    args = parser.parse_args(argv)
    clocks = load_clocks(args.inputs, args.day)
    result = calibrate(clocks, lambda s: read_wait(args.wind_root, args.day, s))
    report = {
        "day": args.day,
        "status": result.status,
        "reason": result.reason,
        "stocks": len(clocks),
        "anchors": len(result.anchors),
        "bounds_ms_relative_to_0927": result.bounds_ms,
        "omissions": len(result.omissions),
    }
    if args.offsets and result.status != "inconclusive":
        report.update(verify_offsets(clocks, result, args.offsets))
    print(json.dumps(report, ensure_ascii=False))
    return int(result.status == "inconclusive")


if __name__ == "__main__":
    raise SystemExit(main())
