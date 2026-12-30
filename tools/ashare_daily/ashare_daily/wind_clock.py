"""Use Wind timestamps only to sample static TDX v2 quotes in a separate view."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import l2, tdx_clock, tdx_only
from .snapshot_clock import legacy_gap_second, prepare_snapshot_frame
from .static_sampling import sample_static as sample_static
from backend.shared.stock_utils import StockCodeUtil


def _coverage(ts, symbol, legacy):
    """Guard the observed full-day export format, including quiet securities."""
    step = {"SH": 30, "SZ": 60}[StockCodeUtil.exchange(symbol)]
    if ts[0] < 33120:
        raise ValueError(f"{symbol}: unexpected Wind pre-open start")
    wait = ts[(ts >= 33960) & (ts < 34200)]
    lunch = ts[(ts >= 41404) & (ts < 46800)]
    if not 240 // step - 1 <= len(wait) <= 240 // step:
        raise ValueError(f"{symbol}: incomplete Wind auction wait")
    if not legacy and not 5400 // step - 3 <= len(lunch) <= 5400 // step:
        raise ValueError(f"{symbol}: incomplete Wind lunch")
    if legacy and ts[-1] < 55740:
        raise ValueError(f"{symbol}: truncated legacy Wind session")
    # Reject truncated exports even if the file still has the opening and closing rows.
    for start, stop in ((34200, 41400), (46800, 54000)):
        if not np.histogram(ts, bins=np.arange(start, stop + 1, 1800))[0].all():
            raise ValueError(f"{symbol}: incomplete Wind trading session")
    if not np.any((ts >= 54000) & (ts < 54003)):
        raise ValueError(f"{symbol}: missing Wind close")


def wind_times(
    path, symbol, day, *, legacy_gap=None, offset_ms=None, check_coverage=False
):
    ticks = []
    expected_symbol, expected_day = symbol.encode(), day.encode()
    with path.open("rb") as stream:
        header = next(stream, b"")
        if check_coverage and re.match(rb"[0-9]{6}\.(?:SH|SZ),", header):
            raise ValueError(f"Missing Wind header in {path}")
        for line in stream:
            if not line.strip():
                continue
            code, _, stamp, tick, _ = line.split(b",", 4)
            if code != expected_symbol or stamp != expected_day:
                raise ValueError(f"Wind identity mismatch in {path}")
            if not tick.isdigit():
                raise ValueError(f"Invalid Wind time in {path}")
            ticks.append(int(tick))
    raw = np.asarray(ticks, dtype=np.int64)
    ts = l2._time_sec(raw)
    if (
        not len(ts)
        or (raw % 1000).any()
        or (raw // 1000 % 100 >= 60).any()
        or (raw // 100000 % 100 >= 60).any()
        or not (np.diff(ts) > 0).all()
        or not 0 < ts[0] < 33300
        or ts[-1] < 54000
        or ts[-1] >= 86400
    ):
        raise ValueError(f"Invalid Wind timestamp in {path}")
    lunch = ((ts > 41403) & (ts < 46800)).any()
    if check_coverage:
        _coverage(ts, symbol, legacy_gap is not None)
    if legacy_gap is None:
        if not lunch or ts[-1] > 54090:
            raise ValueError(
                f"Expected a full, ordered Wind clock with lunch in {path}"
            )
        return ts
    if lunch or ts[-1] <= 54090 or offset_ms is None:
        raise ValueError(
            f"Expected a legacy export and a measured TDX offset in {path}"
        )
    # The old export lacks lunch and runs past the close. Restore the same
    # grid as the Wind reader, using only timestamps and the TDX clock fit.
    frame = prepare_snapshot_frame(
        pd.DataFrame({"seconds": ts, "_row_source": "reported"}),
        symbol,
        compressed=False,
        offset_ms=offset_ms,
    )
    step = {"SH": 30, "SZ": 60}[StockCodeUtil.exchange(symbol)]
    gap_ms, minute = legacy_gap
    at = legacy_gap_second(
        step,
        frame.attrs["tdx_phase"],
        frame.attrs["tdx_delayed"],
        offset_ms,
        gap_ms,
        minute,
    )
    # This is a proposed clock only. sample_static checks the actual book
    # and refuses to suppress any active observation.
    grid = frame.seconds.to_numpy()
    return grid if at is None else grid[grid != at]


def _digest(times):
    ms = np.rint(np.asarray(times) * 1000).astype("<i8")
    return hashlib.sha256(ms.tobytes()).hexdigest()


def summarize(details, peers):
    """Bind each per-stock digest to its identity, independent of worker order."""
    result = {
        "peers": len(peers),
        "peers_sha256": hashlib.sha256(
            "".join(f"{s}\n" for s in sorted(peers)).encode()
        ).hexdigest(),
        "unresolved_symbols": sum(
            int(info["unresolved_ticks"] > 0) for info in details.values()
        ),
        "unresolved_ticks": sum(int(v["unresolved_ticks"]) for v in details.values()),
    }
    for name in ("clock_sha256", "wind_sha256", "tdx_sha256"):
        digest = hashlib.sha256()
        for symbol in sorted(details):
            info = details[symbol]
            digest.update(f"{symbol}\t{info[name]}\n".encode())
        result[name] = digest.hexdigest()
    result["changed_symbols"] = sum(
        v["clock_sha256"] != v["tdx_sha256"] for v in details.values()
    )
    result["added"] = sum(int(v.get("added", 0)) for v in details.values())
    for window in ("pre", "wait", "lunch", "post"):
        for name in (window, f"{window}_reported"):
            result[name] = sum(int(v.get(name, 0)) for v in details.values())
    return result


def compute(
    raw_root: Path, day: str, symbol: str, evidence, wind_root: Path, *, legacy_gap=None
):
    """Compute all factors from the mixed view. No reference or L1 inputs."""
    if not re.fullmatch(r"[0-9]{6}\.(?:SH|SZ)", symbol) or not re.fullmatch(
        r"[0-9]{8}", day
    ):
        raise ValueError("Invalid stock or session")
    tape, img = tdx_only.load_active(raw_root, day, symbol, require_v2=True)
    frame, trades, orders, _, _ = tdx_clock.factor_frames(tape, img, symbol, evidence)
    if not frame._row_source.isin(["reported", "clock", "replayed"]).all():
        raise ValueError(f"{symbol}: unknown TDX row origin")
    times = wind_times(
        wind_root / symbol / "行情.csv",
        symbol,
        day,
        legacy_gap=legacy_gap,
        offset_ms=frame.attrs["tdx_offset_ms"],
        check_coverage=True,
    )
    view, info = sample_static(frame, times)
    clock = view.seconds.to_numpy()
    info.update(
        symbol=symbol,
        wind_sha256=_digest(times),
        clock_sha256=_digest(clock),
        tdx_sha256=_digest(frame.seconds),
        unresolved_ticks=len(np.setxor1d(times, clock, assume_unique=True)),
        rows=len(view),
        added=int(view._row_source.eq("trial").sum()),
    )
    return info, l2.compute_frames(
        view.drop(columns="_row_source"), trades, orders, symbol
    )
