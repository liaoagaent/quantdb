"""Do raw Shanghai packets independently locate a stable 09:27 interruption?

Diagnostic only. Preserve repeated native packets in the scan. In replay mode,
Wind and factor references are read only after paired values are calculated.
The first date provides historical counts and is never a day to score.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ashare_daily import l2, l2_io, tdx_only, tdx_clock
from ashare_daily.common import data_dir
from ashare_daily.tdx_wait import interval, peak as peak
from ashare_daily.tdx_wait import stability_windows as windows
from audit_auction_sample import START, END, sample_static, read_wait
from audit_midday_1253 import _manifest, _verify, _clock_hash
from audit_midday_window import write_results


def observations(job):
    raw, clock, img_hash, tck_hash = job
    img, tck = _verify(raw, clock, img_hash, tck_hash)
    header, book = l2_io.read_img_arrays(img)
    _, tape = l2_io.read_colbin(tck)
    timestamps = l2._time_sec(book["time_ms"])
    early = timestamps[timestamps < 33300]
    channels = np.unique(tape["channel"][tape["time_ms"] <= 150000000])
    if (
        header["version"] != 2
        or clock.step != 30
        or not len(early)
        or early[-1] % 30 != clock.phase
        or len(channels) != 1
        or channels[0] <= 0
    ):
        raise ValueError(f"Unexpected Shanghai clock or channel for {clock.symbol}")
    # slot may precede 09:27. Its negative control therefore includes the
    # final seconds of the first minute following the call auction.
    pre, at, post = [int(np.sum(timestamps == clock.slot + t)) for t in (-60, 0, 60)]
    return (
        clock.day,
        clock.symbol,
        clock.phase,
        clock.delayed,
        clock.mark_ms,
        int(channels[0]),
        2 * at - pre - post,
    )


def scan(raw, inputs, days, workers):
    jobs = []
    for day in days:
        clocks, info = _manifest(inputs, day)
        active, _ = tdx_only.inventory(raw, day, require_v2=True)
        if set(active) != {c.symbol for c in clocks}:
            raise ValueError(f"Universe mismatch on {day}")
        for c in clocks:
            if c.step == 30:
                r = info.loc[c.symbol]
                jobs.append((raw, c, r.img_sha256, r.tck_sha256))
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(observations, jobs, chunksize=6))
    return pd.DataFrame(
        rows, columns=["day", "symbol", "phase", "delayed", "mark", "channel", "signal"]
    )


def evaluate(job):
    raw, c, meta, evidence = job
    _verify(raw, c, *meta[:2])
    tape, img = tdx_only.load_active(raw, c.day, c.symbol, require_v2=True)
    frame, trades, orders, _, _ = tdx_clock.factor_frames(tape, img, c.symbol, evidence)
    t = frame.seconds.to_numpy()
    if (
        frame.attrs["tdx_phase"] != c.phase
        or frame.attrs["tdx_offset_ms"] != c.offset_ms
        or frame.attrs["tdx_delayed"] != c.delayed
        or tuple(t[(t >= START) & (t < END)]) != c.grid
        or _clock_hash(t) != meta[2]
    ):
        raise ValueError(f"Changed TDX clock for {c.symbol}")
    trial = sample_static(frame, c.slot)
    if len(trial) != len(frame) - 1:
        raise ValueError(f"Not a static wait for {c.symbol}")
    native = int((l2._time_sec(img.time_ms.to_numpy()) == c.slot).sum())
    reported = frame.loc[t == c.slot, "_row_source"].item() == "reported"
    info = {
        "day": c.day,
        "symbol": c.symbol,
        "slot": c.slot,
        "offset": c.offset_ms,
        "native": native,
        "mode": "native" if native or reported else "wait",
        "mark_ms": c.mark_ms,
        "anchor": False,
    }

    def calc(q):
        return l2.compute_frames(
            q.drop(columns="_row_source"), trades, orders, c.symbol
        )

    return info, calc(frame), calc(trial)


def replay(a, table):
    jobs = []
    for day, part in table.groupby("day"):
        start, end = interval(part)
        if start >= end:
            continue
        clocks, info = _manifest(a.inputs_dir, day)
        picks = [c for c in clocks if start <= c.mark_ms < end]
        phases = {c.phase for c in picks if c.step == 30}
        peers = [c.symbol for c in clocks if c.step == 30 and c.phase in phases]
        evidence = tdx_clock.session_clocks(a.raw_root, day, peers)
        for c in picks:
            r = info.loc[c.symbol]
            meta = r.img_sha256, r.tck_sha256, r.clock_sha256
            jobs.append((a.raw_root, c, meta, evidence.get(c.symbol)))
    print("Paired replays", len(jobs), flush=True)
    with ProcessPoolExecutor(a.workers) as pool:
        results = list(pool.map(evaluate, jobs, chunksize=3))
    # Independent check, after all candidate factors have been frozen.
    if a.wind_root:
        for (_, c, _, _), (info, _, _) in zip(jobs, results, strict=True):
            observed = read_wait(a.wind_root / c.day / c.day, c.day, c.symbol)
            info["wind_count_match"] = len(observed) == len(c.grid) - 1
            info["wind_clock_match"] = observed == tuple(
                t for t in c.grid if t != c.slot
            )
    write_results(a.days, results, table, a.data_dir, a.output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-root", type=Path, required=True)
    p.add_argument("--inputs-dir", type=Path, required=True)
    p.add_argument("--days", nargs="+", required=True)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--data-dir", type=Path, default=data_dir())
    p.add_argument("--wind-root", type=Path, help="Check wait times after replay only")
    p.add_argument("--replay", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if len(set(a.days)) != len(a.days) or len(a.days) < 2 or a.workers < 1:
        p.error("Expected distinct dates and positive worker count")
    sample = scan(a.raw_root, a.inputs_dir, a.days, a.workers)
    result = windows(sample)
    if a.replay:
        replay(a, result)
    else:
        a.output.mkdir(parents=True, exist_ok=True)
        result.to_csv(a.output / "windows.tsv", sep="\t", index=False)
    print("Raw stock-days", len(sample))
    print(result[result.omit_channel.eq(0)].to_string(index=False))


if __name__ == "__main__":
    main()
