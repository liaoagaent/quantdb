"""Paired 12:55 edge audit with no external clock or factor inputs.

Compare native TDX coverage near the two ends of a 15-second interruption.
This is a sensitivity experiment only. All controls, selection, and both
factor computations finish before reading any reference values.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ashare_daily import l2, l2_io, tdx_clock, tdx_only
from ashare_daily.common import data_dir
from ashare_daily.snapshot_clock import _lunch_grid
from ashare_daily.tdx_lunch import edge_bounds as bounds
from audit_midday_1253 import _clock_hash, _manifest, _mark, _verify
from audit_midday_window import adjust, write_results

TARGET = 55
AT = 46500
OBSERVED = np.arange(-10, 60)


def _position(c):
    mark = _mark(c)
    turn = c.step if mark >= 20000 else 0
    return mark - 1000 * turn, c.phase - turn


def _needed(c):
    ms, _ = _position(c)
    if c.step == 30:
        return 0 <= ms < 16000
    return 0 <= ms < 1000 or 15000 <= ms < 16000


def raw_observations(job):
    raw, c, sha_img, sha_tck = job
    img, tape = _verify(raw, c, sha_img, sha_tck)
    header, book = l2_io.read_img_arrays(img)
    _, events = l2_io.read_colbin(tape)
    channels = np.unique(events["channel"][events["time_ms"] <= 150000000])
    if header["version"] != 2 or len(channels) != 1 or channels[0] <= 0:
        raise ValueError(f"Expected v2 IMG and one channel for {c.symbol}")
    if np.any((events["time_ms"] > 113003000) & (events["time_ms"] < 130000000)):
        raise ValueError(f"Unexpected lunch event for {c.symbol}")
    marks = np.unique(l2._time_sec(book["time_ms"]))
    early = marks[marks < 33300]
    if not len(early) or int(early[-1]) % c.step != c.phase:
        raise ValueError(f"Unexpected phase for {c.symbol}")
    ms, shift = _position(c)
    probes = 43200 + OBSERVED * 60 + shift
    hits = np.isin(probes, marks)
    if c.step == 30:
        hits |= np.isin(probes - 1, marks) | np.isin(probes + 1, marks)
    return c.day, c.symbol, c.step, int(channels[0]), ms, *hits


def scan(raw, inputs, days, workers):
    jobs = []
    for day in days:
        clocks, meta = _manifest(inputs, day)
        active, _ = tdx_only.inventory(raw, day, require_v2=True)
        if set(active) != {c.symbol for c in clocks}:
            raise ValueError(f"Universe mismatch on {day}")
        for c in clocks:
            if _needed(c):
                r = meta.loc[c.symbol]
                jobs.append((raw, c, r.img_sha256, r.tck_sha256))
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for i, row in enumerate(pool.map(raw_observations, jobs, chunksize=6)):
            if i % 1000 == 0:
                print("TDX", i, len(jobs), row[0], flush=True)
            rows.append(row)
    columns = ["day", "symbol", "step", "channel", "joint", *OBSERVED]
    return pd.DataFrame(rows, columns=columns)


def choose_source(session, minute):
    # A sparse Shanghai edge alone cannot trigger the Shenzhen fallback.
    # Require sparse reports across the whole original 16-second region.
    sh = session[session.step.eq(30) & session.joint.between(0, 15999)]
    if sh.loc[sh[minute], "channel"].nunique() >= 3:
        return 30, sh
    return 60, session[session.step.eq(60)]


def candidate(c, source, interval):
    """Do not revisit the existing 12:55 Shenzhen test or the 12:53 phases."""
    if interval is None or c.phase != c.wait_phase:
        return None
    if source not in (30, 60):
        raise ValueError("Invalid source cadence")
    if source == 30 and c.step == 60:
        return None
    lo, hi = interval
    if not 0 <= lo <= hi <= 1000:
        raise ValueError("Invalid start interval")
    ms, shift = _position(c)
    if not (0 <= ms < 1000 or 15000 <= ms < 16000):
        return None
    if hi <= ms < lo + 15000:
        gap = True
    elif ms < lo or ms >= hi + 15000:
        gap = False
    else:
        return None
    grid = _lunch_grid(c.step, c.phase, c.offset_ms, delayed=c.delayed)
    if c.delayed and c.phase == c.step - 1:
        grid -= c.step
    return gap if gap == (AT + shift in grid) else None


def plan(raw, inputs, days, observations):
    jobs, windows = [], []
    for day in days:
        session = observations[observations.day.eq(day)]
        clocks, info = _manifest(inputs, day)
        expected = {c.symbol for c in clocks if _needed(c)}
        if session.symbol.duplicated().any() or set(session.symbol) != expected:
            raise ValueError("Incomplete or duplicate sample")
        selected = []
        for minute in range(60):
            source, sample = choose_source(session, minute)
            interval = bounds(sample, minute)
            if minute == TARGET:
                for c in clocks:
                    gap = candidate(c, source, interval)
                    if gap is not None:
                        selected.append((c, gap))
            windows.append(
                {
                    "day": day,
                    "minute": minute,
                    "source": "SH" if source == 30 else "SZ",
                    "sample": len(sample),
                    "reported": int(sample[minute].sum()),
                    "channels": sample.loc[sample[minute], "channel"].nunique(),
                    "lo": interval[0] if interval else None,
                    "hi": interval[1] if interval else None,
                    "candidates": len(selected) if minute == TARGET else 0,
                }
            )
        phases = {c.phase for c, _ in selected if c.step == 30}
        peers = []
        for c in clocks:
            if c.step == 30 and c.phase in phases:
                r = info.loc[c.symbol]
                _verify(raw, c, r.img_sha256, r.tck_sha256)
                peers.append(c.symbol)
        evidence = tdx_clock.session_clocks(raw, day, peers)
        for c, gap in selected:
            r = info.loc[c.symbol]
            jobs.append(
                (
                    raw,
                    c,
                    gap,
                    r.img_sha256,
                    r.tck_sha256,
                    r.clock_sha256,
                    evidence.get(c.symbol),
                )
            )
    return jobs, pd.DataFrame(windows)


def already_adjusted(frame, prior, expected, evidence, at, gap):
    """Only a verified single-slot production change may explain an old hash."""
    times = frame.seconds.to_numpy()
    if gap and at not in times and getattr(evidence, "lunch_members", ()):
        if (
            frame.attrs.get("tdx_lunch_omitted") == 1
            and at in prior
            and np.array_equal(times, prior[prior != at])
            and expected in (_clock_hash(times), _clock_hash(prior))
        ):
            return "already_omitted"
    if not gap and at in times and getattr(evidence, "lunch_add", None) == at:
        if (
            frame.attrs.get("tdx_lunch_added") == at
            and at not in prior
            and np.array_equal(prior, times[times != at])
            and expected in (_clock_hash(times), _clock_hash(prior))
        ):
            return "already_restored"
    if _clock_hash(times) != expected:
        raise ValueError("Stale input clock")
    return None


def evaluate(job):
    raw, c, gap, sha_img, sha_tck, expected, evidence = job
    _verify(raw, c, sha_img, sha_tck)
    tape, img = tdx_only.load_active(raw, c.day, c.symbol, require_v2=True)
    frame, trades, orders, prior, _ = tdx_clock.factor_frames(
        tape, img, c.symbol, evidence
    )
    if (
        frame.attrs["tdx_phase"] != c.phase
        or frame.attrs["tdx_wait_phase"] != c.wait_phase
        or frame.attrs["tdx_offset_ms"] != c.offset_ms
        or frame.attrs["tdx_delayed"] != c.delayed
    ):
        raise ValueError("Unexpected TDX grid")
    _, shift = _position(c)
    at = AT + shift
    reason = already_adjusted(frame, prior, expected, evidence, at, gap)
    if reason:
        return (
            {"day": c.day, "symbol": c.symbol, "slot": at, "reason": reason},
            None,
            None,
        )
    raw_times = l2._time_sec(img.time_ms.to_numpy())
    events = l2._time_sec(tape.time_ms.to_numpy())
    idle = img[(raw_times > 41403) & (raw_times < 46800)].drop(columns="time_ms")
    if (idle.nunique(dropna=False) > 1).any() or (
        (events > 41403) & (events < 46800)
    ).any():
        raise ValueError("Unexpected lunch activity")
    trial = adjust(frame, at, gap, step=c.step)
    native = int((raw_times == at).sum())
    info = {
        "day": c.day,
        "symbol": c.symbol,
        "slot": at,
        "offset": c.offset_ms,
        "native": native,
        "mode": ("native" if native else "closing") if gap else "add",
        "anchor": False,
    }

    def calc(f):
        return l2.compute_frames(
            f.drop(columns="_row_source"), trades, orders, c.symbol
        )

    return info, calc(frame), calc(trial)


def run(raw, inputs, days, observations, workers, root, out):
    jobs, windows = plan(raw, inputs, days, observations)
    print("Candidates", len(jobs), flush=True)
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(evaluate, jobs, chunksize=2))
    skipped = pd.DataFrame(
        [r[0] for r in results if "reason" in r[0]],
        columns=["day", "symbol", "slot", "reason"],
    )
    windows["already_adjusted"] = 0
    for day, count in skipped.day.value_counts().items():
        windows.loc[
            windows.day.eq(day) & windows.minute.eq(TARGET), "already_adjusted"
        ] = count
    active = [r for r in results if "reason" not in r[0]]
    write_results(days, active, windows, root, out)
    skipped.to_csv(out / "skipped.tsv", sep="\t", index=False)
    print("Already adjusted", len(skipped), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-root", type=Path, required=True)
    p.add_argument("--inputs-dir", type=Path, required=True)
    p.add_argument("--days", nargs="+", required=True)
    p.add_argument("--data-dir", type=Path, default=data_dir())
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    if a.workers < 1 or len(set(a.days)) != len(a.days):
        p.error("Invalid workers or dates")
    marks = scan(a.raw_root, a.inputs_dir, a.days, a.workers)
    run(a.raw_root, a.inputs_dir, a.days, marks, a.workers, a.data_dir, a.output)


if __name__ == "__main__":
    main()
