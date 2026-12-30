"""Read-only test of a 12:53 sampling gap using raw Shenzhen lunch heartbeats.

Each day is inferred from TDX alone. Other minutes are controls, never candidates.
Only the paired, fully computed factor vectors are compared to the reference.
"""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ashare_daily import l2, l2_io, tdx_clock, tdx_only
from ashare_daily.common import data_dir
from ashare_daily.snapshot_clock import _lunch_grid
from ashare_daily.tdx_lunch import (
    FIRST_1253 as FIRST,
    LAST_1253 as LAST,
    WIDTH_1253 as WIDTH,
    bounds_1253 as bounds,
)
from audit_auction_sample import load_clocks
from audit_midday_window import MINUTES, adjust, write_results
from audit_tdx_only import _digest

OBSERVED = np.arange(10, 60)
AT = 46380


def _mark(c):
    return 1000 * (c.phase + int(c.delayed)) + c.offset_ms


def _verify(raw, c, img_sha, tck_sha):
    paths = []
    for kind, sha in (("img", img_sha), ("tck", tck_sha)):
        path = raw / f"dt={c.day}" / kind / f"{c.symbol}.bin.gz"
        if _digest(path) != sha:
            raise ValueError(f"Source changed for {c.day} {c.symbol} {kind}")
        paths.append(path)
    return paths


def raw_observations(job):
    raw, c, img_sha, tck_sha = job
    img, tck = _verify(raw, c, img_sha, tck_sha)
    header, book = l2_io.read_img_arrays(img)
    _, events = l2_io.read_colbin(tck)
    if header["version"] != 2 or c.step != 60:
        raise ValueError("Expected Shenzhen v2 IMG")
    channels = np.unique(events["channel"][events["time_ms"] <= 150000000])
    if len(channels) != 1 or channels[0] <= 0:
        raise ValueError(f"Missing or mixed channel for {c.symbol}")
    times = np.unique(l2._time_sec(book["time_ms"]))
    early = times[times < 33300]
    if not len(early) or int(early[-1]) % 60 != c.phase:
        raise ValueError(f"Unexpected phase for {c.symbol}")
    if np.any((events["time_ms"] > 113003000) & (events["time_ms"] < 130000000)):
        raise ValueError(f"Active lunch tape for {c.symbol}")
    # Repeated packets at the same second are one vote.
    hits = np.isin(43200 + OBSERVED * 60 + c.phase, times)
    return c.day, c.symbol, int(channels[0]), _mark(c), *hits


def _manifest(inputs, day):
    p = inputs / f"inputs_{day}.tsv"
    clocks = load_clocks(p, day)
    cols = ["symbol", "tck_sha256", "img_sha256", "clock_sha256"]
    info = pd.read_csv(p, sep="\t", usecols=cols).set_index("symbol")
    return clocks, info


def scan(raw, inputs, days, workers):
    jobs = []
    for day in days:
        clocks, info = _manifest(inputs, day)
        active, _ = tdx_only.inventory(raw, day, require_v2=True)
        if set(active) != {c.symbol for c in clocks}:
            raise ValueError(f"Universe mismatch on {day}")
        for c in clocks:
            if c.step == 60 and FIRST <= _mark(c) < LAST + WIDTH:
                r = info.loc[c.symbol]
                jobs.append((raw, c, r.img_sha256, r.tck_sha256))
    with ProcessPoolExecutor(workers) as pool:
        rows = []
        for i, row in enumerate(pool.map(raw_observations, jobs, chunksize=4)):
            if i % 500 == 0:
                print("Shenzhen", i, len(jobs), row[0], flush=True)
            rows.append(row)
    return pd.DataFrame(rows, columns=["day", "symbol", "channel", "joint", *OBSERVED])


def candidate(c, interval):
    """Change a slot only if every admissible clock disagrees with its grid."""
    if interval is None or c.phase != c.wait_phase:
        return None
    lo, hi = interval
    if not FIRST <= lo <= hi <= LAST:
        raise ValueError("Invalid 12:53 interval")
    mark = _mark(c)
    if not FIRST <= mark < LAST + WIDTH:
        return None
    if hi <= mark < lo + WIDTH:
        gap = True
    elif mark < lo or mark >= hi + WIDTH:
        gap = False
    else:
        return None
    grid = _lunch_grid(c.step, c.phase, c.offset_ms, delayed=c.delayed)
    return gap if gap == (AT + c.phase in grid) else None


def plan(raw, inputs, days, observations):
    jobs, windows = [], []
    for day in days:
        session = observations[observations.day.eq(day)]
        clocks, info = _manifest(inputs, day)
        expected = {
            c.symbol
            for c in clocks
            if c.step == 60 and FIRST <= _mark(c) < LAST + WIDTH
        }
        if session.symbol.duplicated().any() or set(session.symbol) != expected:
            raise ValueError("Incomplete or duplicate timing sample")
        selected = []
        for minute in MINUTES:
            interval = bounds(session, minute)
            if minute == 53:
                for c in clocks:
                    gap = candidate(c, interval)
                    if gap is not None:
                        selected.append((c, gap))
            windows.append(
                {
                    "day": day,
                    "minute": minute,
                    "sample": len(session),
                    "reported": int(session[minute].sum()),
                    "channels": session.loc[session[minute], "channel"].nunique(),
                    "lo": interval[0] if interval else None,
                    "hi": interval[1] if interval else None,
                    "candidates": len(selected) if minute == 53 else 0,
                }
            )
        # Production groups Shanghai clocks by phase. Include all members of
        # each required phase, even the symbols not selected for the trial.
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


def _clock_hash(t):
    return hashlib.sha256(np.rint(t * 1000).astype("<i8").tobytes()).hexdigest()


def _already_restored(frame, prior, expected, evidence, at, gap):
    """An earlier input manifest can predate a verified Shanghai restoration."""
    times = frame.seconds.to_numpy()
    if not gap and at in times and getattr(evidence, "lunch_add", None) == at:
        old = times[times != at]
        if (
            frame.attrs.get("tdx_lunch_added") == at
            and np.array_equal(old, prior)
            and expected in (_clock_hash(times), _clock_hash(prior))
        ):
            return True
    if _clock_hash(times) != expected:
        raise ValueError("Baseline clock differs from input manifest")
    return False


def evaluate(job):
    raw, c, gap, img_sha, tck_sha, expected, evidence = job
    _verify(raw, c, img_sha, tck_sha)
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
        raise ValueError("Stale TDX inventory")
    at = AT + c.phase
    if _already_restored(frame, prior, expected, evidence, at, gap):
        return (
            {
                "day": c.day,
                "symbol": c.symbol,
                "slot": at,
                "reason": "already_restored",
            },
            None,
            None,
        )
    raw_times = l2._time_sec(img.time_ms.to_numpy())
    events = l2._time_sec(tape.time_ms.to_numpy())
    idle = img[(raw_times > 41403) & (raw_times < 46800)].drop(columns="time_ms")
    if (idle.nunique(dropna=False) > 1).any() or (
        (events > 41403) & (events < 46800)
    ).any():
        raise ValueError("Raw lunch updates or trades")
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
    skips = [meta for meta, _, _ in results if "reason" in meta]
    skipped = pd.DataFrame(skips, columns=["day", "symbol", "slot", "reason"])
    windows["already_restored"] = 0
    for day, count in skipped.day.value_counts().items():
        windows.loc[windows.day.eq(day) & windows.minute.eq(53), "already_restored"] = (
            count
        )
    active = [r for r in results if "reason" not in r[0]]
    write_results(days, active, windows, root, out)
    skipped.to_csv(out / "skipped.tsv", sep="\t", index=False)
    print("Already restored", len(skipped), flush=True)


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
