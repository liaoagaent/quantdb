"""Read-only cross-market test of a 12:55 dissemination gap.

Only TDX files and that run's input manifest determine candidate changes.
Neither the comparison factors nor Wind clocks supply a timestamp.
"""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ashare_daily import l2, l2_io, tdx_clock, tdx_only
from ashare_daily.common import data_dir, partition_path
from ashare_daily.snapshot_clock import _lunch_grid
from ashare_daily.tdx_lunch import GRID as GRID, MINUTES, bounds_1255 as bounds
from audit_auction_effect import score
from audit_auction_sample import load_clocks
from audit_l1_l2 import _read_reference
from audit_tdx_only import _digest


def raw_observations(job):
    root, clock, sha_img, sha_tck = job
    p = root / f"dt={clock.day}"
    img, tape = (p / k / f"{clock.symbol}.bin.gz" for k in ("img", "tck"))
    if _digest(img) != sha_img or _digest(tape) != sha_tck:
        raise ValueError(f"Changed source for {clock.symbol}")
    header, book = l2_io.read_img_arrays(img)
    _, raw = l2_io.read_colbin(tape)
    if header["version"] != 2:
        raise ValueError("Expected v2 IMG")
    channels = np.unique(raw["channel"][raw["time_ms"] <= 150000000])
    if len(channels) != 1 or channels[0] <= 0:
        raise ValueError(f"Missing or mixed channel for {clock.symbol}")
    marks = np.unique(l2._time_sec(book["time_ms"]))
    if not (marks < 33300).any() or int(marks[marks < 33300][-1]) % 30 != clock.phase:
        raise ValueError(f"Unexpected phase for {clock.symbol}")
    millis = 1000 * (clock.phase + int(clock.delayed)) + clock.offset_ms
    joint = millis - 30000 * int(millis >= 20000)
    probe = 43200 + MINUTES * 60 + clock.phase - 30 * int(millis >= 20000)
    obs = np.isin(probe, marks) | np.isin(probe - 1, marks) | np.isin(probe + 1, marks)
    return (clock.day, clock.symbol, int(channels[0]), joint, *obs)


def scan(raw, inputs, days, workers):
    jobs = []
    for day in days:
        path = inputs / f"inputs_{day}.tsv"
        records = load_clocks(path, day)
        active, _ = tdx_only.inventory(raw, day, require_v2=True)
        if set(active) != {r.symbol for r in records}:
            raise ValueError(f"Universe mismatch on {day}")
        meta = pd.read_csv(
            path, sep="\t", usecols=["symbol", "img_sha256", "tck_sha256"]
        ).set_index("symbol")
        for c in records:
            if c.step != 30:
                continue
            mark = 1000 * (c.phase + int(c.delayed)) + c.offset_ms
            joint = mark - 30000 * int(mark >= 20000)
            if -1000 <= joint <= 18000:
                jobs.append(
                    (
                        raw,
                        c,
                        meta.at[c.symbol, "img_sha256"],
                        meta.at[c.symbol, "tck_sha256"],
                    )
                )
    with ProcessPoolExecutor(workers) as pool:
        rows = []
        for i, entry in enumerate(pool.map(raw_observations, jobs, chunksize=8)):
            if i % 800 == 0:
                print("Shanghai", i, len(jobs), entry[0], flush=True)
            rows.append(entry)
    return pd.DataFrame(rows, columns=["day", "symbol", "channel", "joint", *MINUTES])


def candidate(clock, interval):
    """A 15-second window can flip only the leading or trailing edge."""
    if interval is None or clock.step != 60 or clock.phase != clock.wait_phase:
        return None
    ms = clock.phase * 1000 + clock.offset_ms
    lo, hi = interval
    # A classification must be stable over the full span of tied starts.
    if hi <= ms < lo + 15000:
        gap = True
    elif ms < lo or ms >= hi + 15000:
        gap = False
    else:
        return None
    at = 46500 + clock.phase
    present = at in _lunch_grid(clock.step, clock.phase, clock.offset_ms)
    return gap if gap == present else None


def adjust(frame, at, gap, step=60):
    """Move no real messages. Compare only two copies of an idle, unchanged book."""
    if not frame.seconds.is_monotonic_increasing or not frame.seconds.is_unique:
        raise ValueError("Clock order")
    idle = frame.loc[frame.seconds.between(41403, 46800, inclusive="neither")]
    values = idle.drop(columns="seconds")
    if (
        idle.empty
        or not idle._row_source.eq("clock").all()
        or idle.volume.ne(0).any()
        or ("amount" in idle and idle.amount.ne(0).any())
        or (values.nunique(dropna=False) > 1).any()
    ):
        raise ValueError("Active, reported or changing lunch frame")
    i = frame.seconds.searchsorted(at)
    if not 0 < i < len(frame) or (frame.seconds.iloc[i] == at) != gap:
        raise ValueError("Stale candidate")
    if (
        i + int(gap) >= len(frame)
        or step not in (30, 60)
        or frame.seconds.iloc[i - 1] != at - step
        or frame.seconds.iloc[i + int(gap)] != at + step
    ):
        raise ValueError("Missing adjacent lunch slot")
    if gap:
        trial = frame.loc[frame.seconds.ne(at)].reset_index(drop=True)
    else:
        extra = frame.iloc[i - 1 : i].assign(seconds=float(at))
        trial = pd.concat([frame.iloc[:i], extra, frame.iloc[i:]], ignore_index=True)
    if not trial.seconds.is_monotonic_increasing or not trial.seconds.is_unique:
        raise ValueError("Collision")
    if (
        not trial[trial.seconds.ne(at)]
        .reset_index(drop=True)
        .equals(frame[frame.seconds.ne(at)].reset_index(drop=True))
    ):
        raise ValueError("Unexpected change outside selected slot")
    return trial


def evaluate(job):
    raw, c, gap, sha_img, sha_tck, expected = job
    day, symbol = c.day, c.symbol
    p = raw / f"dt={day}"
    for kind, sha in [("img", sha_img), ("tck", sha_tck)]:
        if _digest(p / kind / f"{symbol}.bin.gz") != sha:
            raise ValueError("Input file changed")
    tck, img = tdx_only.load_active(raw, day, symbol, require_v2=True)
    frame, trades, orders, prior, changed = tdx_clock.factor_frames(
        tck, img, symbol, None
    )
    ms = np.rint(frame.seconds.to_numpy() * 1000).astype("<i8")
    if (
        changed
        or not np.array_equal(prior, frame.seconds)
        or frame.attrs["tdx_phase"] != c.phase
        or frame.attrs["tdx_wait_phase"] != c.wait_phase
        or frame.attrs["tdx_offset_ms"] != c.offset_ms
        or frame.attrs["tdx_delayed"]
        or hashlib.sha256(ms.tobytes()).hexdigest() != expected
    ):
        raise ValueError("Baseline clock differs from input manifest")
    raw_times = l2._time_sec(img.time_ms.to_numpy())
    event_times = l2._time_sec(tck.time_ms.to_numpy())
    idle = img.loc[(raw_times > 41403) & (raw_times < 46800)].drop(columns="time_ms")
    if (idle.nunique(dropna=False) > 1).any() or (
        (event_times > 41403) & (event_times < 46800)
    ).any():
        raise ValueError("Raw lunch updates or trades")
    at = 46500 + c.phase
    native = int((raw_times == at).sum())
    trial = adjust(frame, at, gap)
    # Report even rejected changes as a stress test. Only historical trials.
    mode = "add"
    if gap:
        mode = "native" if native else ("opening" if c.phase == 0 else "closing")
    info = {
        "day": day,
        "symbol": symbol,
        "slot": at,
        "offset": c.offset_ms,
        "native": native,
        "mode": mode,
        "anchor": False,
    }

    def calc(f):
        return l2.compute_frames(f.drop(columns="_row_source"), trades, orders, symbol)

    return info, calc(frame), calc(trial)


def plan(raw, inputs, days, observations):
    jobs = []
    checks = []
    for day in days:
        session = observations[observations.day.eq(day)]
        if not len(session) or session.symbol.duplicated().any():
            raise ValueError("Missing or duplicated evidence")
        path = inputs / f"inputs_{day}.tsv"
        stamps = load_clocks(path, day)
        details = pd.read_csv(
            path,
            sep="\t",
            usecols=["symbol", "tck_sha256", "img_sha256", "clock_sha256"],
        ).set_index("symbol")
        # Evaluate the other 39 minutes as time-shift controls, never for selection.
        for minute in MINUTES:
            interval = bounds(session, minute)
            checks.append(
                {
                    "day": day,
                    "minute": minute,
                    "sample": len(session),
                    "reported": int(session[minute].sum()),
                    "channels": session.loc[session[minute], "channel"].nunique(),
                    "lo": interval[0] if interval else None,
                    "hi": interval[1] if interval else None,
                }
            )
            if minute != 55 or interval is None:
                continue
            for c in stamps:
                gap = candidate(c, interval)
                if gap is None:
                    continue
                r = details.loc[c.symbol]
                jobs.append((raw, c, gap, r.img_sha256, r.tck_sha256, r.clock_sha256))
    return jobs, pd.DataFrame(checks)


def run(raw, inputs, days, observations, workers, root, out):
    jobs, windows = plan(raw, inputs, days, observations)
    print("Candidates", len(jobs), flush=True)
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(evaluate, jobs, chunksize=3))
    write_results(days, results, windows, root, out)


def write_results(days, results, windows, root, out):
    if any(r[0]["day"] not in days for r in results):
        raise ValueError("Clock sample outside the requested dates")
    symbols, fields = [], []
    for day in days:
        batch = [row for row in results if row[0]["day"] == day]
        if not batch:
            continue
        path = partition_path(root, "6_ml_datasets/l1_l2_factors", day)
        target = _read_reference(path).set_index("symbol")
        if not target.date.eq(pd.Timestamp(day)).all() or not target.index.is_unique:
            raise ValueError("Unexpected factor reference")
        meta = pd.DataFrame([row[0] for row in batch]).set_index("symbol")
        before = {r["symbol"]: v for r, v, _ in batch}
        after = {r["symbol"]: v for r, _, v in batch}
        for mode, g in meta.groupby("mode"):
            a, b = score(
                {s: before[s] for s in g.index},
                {s: after[s] for s in g.index},
                target,
                g,
            )
            symbols.append(a.drop(columns="anchor"))
            fields.append(
                b[~b.anchor]
                .drop(columns="anchor")
                .assign(day=day, mode=mode, reference_sha256=_digest(path))
            )
    out.mkdir(parents=True, exist_ok=True)
    windows[["lo", "hi"]] = windows[["lo", "hi"]].astype("Int64")
    windows.to_csv(out / "windows.tsv", sep="\t", index=False)
    if not symbols:
        # A no-signal replay must not leave an earlier sample in the report.
        metrics = ["tdx_diff", "trial_diff", "introduced", "fixed"]
        for key, extra in (
            ("symbol", ["slot", "offset", "native"]),
            ("field", ["reference_sha256"]),
        ):
            pd.DataFrame(columns=[key, "day", "mode", *extra, *metrics]).to_csv(
                out / f"{key}s.tsv", sep="\t", index=False
            )
        return
    if symbols:
        table = pd.concat(symbols)
        table.to_csv(out / "symbols.tsv", sep="\t", index_label="symbol")
        pd.concat(fields).to_csv(out / "fields.tsv", sep="\t", index_label="field")
        print(
            table.groupby(["day", "mode"])[
                ["tdx_diff", "trial_diff", "fixed", "introduced"]
            ].sum()
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-root", type=Path, required=True)
    p.add_argument("--inputs-dir", type=Path, required=True)
    p.add_argument("--days", nargs="+", required=True)
    p.add_argument("--data-dir", type=Path, default=data_dir())
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    if a.workers < 1 or len(set(a.days)) != len(a.days):
        p.error("Invalid workers or dates")
    marks = scan(a.raw_root, a.inputs_dir, a.days, a.workers)
    run(a.raw_root, a.inputs_dir, a.days, marks, a.workers, a.data_dir, a.output)


if __name__ == "__main__":
    main()
