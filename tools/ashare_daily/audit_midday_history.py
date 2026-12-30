"""Retrospective 12:55 TDX-only trial using two earlier Shanghai sessions.

This is an offline diagnostic. With zero current reports the window is a
projection of historical availability onto today's phase layout. It is not
an observed outage. No Wind files, factor values or old picks enter selection.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import audit_midday_edges as edges
import audit_midday_window as window
from ashare_daily import tdx_only
from ashare_daily.common import data_dir
from ashare_daily.tdx_lunch import WIDTH_1255, envelopes
from audit_midday_1253 import _manifest

MINUTES = np.arange(60)
WIDTH = WIDTH_1255


def _dates(days):
    if len(days) < 3 or list(days) != sorted(set(days)):
        raise ValueError("Expected at least three distinct chronological days")


def _needed(c):
    # Yesterday's phase can differ from today's, so keep all historical SH
    # symbols. SZ edge observations let us independently reproduce prior votes.
    return c.step == 30 or edges._needed(c)


def scan(raw, inputs, days, workers):
    _dates(days)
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
        for i, row in enumerate(pool.map(edges.raw_observations, jobs, chunksize=6)):
            if i % 1000 == 0:
                print("TDX", i, len(jobs), row[0], flush=True)
            rows.append(row)
    columns = ["day", "symbol", "step", "channel", "joint", *edges.OBSERVED]
    return pd.DataFrame(rows, columns=columns)


def trial_windows(session, history):
    sh = session[session.step.eq(30) & session.joint.between(0, 15999)]
    daily = sh.set_index("symbol")
    values = daily[MINUTES].to_numpy()
    if values.dtype != np.dtype(bool):
        raise ValueError("Invalid current reports")
    counts = values.sum(axis=0)
    channels = np.zeros(len(MINUTES), dtype=int)
    for _, g in sh.groupby("channel"):
        channels += g[MINUTES].any(axis=0).to_numpy()
    starts = [None] * len(MINUTES)
    n = 0
    before, prior = np.zeros((2, len(MINUTES)), dtype=int)
    if len(history) == 2:
        recent, older = history[-1], history[-2]
        if any(day.index.has_duplicates for day in [daily, recent, older]):
            raise ValueError("Duplicate instrument")
        common = daily.index.intersection(recent.index).intersection(older.index)
        n = len(common)
        group = daily.loc[common]
        a, b = [day.loc[common, MINUTES].to_numpy() for day in [recent, older]]
        starts = envelopes(
            group.joint.to_numpy(),
            group.channel.to_numpy(),
            group[MINUTES].to_numpy(),
            a,
            b,
        )
        before, prior = a.sum(axis=0), b.sum(axis=0)
    rows = []
    for k in MINUTES:
        reason = ""
        if len(history) < 2:
            reason = "warmup"
        elif channels[k] >= 3:
            reason = "current_supported"
        elif starts[k] is None:
            reason = "insufficient_history"
        interval = starts[k] if not reason else None
        rows.append(
            {
                "minute": k,
                "historical_trial": True,
                "history_sessions": len(history),
                "sample": n,
                "current_sample": len(sh),
                "reported": int(counts[k]),
                "current_coverage": counts[k] / len(sh) if len(sh) else np.nan,
                "zero_current_reports": bool(counts[k] == 0),
                "channels": int(channels[k]),
                "previous_reports": int(before[k]),
                "older_reports": int(prior[k]),
                "reason": reason,
                "lo": interval[0] if interval else None,
                "hi": interval[1] if interval else None,
                "candidates": 0,
                "excluded": 0,
            }
        )
    return rows


def select(clocks, session, interval):
    """Reserve all previous proposals, including their rejected controls."""
    if interval is None:
        return [], []
    source, sample = edges.choose_source(session, edges.TARGET)
    if source != 60:
        raise ValueError("Current Shanghai reports preclude a history trial")
    previous = edges.bounds(sample, edges.TARGET)
    selected, excluded = [], []
    for c in clocks:
        if c.step != 60 or not edges._needed(c):
            continue
        # The 12:53 sample starts at 1000 ms and ends before 9000 ms.
        # A supported same-day 12:55 window was already excluded above.
        gap = window.candidate(c, interval)
        if gap is None:
            continue
        other = edges.candidate(c, source, previous)
        if other is None:
            selected.append((c, gap))
        elif gap != other:
            raise ValueError("Conflicting 12:55 proposals")
        else:
            excluded.append(
                {
                    "day": c.day,
                    "symbol": c.symbol,
                    "slot": edges.AT + c.phase,
                    "reason": "existing_edge_trial",
                }
            )
    return selected, excluded


def plan(inputs, days, observations):
    _dates(days)
    jobs, windows, excluded = [], [], []
    history = []
    for day in days:
        clocks, meta = _manifest(inputs, day)
        session = observations[observations.day.eq(day)]
        expected = {c.symbol for c in clocks if _needed(c)}
        if session.symbol.duplicated().any() or set(session.symbol) != expected:
            raise ValueError(f"Incomplete sample on {day}")
        rows = trial_windows(session, history)
        target = rows[edges.TARGET]
        interval = None if target["lo"] is None else (target["lo"], target["hi"])
        picks, skip = select(clocks, session, interval)
        target["candidates"] = len(picks)
        target["excluded"] = len(skip)
        for c, gap in picks:
            r = meta.loc[c.symbol]
            jobs.append(
                (
                    c,
                    gap,
                    r.img_sha256,
                    r.tck_sha256,
                    r.clock_sha256,
                    target["zero_current_reports"],
                )
            )
        excluded.extend(skip)
        windows.extend(dict(day=day, **r) for r in rows)
        history.append(session[session.step.eq(30)].set_index("symbol")[MINUTES])
        history = history[-2:]
    return (
        jobs,
        pd.DataFrame(windows),
        pd.DataFrame(excluded, columns=["day", "symbol", "slot", "reason"]),
    )


def evaluate(job):
    *args, zero = job
    info, baseline, trial = window.evaluate(args)
    info.update(historical_trial=True, zero_current_reports=zero)
    return info, baseline, trial


def run(raw, inputs, days, observations, workers, root, out):
    jobs, windows, skips = plan(inputs, days, observations)
    print("History candidates", len(jobs), "excluded", len(skips), flush=True)
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(evaluate, [(raw, *j) for j in jobs], chunksize=2))
    window.write_results(days, results, windows, root, out)
    skips.to_csv(out / "skipped.tsv", sep="\t", index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-root", type=Path, required=True)
    p.add_argument("--inputs-dir", type=Path, required=True)
    p.add_argument("--days", nargs="+", required=True)
    p.add_argument("--data-dir", type=Path, default=data_dir())
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    if a.workers < 1 or len(a.days) < 3 or a.days != sorted(set(a.days)):
        p.error("Expected positive workers and three or more chronological sessions")
    marks = scan(a.raw_root, a.inputs_dir, a.days, a.workers)
    run(a.raw_root, a.inputs_dir, a.days, marks, a.workers, a.data_dir, a.output)


if __name__ == "__main__":
    main()
