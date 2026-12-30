"""Measure the effect of a different sampling clock on an unchanged TDX book.

This is a paired diagnostic only. No builder or TDX-only entry point imports
this module. Only identity, day and timestamps are taken from the Wind file.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from ashare_daily import l2, tdx_clock, tdx_only
from ashare_daily.common import data_dir, partition_path
from ashare_daily.l2_ref.moments import POWER_RUNTIME
from ashare_daily.wind_clock import sample_static, wind_times
from audit_l1_l2 import _read_reference, compare


def _worker(task, *, legacy_gap=None):
    root, vendor, day, symbol, evidence = task
    tape, img = tdx_only.load_active(root, day, symbol, require_v2=True)
    frame, trades, orders, _, _ = tdx_clock.factor_frames(tape, img, symbol, evidence)

    def evaluate(quotes):
        return l2.compute_frames(
            quotes.drop(columns="_row_source"), trades, orders, symbol
        )

    base = evaluate(frame)
    times = wind_times(
        vendor / symbol / "行情.csv",
        symbol,
        day,
        legacy_gap=legacy_gap,
        offset_ms=frame.attrs.get("tdx_offset_ms"),
        check_coverage=True,
    )
    trial, info = sample_static(frame, times)
    info["unresolved_ticks"] = len(np.setxor1d(times, trial.seconds))
    return symbol, info, base, evaluate(trial) if trial is not frame else base


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--day", required=True)
    p.add_argument("--raw-root", required=True, type=Path)
    p.add_argument("--wind-root", required=True, type=Path)
    p.add_argument("--symbols-file", type=Path)
    p.add_argument("--report", required=True, type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--legacy-gap-ms", type=int, nargs=2, metavar=("START", "END"))
    p.add_argument("--legacy-gap-minute", type=int, choices=range(26, 30))
    args = p.parse_args()
    if not (args.day.isdigit() and len(args.day) == 8 and args.workers > 0):
        p.error("Expected YYYYMMDD and a positive worker count")
    if args.report.suffix.lower() != ".tsv":
        p.error("Expected a TSV report")
    gap = None
    if args.legacy_gap_ms is not None or args.legacy_gap_minute is not None:
        if not args.legacy_gap_ms or args.legacy_gap_minute is None:
            p.error("Specify both --legacy-gap-ms and --legacy-gap-minute")
        start, end = args.legacy_gap_ms
        if not 0 <= start < end <= 60000:
            p.error("Invalid gap interval in milliseconds")
        gap = ((start, end), args.legacy_gap_minute)
    folder = args.raw_root / f"dt={args.day}" / "tck"
    names = sorted(
        path.name.removesuffix(".bin.gz") for path in folder.glob("*.bin.gz")
    )
    selected = (
        args.symbols_file.read_text(encoding="utf-8-sig").split()
        if args.symbols_file
        else names
    )
    if (
        not selected
        or len(set(selected)) != len(selected)
        or set(selected) - set(names)
    ):
        p.error("Empty, duplicate, or missing TDX symbols")
    # Selection narrows only the expensive factor evaluation.
    clocks = tdx_clock.session_clocks(args.raw_root, args.day, names)
    tasks = [
        (args.raw_root, args.wind_root, args.day, s, clocks.get(s)) for s in selected
    ]
    details, before, after = {}, {}, {}
    with ProcessPoolExecutor(args.workers) as pool:
        worker = partial(_worker, legacy_gap=gap)
        for s, info, plain, trial in pool.map(worker, tasks, chunksize=2):
            details[s], before[s], after[s] = info, plain, trial
    ref = _read_reference(
        partition_path(data_dir(), "6_ml_datasets/l1_l2_factors", args.day)
    )
    if not ref.symbol.is_unique or not ref.date.eq(pd.Timestamp(args.day)).all():
        raise ValueError("Invalid reference identities")
    if not args.symbols_file and set(names) != set(ref.symbol):
        raise ValueError("TDX and reference universes differ")
    ref = ref.set_index("symbol").loc[selected, l2.L2_COLUMNS]
    report = pd.DataFrame.from_dict(details, orient="index").fillna(0).astype(int)

    def mismatches(values):
        x = pd.DataFrame.from_dict(values, orient="index").loc[selected, l2.L2_COLUMNS]
        l2.align_count_types(x)
        if compare(x, ref).dtype_diff.any():
            raise ValueError("Factor dtype differs")
        return x.ne(ref) & ~(x.isna() & ref.isna())

    old, new = mismatches(before), mismatches(after)
    report["tdx_diff"] = old.sum(axis=1)
    report["trial_diff"] = new.sum(axis=1)
    report["introduced"] = (new & ~old).sum(axis=1)
    report["day"] = args.day
    report["power_runtime"] = POWER_RUNTIME
    if gap is not None:
        report["legacy_start_ms"], report["legacy_end_ms"] = gap[0]
        report["legacy_minute"] = gap[1]
    report.to_csv(args.report, sep="\t", index_label="symbol")
    print(report[["tdx_diff", "trial_diff", "introduced"]].sum().to_string())
    return int(old.any().any() or new.any().any())


if __name__ == "__main__":
    raise SystemExit(main())
