"""Verify TDX v2 + Wind static sampling, without writing any factor partitions."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from functools import partial
from pathlib import Path

import pandas as pd

from ashare_daily import l2, tdx_clock, tdx_only, wind_clock
from ashare_daily.common import data_dir, partition_path
from ashare_daily.l2_ref.moments import POWER_RUNTIME


def _inspect(symbol, *, day, wind):
    try:
        ticks = wind_clock.wind_times(
            wind / symbol / "行情.csv", symbol, day, check_coverage=True
        )
    except (ValueError, OSError, OverflowError) as exc:
        return symbol, {"error": str(exc)}
    return symbol, {
        "rows": len(ticks),
        "first_sec": int(ticks[0]),
        "last_sec": int(ticks[-1]),
        "lunch": int(((ticks >= 41404) & (ticks < 46800)).sum()),
        "error": "",
    }


def check_clocks(raw, day, wind, workers):
    """Check a new delivery independently of L1, reference and factor computation."""
    active, _ = tdx_only.inventory(raw, day, require_v2=True)
    reader = partial(_inspect, day=day, wind=wind)
    with ProcessPoolExecutor(workers) as pool:
        records = dict(pool.map(reader, active, chunksize=10))
    return pd.DataFrame.from_dict(records, orient="index")


def _one(symbol, evidence, *, raw, day, wind, gap):
    return wind_clock.compute(raw, day, symbol, evidence, wind, legacy_gap=gap)


def replay(raw, day, wind, workers, gap):
    active, inactive = tdx_only.inventory(raw, day, require_v2=True)
    clocks = tdx_clock.session_clocks(raw, day, active)
    worker = partial(_one, raw=raw, day=day, wind=wind, gap=gap)
    rows, inputs = [], []
    with ProcessPoolExecutor(workers) as pool:
        for info, values in pool.map(
            worker, active, map(clocks.get, active), chunksize=3
        ):
            if set(values) != set(l2.L2_COLUMNS):
                raise ValueError(f"{day} {info['symbol']}: incomplete L2 results")
            inputs.append(info)
            rows.append(values)
            if len(rows) % 500 == 0:
                print(day, len(rows), "/", len(active), flush=True)
    details = pd.DataFrame(inputs).set_index("symbol")
    if details.index.tolist() != active:
        raise ValueError("Invalid computation order")
    actual = pd.DataFrame(rows, index=active)[l2.L2_COLUMNS]
    l2.align_count_types(actual)
    return actual, details, inactive


def validate(actual, day):
    from audit_l1_l2 import _read_reference, compare

    path = partition_path(data_dir(), "6_ml_datasets/l1_l2_factors", day)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    ref = _read_reference(path)
    if (
        not ref.date.eq(pd.Timestamp(day)).fillna(False).all()
        or ref.symbol.isna().any()
        or actual.empty
        or not ref.symbol.is_unique
        or set(ref.symbol) != set(actual.index)
        or not actual.index.is_unique
        or len(set(actual.columns)) != 211
        or list(actual.columns) != list(l2.L2_COLUMNS)
    ):
        raise ValueError(f"{day}: invalid reference keys or L2 schema")
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(f"{day}: reference changed while reading")
    expected = ref.set_index("symbol").loc[actual.index, actual.columns]
    stats = compare(actual, expected)
    mismatch = stats[
        ["different", "one_sided_null", "signed_zero_diff", "dtype_diff"]
    ].any(axis=1)
    summary = {
        "reference_sha256": sha,
        "power_runtime": POWER_RUNTIME,
        "stocks": len(actual),
        "values": actual.size,
        "exact_columns": int((~mismatch).sum()),
        "different": int(stats.different.sum()),
        "one_sided_null": int(stats.one_sided_null.sum()),
        "signed_zero_diff": int(stats.signed_zero_diff.sum()),
        "dtype_diff": int(stats.dtype_diff.sum()),
    }
    return summary, stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--session",
        action="append",
        nargs=2,
        required=True,
        metavar=("YYYYMMDD", "WIND_ROOT"),
    )
    p.add_argument("--raw-root", type=Path, required=True)
    p.add_argument("--report-dir", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--check-only",
        action="store_true",
        help="Check full Wind clock coverage without L1, factor replay or reference",
    )
    p.add_argument("--legacy-gap-ms", type=int, nargs=2)
    p.add_argument("--legacy-gap-minute", type=int, choices=range(26, 30))
    args = p.parse_args()
    if args.workers <= 0 or len({d for d, _ in args.session}) != len(args.session):
        p.error("Expected positive workers and unique dates")
    gap = None
    if args.legacy_gap_ms is not None or args.legacy_gap_minute is not None:
        if (
            args.check_only
            or len(args.session) != 1
            or not args.legacy_gap_ms
            or args.legacy_gap_minute is None
        ):
            p.error(
                "Historical calibration requires one replay session, gap interval and minute"
            )
        start, stop = args.legacy_gap_ms
        if not 0 <= start < stop <= 60000:
            p.error("Invalid legacy interval")
        gap = ((start, stop), args.legacy_gap_minute)
    out = args.report_dir
    out.mkdir(parents=True, exist_ok=True)
    failed = False
    for day, folder in args.session:
        if len(day) != 8 or datetime.strptime(day, "%Y%m%d").strftime("%Y%m%d") != day:
            p.error("Expected YYYYMMDD")
        print(day, "scanning raw inventory", flush=True)
        if args.check_only:
            clocks = check_clocks(args.raw_root, day, Path(folder), args.workers)
            clocks.to_csv(out / f"coverage_{day}.tsv", sep="\t", index_label="symbol")
            bad = int(clocks.error.ne("").sum())
            print(day, len(clocks), "stocks,", bad, "invalid Wind clocks", flush=True)
            failed |= bad > 0
            continue
        actual, details, inactive = replay(
            args.raw_root, day, Path(folder), args.workers, gap
        )
        summary, stats = validate(actual, day)
        summary.update(
            day=day,
            source="tdx_wind_clock_legacy" if gap else "tdx_wind_clock",
            legacy_gap=gap,
            inactive=inactive,
        )
        for window in ("pre", "wait", "lunch", "post"):
            for key in (window, window + "_reported"):
                details[key] = (
                    details.get(key, pd.Series(0, index=details.index))
                    .fillna(0)
                    .astype(int)
                )
        summary.update(wind_clock.summarize(details.to_dict("index"), details.index))
        stats.to_csv(out / f"compared_{day}.tsv", sep="\t", index_label="field")
        details.to_csv(out / f"inputs_{day}.tsv", sep="\t")
        (out / f"summary_{day}.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print(summary, flush=True)
        failed |= summary["exact_columns"] != 211
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
