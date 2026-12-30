"""Read-only L1 merge and L2 raw replay. No factor partitions are written."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from ashare_daily import l2, wind_io
from ashare_daily.common import data_dir, partition_path
from build_l2_daily import L1_L2_COLUMNS


def compare(actual: pd.DataFrame, expected: pd.DataFrame) -> pd.DataFrame:
    """Count unequal stored values, including one-sided nulls, without rounding."""
    if not actual.index.is_unique or not expected.index.is_unique:
        raise ValueError("Duplicate symbols")
    if not actual.index.equals(expected.index) or not actual.columns.equals(
        expected.columns
    ):
        raise ValueError("Different symbol or column sets/order")
    nulls = actual.isna() != expected.isna()
    diff = nulls | (actual.ne(expected).fillna(False) & expected.notna())
    left, right = actual.astype(float), expected.astype(float)
    delta = (left - right).abs()
    # IEEE signed zeros compare equal, but can change a replay digest.
    signed_zeros = left.eq(0) & right.eq(0) & (np.signbit(left) != np.signbit(right))
    return pd.DataFrame(
        {
            "rows": len(expected),
            "different": diff.sum(),
            "one_sided_null": nulls.sum(),
            "signed_zero_diff": signed_zeros.sum(),
            "abs_gt_1e-9": (delta > 1e-9).sum(),
            "max_abs": delta.max(),
            "dtype_diff": actual.dtypes != expected.dtypes,
            "example_symbols": {
                c: ",".join(map(str, diff.index[diff[c]][:3])) for c in diff
            },
        }
    )


def _replay(task, *, wind_gap_minute=None):
    date, symbol, raw, wind, gap = task
    if wind:
        folder = wind / symbol
        deal = wind_io.load_deal(folder)
        snap = wind_io.load_snapshot(
            folder, deal=deal, auction_gap_ms=gap, wind_gap_minute=wind_gap_minute
        )
        order = wind_io.load_order(folder)
        if snap.empty or deal.empty or order.empty:
            raise ValueError(f"{symbol} missing Wind input")
        return l2.compute_frames(snap, deal, order, symbol)
    tck, img = l2.load_raw_for_symbol(raw, date, symbol)
    if tck.empty or img.empty:
        raise ValueError(f"{symbol} missing raw input")
    return l2.compute_l2_factors(tck, img, symbol, auction_gap_ms=gap)


def _check_extras(symbols, date, raw, wind):
    """Check eligible L1 symbols absent from the reference, even in sample mode."""
    for symbol in symbols:
        if wind:
            folder = wind / symbol
            if not folder.is_dir() or wind_io.load_deal(folder).empty:
                continue
            if wind_io.load_snapshot(folder).empty:
                continue
        else:
            base = raw / f"dt={date}"
            if not all(
                (base / kind / f"{symbol}.bin.gz").is_file() for kind in ("tck", "img")
            ):
                continue
        raise ValueError(f"{date} extra eligible symbol {symbol}")


def _read_reference(path: Path) -> pd.DataFrame:
    """Reject a known local build, including the daily pipeline's sidecar."""
    ref = pd.read_parquet(path)
    local = "self_built_ashare_daily"
    if ref.attrs.get("source") == local:
        raise ValueError(f"Self-built reference: {path}")
    sidecar = path.with_name("provenance.json")
    if sidecar.is_file():
        meta = json.loads(sidecar.read_text(encoding="utf-8-sig"))
        if meta.get("source") == local:
            # Official sync can replace data.parquet without deleting the
            # previous manifest. Only a different digest proves replacement.
            digest = meta.get("sha256")
            if not isinstance(digest, str) or len(digest) != 64:
                raise ValueError(f"Unverified self-built reference: {path}")
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest.lower() == actual:
                raise ValueError(f"Self-built reference: {path}")
            warnings.warn(
                f"Stale provenance for {path}, verify the replacement source",
                stacklevel=2,
            )
    return ref


def audit(
    root,
    date,
    raw,
    wind,
    workers,
    stride,
    merge_only,
    *,
    gap=None,
    symbols=None,
    wind_gap_minute=None,
):
    ref = _read_reference(partition_path(root, "6_ml_datasets/l1_l2_factors", date))
    if ref.empty or list(ref) != L1_L2_COLUMNS:
        raise ValueError(f"{date} invalid L1/L2 reference schema")
    l1 = pd.read_parquet(partition_path(root, "6_ml_datasets/l1_factors", date))
    if list(l1.drop(columns="time")) != L1_L2_COLUMNS[:118]:
        raise ValueError(f"{date} invalid L1 schema")
    if not ref.symbol.is_unique or not l1.symbol.is_unique:
        raise ValueError(f"{date} duplicate symbols")
    ref = ref.set_index("symbol").sort_index()
    l1 = l1.set_index("symbol")
    if not merge_only:
        _check_extras(l1.index.difference(ref.index), date, raw, wind)
    l1 = l1.loc[ref.index]
    for frame in (ref, l1):
        if not frame.date.eq(pd.Timestamp(date)).all():
            raise ValueError(f"{date} invalid dates")
    x = l1.drop(columns=["date", "time"])
    result = compare(x, ref[x.columns]).assign(source="L1")
    if not merge_only:
        sample = ref.loc[symbols] if symbols is not None else ref.iloc[::stride]
        target = sample[l2.L2_COLUMNS]
        tasks = [(date, s, raw, wind, gap) for s in target.index]
        records = []
        replay = partial(_replay, wind_gap_minute=wind_gap_minute)
        with ProcessPoolExecutor(workers) as pool:
            for i, row in enumerate(pool.map(replay, tasks), 1):
                records.append(row)
                if i % 500 == 0:
                    print(f"{date} {i}/{len(tasks)}", file=sys.stderr, flush=True)
        computed = pd.DataFrame(records, index=target.index)
        l2.align_count_types(computed)
        stats = compare(computed, target).assign(source="wind" if wind else "img")
        result = pd.concat([result, stats])
    return result.assign(
        date=date,
        auction_gap_ms="" if gap is None else f"{gap[0]}-{gap[1]}",
        wind_gap_minute="" if wind_gap_minute is None else wind_gap_minute,
    )


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Separate whole-column parity from counts of individual unequal values."""
    return (
        results.assign(
            exact=results.different.eq(0) & ~results.dtype_diff,
        )
        .groupby(["date", "source"])
        .agg(
            rows=("rows", "first"),
            fields=("rows", "size"),
            exact_fields=("exact", "sum"),
            cells=("rows", "sum"),
            different=("different", "sum"),
            nulls=("one_sided_null", "sum"),
            dtype_diff=("dtype_diff", "sum"),
            abs_gt_1e_9=("abs_gt_1e-9", "sum"),
        )
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dates", required=True, help="YYYYMMDD,YYYYMMDD")
    ap.add_argument("--data-dir", type=Path, default=data_dir())
    sources = ap.add_mutually_exclusive_group()
    sources.add_argument("--raw-root", type=Path)
    sources.add_argument("--wind-root", type=Path, help="Single date folder")
    sources.add_argument("--merge-only", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    sample = ap.add_mutually_exclusive_group()
    sample.add_argument("--stride", type=int, default=1)
    sample.add_argument("--symbols-file", type=Path, help="One L2 symbol per line")
    ap.add_argument(
        "--auction-gap-ms",
        nargs=2,
        type=int,
        metavar=("START", "END"),
        help="Single-session static repeat gap in milliseconds within a minute",
    )
    ap.add_argument(
        "--wind-gap-minute",
        type=int,
        choices=range(26, 30),
        help="Audit a single legacy Wind 09:mm gap at this minute (research only)",
    )
    ap.add_argument("--report", type=Path, help="Optional per-field TSV")
    args = ap.parse_args()
    dates = args.dates.split(",")
    gap = tuple(args.auction_gap_ms) if args.auction_gap_ms else None
    if args.wind_gap_minute is not None and (not args.wind_root or not gap):
        ap.error("--wind-gap-minute requires --wind-root and --auction-gap-ms")
    if gap and (
        args.merge_only or len(dates) != 1 or not 0 <= gap[0] < gap[1] <= 60000
    ):
        ap.error("Gap requires one L2 date and 0 <= START < END <= 60000")
    symbols = None
    if args.symbols_file:
        symbols = args.symbols_file.read_text(encoding="utf-8-sig").split()
        if args.merge_only or not symbols or len(symbols) != len(set(symbols)):
            ap.error("Expected a nonempty list of unique symbols for L2 replay")
    if args.wind_root and len(dates) != 1:
        ap.error("--wind-root requires exactly one date")
    if args.stride < 1 or args.workers < 1:
        ap.error("Stride and workers must be positive")
    if any(len(d) != 8 or not d.isdigit() for d in dates):
        ap.error("Expected YYYYMMDD")
    if args.report and args.report.suffix.lower() != ".tsv":
        ap.error("--report must be a TSV")
    raw = args.raw_root or args.data_dir.parent / "ashare_l2_raw"
    results = pd.concat(
        audit(
            args.data_dir,
            d,
            raw,
            args.wind_root,
            args.workers,
            args.stride,
            args.merge_only,
            gap=gap,
            wind_gap_minute=args.wind_gap_minute,
            symbols=symbols,
        )
        for d in dates
    )
    results.index.name = "field"
    if args.report:
        results.to_csv(args.report, sep="\t", encoding="utf-8-sig")
    print(summarize(results).to_string())
    return int(bool(results.different.any() or results.dtype_diff.any()))


if __name__ == "__main__":
    raise SystemExit(main())
