"""Read-only TDX/THS snapshot audit, optionally comparing saved 4096 responses."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ashare_daily import l2, wind_io
from ashare_daily.common import data_dir, partition_path
from audit_l1_l2 import _read_reference, compare
from backend.shared.stock_utils import StockCodeUtil
from build_l2_elths import _overlay_elths_on_img

END = 54_090_000
SESSIONS = ("pre_open", "opening", "am", "lunch", "pm", "post", "outside")
BOUNDARIES = [33300000, 34200000, 41403001, 46800000, 54000001, END + 1]
SCALARS = {
    "last": "price",
    "total_volume_shares": "cum_volume",
    "total_trades": "deal_count",
    "total_amount": "cum_amount",
    "total_bid_volume_shares": "total_bid_vol",
    "total_ask_volume_shares": "total_ask_vol",
}
FIELDS = list(SCALARS.values()) + [
    f"{side}_{field}{i}"
    for side in ("bid", "ask")
    for field in ("price", "vol")
    for i in range(1, 11)
]


def elapsed_ms(hms):
    raw = np.asarray(hms, dtype=np.int64)
    sec = raw // 1000
    h, m, s = sec // 10000, sec // 100 % 100, sec % 100
    if ((h < 0) | (h >= 24) | (m >= 60) | (s >= 60)).any():
        raise ValueError("Invalid HHMMSSmmm")
    return (h * 3600 + m * 60 + s) * 1000 + raw % 1000


def profile(times):
    times = np.asarray(times, dtype=np.int64)
    segments = np.searchsorted(BOUNDARIES, times, side="right")
    out = {}
    for i, key in enumerate(SESSIONS):
        values = times[segments == i]
        unique, counts = np.unique(values, return_counts=True)
        out[key] = {
            "rows": len(values),
            "unique": len(unique),
            "extra_rows": len(values) - len(unique),
            "duplicate_times": int((counts > 1).sum()),
            "first": int(unique[0]) if len(unique) else None,
            "last": int(unique[-1]) if len(unique) else None,
        }
    return out


def time_diff(wind, other):
    left = Counter(int(t) for t in wind if t <= END)
    right = Counter(int(t) for t in other if t <= END)
    common = left.keys() & right.keys()
    return {
        "only_wind": sorted(left.keys() - right.keys()),
        "only_source": sorted(right.keys() - left.keys()),
        "multiplicity": [
            (t, left[t], right[t]) for t in sorted(common) if left[t] != right[t]
        ],
        "common": len(common),
    }


def values(wind, source):
    # Retain occurrence numbers at repeated timestamps, never form a Cartesian join.
    def numbered(frame):
        frame = frame.loc[frame.index <= END].copy()
        frame.index = pd.MultiIndex.from_arrays(
            [frame.index, frame.groupby(level=0, sort=False).cumcount()]
        )
        return frame

    left, right = numbered(wind), numbered(source)
    common = left.index.intersection(right.index, sort=False)
    a = left.reindex(index=common, columns=FIELDS)
    b = right.reindex(index=common, columns=FIELDS)
    valid = a.notna() & b.notna()
    mismatch = valid & a.ne(b)
    return {
        "common_rows": len(common),
        "compared": valid.sum().to_dict(),
        "missing_source": b.isna().sum().to_dict(),
        "missing_wind": a.isna().sum().to_dict(),
        "different": mismatch.sum().to_dict(),
        "verified": bool(
            len(common) and valid.all().all() and not mismatch.any().any()
        ),
    }


def wind_raw(path, day, symbol):
    df = wind_io._read_csv(path).iloc[:, : len(wind_io.SNAP_COLS)].copy()
    df.columns = wind_io.SNAP_COLS[: len(df.columns)]
    if (
        df.empty
        or not df.wind_code.eq(symbol).all()
        or not df.trade_date.astype(str).eq(day).all()
    ):
        raise ValueError("Wrong/empty Wind snapshot input")
    for name in wind_io.SNAP_PRICE_COLS:
        df[name] = pd.to_numeric(df[name], errors="raise") / 10000
    df.index = elapsed_ms(df.time)
    return df.sort_index(kind="stable")


def tdx_raw(img):
    data = {col: img[key].to_numpy() for key, col in SCALARS.items()}
    for i, col in enumerate(
        ["deal_count", "cum_volume", "total_bid_vol", "total_ask_vol"], 1
    ):
        valid = f"totals_valid_{i}"
        if valid in img:
            data[col] = np.where(img[valid], data[col], np.nan)
    for side in ("bid", "ask"):
        for i in range(1, 11):
            data[f"{side}_price{i}"] = img[f"{side}_px_{i}"].to_numpy()
            exact = f"{side}_shares_{i}"
            if exact in img:
                data[f"{side}_vol{i}"] = np.where(
                    img[f"{side}_shares_valid_{i}"], img[exact], np.nan
                )
    return pd.DataFrame(data, index=elapsed_ms(img.time_ms))


def ths_raw(result):
    rows = []
    for snap in result.wind_range:
        row = {
            "ms": snap.elapsed_ms,
            "price": snap.last_price,
            "cum_volume": snap.cumulative_volume,
            "deal_count": snap.cumulative_trades,
            "cum_amount": snap.cumulative_amount,
        }
        for dt, col in (("dt123", "total_bid_vol"), ("dt125", "total_ask_vol")):
            if dt + "_raw" not in snap.raw_fields:
                row[col] = snap.raw_fields.get(dt)
        for side, levels in (("bid", snap.bid_levels), ("ask", snap.ask_levels)):
            for level in levels:
                row[f"{side}_price{level.level}"] = level.price
                row[f"{side}_vol{level.level}"] = level.shares
        rows.append(row)
    return pd.DataFrame(rows).set_index("ms") if rows else pd.DataFrame()


def sha(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
        return digest.hexdigest()


def factor_changes(base, merged, expected):
    """Compare the same symbol/field cells in both paths, including null changes."""

    def different(frame):
        if not frame.index.equals(expected.index) or not frame.columns.equals(
            expected.columns
        ):
            raise ValueError("Unaligned TDX and hybrid factor samples")
        return (frame.isna() != expected.isna()) | (
            frame.ne(expected).fillna(False) & expected.notna()
        )

    before, after = different(base), different(merged)
    return pd.DataFrame(
        {
            "resolved": (before & ~after).sum(),
            "introduced": (~before & after).sum(),
            "still_different": (before & after).sum(),
        }
    )


def code_hashes():
    base = Path(__file__).resolve().parent
    files = [
        Path(__file__).resolve(),
        base / "audit_l1_l2.py",
        base / "build_l2_elths.py",
    ]
    files.extend(
        base / "ashare_daily" / name
        for name in (
            "l2.py",
            "l2_io.py",
            "book_replay.py",
            "snapshot_clock.py",
            "wind_io.py",
        )
    )
    return {p.relative_to(base).as_posix(): sha(p) for p in files}


def run_symbol(task):
    day, symbol, raw_root, wind_root, ths_dir = task
    report = {"date": day, "symbol": symbol}
    factors = {}
    try:
        wind_path = wind_root / symbol / "行情.csv"
        wind = wind_raw(wind_path, day, symbol)
        raw = raw_root / f"dt={day}"
        report["sha256"] = {
            "wind": sha(wind_path),
            **{k: sha(raw / k / f"{symbol}.bin.gz") for k in ("img", "tck")},
        }
        tck, img = l2.load_raw_for_symbol(raw_root, day, symbol)
        if tck.empty or img.empty:
            raise ValueError("empty TDX input")
        report["tck_trade_count"] = int(
            ((tck.rec_type == 1) & (tck.exec_type_or_side != ord("C"))).sum()
        )
        report["tdx_header"] = {
            kind: {
                k: df.attrs["header"].get(k)
                for k in ("version", "collector_version", "record_count", "source")
            }
            for kind, df in (("img", img), ("tck", tck))
        }
        original = tdx_raw(img)
        normalized = original[~original.index.duplicated(keep="last")]
        report["sessions"] = {
            "wind": profile(wind.index),
            "tdx": profile(original.index),
            "normalized": profile(normalized.index),
        }
        report["tdx_time"] = time_diff(wind.index, original.index)
        report["normalized_time"] = time_diff(wind.index, normalized.index)
        report["raw_values"] = values(wind, normalized)
        times = original.index.to_numpy()
        report["regressions"] = [
            {"index": int(i), "previous": int(times[i - 1]), "time": int(times[i])}
            for i in np.flatnonzero(np.diff(times) < 0) + 1
        ]
        report["non_contiguous"] = [
            int(i)
            for i in np.flatnonzero(original.index.duplicated())
            if times[i] != times[i - 1]
        ]
        recovered = []

        def capture(frame, source):
            recovered.append(frame.copy())
            return frame

        snap, deal, order = l2._build_frames(
            tck, img, symbol, overlay=capture, trace=True
        )
        report["factor_row_sources"] = snap.pop("_row_source").value_counts().to_dict()
        report["factor_time"] = time_diff(wind.index, np.rint(snap.seconds * 1000))
        recovered[0].index = normalized.index
        for name in ("deal_count", "cum_amount", "total_bid_vol", "total_ask_vol"):
            recovered[0][name] = normalized[name]
        report["recovered_values"] = values(wind, recovered[0])
        factors["tdx"] = l2.compute_frames(snap, deal, order, symbol)
        if ths_dir:
            from elths import audit_depth10_response

            path = ths_dir / f"{symbol}.hd1"
            report["sha256"]["ths"] = sha(path)
            code, _ = StockCodeUtil.split_suffix(symbol)
            audit = audit_depth10_response(path.read_bytes(), code, day)
            report["ths"] = {
                "request": audit.request,
                "truncated": audit.truncated,
                "declared": audit.declared_count,
                "decoded": len(audit.decoded),
                "output": len(audit.snapshots),
                "statuses": dict(Counter(audit.statuses)),
                "dates": sorted({r.trade_date for r in audit.snapshots}),
                "datatypes": audit.returned_datatypes,
                "price_semantics": dict(
                    Counter(s.price_semantics for s in audit.snapshots)
                ),
            }
            ts = [
                s.elapsed_ms
                for s in audit.snapshots
                if audit.statuses[s.record_index] == "ok"
            ]
            report["sessions"]["ths"] = profile(ts)
            report["ths_time"] = time_diff(wind.index, ts)
            report["ths_values"] = values(wind, ths_raw(audit))
            if audit.truncated or audit.declared_count is None:
                raise ValueError("Incomplete or unverified 4096 response")

            def overlay(frame, source):
                return _overlay_elths_on_img(
                    frame,
                    audit.snapshots,
                    symbol=symbol,
                    date=day,
                    source=source,
                    stats=report.setdefault("hybrid", {}),
                )

            merged = l2._build_frames(tck, img, symbol, overlay=overlay)
            factors["hybrid"] = l2.compute_frames(*merged, symbol)
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    return report, factors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", required=True)
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--wind-root", required=True, type=Path)
    parser.add_argument("--ths-dir", type=Path, help="Saved responses named SYMBOL.hd1")
    parser.add_argument("--symbols-file", type=Path)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    day = args.date
    if not (len(day) == 8 and day.isdigit() and args.workers > 0):
        parser.error("Expected YYYYMMDD and positive worker count")
    root = data_dir()
    l1_path = partition_path(root, "6_ml_datasets/l1_factors", day)
    l1 = pd.read_parquet(l1_path)
    if not l1.symbol.is_unique or not l1.date.eq(pd.Timestamp(day)).all():
        raise ValueError("Invalid L1 date or duplicate symbols")
    raw = args.raw_root / f"dt={day}"
    available = {
        k: {p.name.removesuffix(".bin.gz") for p in (raw / k).glob("*.bin.gz")}
        for k in ("img", "tck")
    }
    if args.ths_dir:
        available["ths"] = {p.stem for p in args.ths_dir.glob("*.hd1")}
    available["wind"] = {p.parent.name for p in args.wind_root.glob("*/行情.csv")}
    symbols = sorted(set(l1.symbol) & available["tck"] & available["img"])
    if args.symbols_file:
        symbols = args.symbols_file.read_text(encoding="utf-8-sig").split()
    if (
        not symbols
        or len(set(symbols)) != len(symbols)
        or set(symbols) - set(l1.symbol)
    ):
        raise ValueError("Expected nonempty unique L1 symbols")
    out = args.report_dir
    out.mkdir(parents=True, exist_ok=True)
    tasks = [(day, s, args.raw_root, args.wind_root, args.ths_dir) for s in symbols]
    candidates = {"tdx": {}}
    if args.ths_dir:
        candidates["hybrid"] = {}
    counts = Counter()
    with (out / f"alignment_{day}.jsonl").open("w", encoding="utf-8") as f:
        with ProcessPoolExecutor(args.workers) as pool:
            for report, rows in pool.map(run_symbol, tasks):
                f.write(json.dumps(report, ensure_ascii=False) + "\n")
                for source, row in rows.items():
                    candidates[source][report["symbol"]] = row
                counts["errors"] += int("error" in report)
                if "tdx_time" in report:
                    counts["only_wind"] += len(report["tdx_time"]["only_wind"])
                    counts["only_tdx"] += len(report["tdx_time"]["only_source"])
                    counts["extra_tdx"] += sum(
                        v["extra_rows"] for v in report["sessions"]["tdx"].values()
                    )
                if "hybrid" in report:
                    counts.update(report["hybrid"])
    # The reference is opened only after all candidate calculations have completed.
    reference_path = partition_path(root, "6_ml_datasets/l1_l2_factors", day)
    ref = _read_reference(reference_path)
    if not ref.symbol.is_unique or not ref.date.eq(pd.Timestamp(day)).all():
        raise ValueError("Invalid reference date or duplicate symbols")
    expected = set(ref.symbol)
    selection = set(symbols)
    scope = selection if args.symbols_file else expected
    inventory = {
        k: {
            "files": len(v),
            "missing": sorted(scope - v),
            "extra_vs_full_reference": sorted(v - expected),
        }
        for k, v in available.items()
    }
    summary = {
        "date": day,
        "scope": "sample" if args.symbols_file else "full",
        "requested": len(symbols),
        "reference": len(expected),
        "sha256": {
            "l1": sha(l1_path),
            "reference": sha(reference_path),
            "code": code_hashes(),
        },
        "missing_candidates": sorted(scope - selection),
        "extra_candidates": sorted(selection - expected),
        "inputs": inventory,
        "counts": dict(counts),
        "paths": {},
    }
    ref = ref.set_index("symbol")
    failed = bool(
        counts["errors"]
        or counts["stock_fallback"]
        or scope != selection
        or selection - expected
    )
    baseline = None
    for key, rows in candidates.items():
        selected = sorted(set(rows) & scope & expected)
        status = {
            "computed": len(rows),
            "compared": len(selected),
            "cells": len(selected) * len(l2.L2_COLUMNS),
            "missing": sorted(scope - set(rows)),
        }
        summary["paths"][key] = status
        if not selected:
            failed = True
            continue
        actual = pd.DataFrame.from_dict(rows, orient="index").loc[
            selected, l2.L2_COLUMNS
        ]
        l2.align_count_types(actual)
        expected_values = ref.loc[selected, l2.L2_COLUMNS]
        stats = compare(actual, expected_values)
        if key == "tdx":
            baseline = actual
        elif baseline is not None:
            changes = factor_changes(baseline.loc[selected], actual, expected_values)
            stats = stats.join(changes)
            status["vs_tdx"] = {k: int(v) for k, v in changes.sum().items()}
        stats.assign(date=day, source=key).to_csv(out / f"{key}_{day}.tsv", sep="\t")
        status.update(
            fields=len(stats),
            different=int(stats.different.sum()),
            one_sided_null=int(stats.one_sided_null.sum()),
            dtype_diff=int(stats.dtype_diff.sum()),
        )
        failed |= bool(
            set(selected) != scope or stats.different.any() or stats.dtype_diff.any()
        )
    (out / f"summary_{day}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(day, counts, summary["paths"])
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
