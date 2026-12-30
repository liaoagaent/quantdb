"""Compare 211 independently recomputed L2 fields. Write reports only.

The daily TDX plan sees only TDX v2 and at most five earlier cached scans.
The optional diagnostic changes static sampling on a separate TDX view.
The comparison target is a Wind replay, not an official factor partition.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]

from ashare_daily import (  # noqa: E402
    l2,
    tdx_clock,
    tdx_history,
    tdx_only,
    tdx_static,
    wind_clock,
    wind_io,
)
from ashare_daily.l2_ref.moments import POWER_RUNTIME  # noqa: E402
from ashare_daily.static_sampling import sample_static  # noqa: E402
from audit_l1_l2 import compare  # noqa: E402
from backend.shared.stock_utils import StockCodeUtil  # noqa: E402
from build_l2_daily import _check_shadow  # noqa: E402

FIELDS = list(l2.L2_COLUMNS)
WIND = ("行情.csv", "逐笔成交.csv", "逐笔委托.csv")
DETAILS = ("mode", "symbol", "field", "actual", "wind", "one_sided_null", "signed_zero")


def _universe(path, day):
    stamp = datetime.strptime(day, "%Y%m%d")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    frame = pd.read_csv(path, usecols=["symbol", "time", "factor_pool", "active"])
    if (
        stamp.strftime("%Y%m%d") != day
        or hashlib.sha256(path.read_bytes()).hexdigest() != digest
        or frame.empty
        or frame.isna().any().any()
        or not frame.symbol.is_unique
        or not frame.time.eq(stamp.date().isoformat()).all()
        or not all(
            pd.api.types.is_bool_dtype(frame[c]) for c in ("active", "factor_pool")
        )
        or not pd.api.types.is_string_dtype(frame.symbol)
        or not frame.symbol.str.fullmatch(r"[0-9]{6}\.(SH|SZ|BJ)").all()
    ):
        raise ValueError("Invalid same-day universe")
    active = frame.loc[frame.factor_pool & frame.active, "symbol"].tolist()
    if not active or any(StockCodeUtil.exchange(s) not in {"SH", "SZ"} for s in active):
        raise ValueError("Expected active SH/SZ factor pool")
    return active, digest


def _plan(raw, day, active, workers):
    peers, _ = tdx_only.inventory(raw, day, require_v2=True, exclude_bj=True)
    if set(peers) != set(active):
        raise ValueError(
            "TDX active universe differs from factor pool, "
            f"missing={sorted(set(active) - set(peers))[:10]}, "
            f"extra={sorted(set(peers) - set(active))[:10]}"
        )
    previous = tdx_history.load(raw, day, limit=5)
    today = tdx_static.scan(raw, day, peers, workers)
    if today.symbol.tolist() != peers or not today.day.eq(day).all():
        raise ValueError("Incomplete TDX clock observations")
    proposals, plan = tdx_static.infer([*previous, today], weighted=True)
    clocks = tdx_clock.session_clocks(raw, day, peers)
    return clocks, proposals, plan


def _events(path, symbol, day):
    # Check identities before load_deal/load_order discard cancels or invalid
    # events. Use only the two identity columns in this inexpensive pass.
    with path.open("rb") as stream:
        if re.match(rb"[0-9]{6}\.(SH|SZ),", stream.readline()):
            raise ValueError(f"Missing Wind header in {path.name}")
    keys = pd.read_csv(
        path,
        usecols=[0, 2],
        encoding="gb18030",
        encoding_errors="replace",
        dtype=str,
        low_memory=False,
    )
    if (
        keys.empty
        or keys.isna().any().any()
        or not keys.iloc[:, 0].eq(symbol).all()
        or not keys.iloc[:, 1].eq(day).all()
    ):
        raise ValueError(f"{path.name} empty or wrong symbol/date")


def _event_check(name, tdx, wind, columns):
    """Compare formula inputs in feed order. Do not pair rows on unequal lengths."""
    result = {
        f"{name}_tdx_rows": len(tdx),
        f"{name}_wind_rows": len(wind),
        f"{name}_tdx_shares": int(tdx.volume.sum()),
        f"{name}_wind_shares": int(wind.volume.sum()),
    }
    if len(tdx) != len(wind):
        return result
    different = np.zeros(len(tdx), dtype=bool)
    for field in columns:
        a = tdx[field].reset_index(drop=True)
        b = wind[field].reset_index(drop=True)
        mask = a.isna().ne(b.isna()) | (a.ne(b).fillna(False) & b.notna())
        result[f"{name}_{field}_diff"] = int(mask.sum())
        different |= mask.to_numpy(dtype=bool)
    result[f"{name}_positional_diff"] = int(different.sum())
    return result


def _wind(folder, symbol, day, *, events=None):
    times = wind_clock.wind_times(folder / WIND[0], symbol, day, check_coverage=True)
    for name in WIND[1:]:
        _events(folder / name, symbol, day)
    trades = wind_io.load_deal(folder)
    quotes = wind_io.load_snapshot(folder, deal=trades)
    orders = wind_io.load_order(folder)
    for name, rows, columns in (
        (WIND[0], quotes, wind_io.SNAP_COLS),
        (WIND[1], trades, wind_io.DEAL_COLS),
        (WIND[2], orders, wind_io.ORDER_COLS),
    ):
        if (
            rows.empty
            or not set(columns).issubset(rows)
            or not rows.wind_code.eq(symbol).fillna(False).all()
            or not rows.trade_date.astype(str).eq(day).all()
        ):
            raise ValueError(f"Invalid Wind table {name}")
    if not np.array_equal(times, quotes.seconds.to_numpy()):
        raise ValueError("Wind snapshot times changed during replay")
    if events is not None:
        deals, local_orders, info = events
        fields = ("seconds", "price", "volume")
        info.update(_event_check("trade", deals, trades, (*fields, "side")))
        info.update(
            _event_check(
                "order",
                local_orders,
                orders,
                (*fields, "exch_order_id", "order_type", "order_code"),
            )
        )
    return l2.compute_frames(quotes, trades, orders, symbol), times


def _factors(view, trades, orders, symbol):
    return l2.compute_frames(view.drop(columns="_row_source"), trades, orders, symbol)


def _one(task, *, event_check=False):
    raw, day, symbol, clock, proposal, folder, diagnostic = task
    results, gaps, info = {}, [], {}
    source = "tdx"
    try:
        tape, img = tdx_only.load_active(raw, day, symbol, require_v2=True)
        frame, deals, orders, _, _ = tdx_clock.factor_frames(tape, img, symbol, clock)
        daily, edits = tdx_static.apply(frame, deals, orders, symbol, proposal)
        results[source] = _factors(daily, deals, orders, symbol)
        info.update({f"tdx_{key}": value for key, value in edits.items()})
        source = "wind"
        events = (deals, orders, info) if event_check else None
        results[source], times = _wind(folder, symbol, day, events=events)
        info["daily_clock_missing"] = int(len(np.setdiff1d(times, daily.seconds)))
        info["daily_clock_extra"] = int(len(np.setdiff1d(daily.seconds, times)))
        if diagnostic:
            source = "diagnostic"
            view, _ = sample_static(frame, times)
            info["unresolved_ticks"] = int(len(np.setxor1d(times, view.seconds)))
            results[source] = (
                results["tdx"]
                if view.equals(daily)
                else _factors(view, deals, orders, symbol)
            )
    except Exception as exc:
        gaps.append((symbol, source, f"{type(exc).__name__}: {exc}"))
    for key in list(results):
        if set(results[key]) != set(FIELDS):
            del results[key]
            gaps.append((symbol, key, "Incomplete L2 output schema"))
    return symbol, results, gaps, info


def _values(records, symbols, key):
    frame = pd.DataFrame(
        [records[s][key] for s in symbols], index=symbols, columns=FIELDS
    )
    l2.align_count_types(frame)
    return frame


def _compare(records, symbols, mode, detail, baseline=None):
    valid = sorted(
        s for s in symbols if {mode, "wind", "tdx"} <= records.get(s, {}).keys()
    )
    if not valid:
        return None, None, None
    actual = _values(records, valid, mode)
    wind = _values(records, valid, "wind")
    fields = compare(actual, wind)
    fields["actual_dtype"] = actual.dtypes.astype(str)
    fields["wind_dtype"] = wind.dtypes.astype(str)
    nulls = actual.isna() != wind.isna()
    a, b = actual.astype(float), wind.astype(float)
    signed = a.eq(0) & b.eq(0) & (np.signbit(a) != np.signbit(b))
    bad = nulls | (actual.ne(wind).fillna(False) & wind.notna()) | signed
    fields["unequal"] = bad.sum()
    fields["mode"] = mode
    stocks = pd.DataFrame(
        {
            "mode": mode,
            "unequal": bad.sum(axis=1),
            "one_sided_null": nulls.sum(axis=1),
            "signed_zero_diff": signed.sum(axis=1),
        }
    )
    if baseline is not None:
        before = baseline.loc[valid]
        for key, mask in (("fixed", before & ~bad), ("introduced", bad & ~before)):
            fields[key] = mask.sum()
            stocks[key] = mask.sum(axis=1)
    for c in fields.index[fields.unequal.gt(0)]:
        rows = bad.index[bad[c]]
        pd.DataFrame(
            {
                "mode": mode,
                "symbol": rows,
                "field": c,
                "actual": actual.loc[rows, c],
                "wind": wind.loc[rows, c],
                "one_sided_null": nulls.loc[rows, c],
                "signed_zero": signed.loc[rows, c],
            }
        ).to_csv(
            detail,
            sep="\t",
            header=False,
            index=False,
            float_format="%.17g",
            na_rep="NA",
        )
    return fields, stocks, bad


def _report(out, summary, targets, records, gaps, metrics, diagnostic):
    fields, stocks = [], []
    baseline = None
    with (out / "details.tsv").open("w", encoding="utf-8", newline="") as stream:
        stream.write("\t".join(DETAILS) + "\n")
        for mode in ["tdx", "diagnostic"] if diagnostic else ["tdx"]:
            f, s, bad = _compare(records, targets, mode, stream, baseline)
            if mode == "tdx":
                baseline = bad
            summary[mode] = {"compared": 0, "complete": False}
            if f is None:
                continue
            summary[mode] = {
                "compared": len(s),
                "complete": len(s) == len(targets),
                "values": len(s) * len(FIELDS),
                "exact_fields": int((f.unequal.eq(0) & ~f.dtype_diff).sum()),
                **{
                    key: int(f[key].sum())
                    for key in (
                        "unequal",
                        "one_sided_null",
                        "signed_zero_diff",
                        "dtype_diff",
                        "fixed",
                        "introduced",
                    )
                    if key in f
                },
            }
            fields.append(f)
            stocks.append(s.join(pd.DataFrame.from_dict(metrics, orient="index")))
    pd.DataFrame(gaps, columns=["symbol", "source", "issue"]).to_csv(
        out / "gaps.tsv", sep="\t", index=False
    )
    for name, tables, key in [
        ("fields", fields, "field"),
        ("stocks", stocks, "symbol"),
    ]:
        data = (
            pd.concat(tables) if tables else pd.DataFrame(columns=["mode", "unequal"])
        )
        data.to_csv(out / f"{name}.tsv", sep="\t", index_label=key)
    summary["gaps"] = len(gaps)
    summary["gaps_by_source"] = dict(Counter(source for _, source, _ in gaps))
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=int), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, default=int), flush=True)


def _threads():
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--date", required=True)
    ap.add_argument("--universe", type=Path)
    ap.add_argument(
        "--tdx-root", "--raw-root", type=Path, default=ROOT / "data" / "ashare_l2_raw"
    )
    ap.add_argument("--wind-root", "--wind-dir", required=True)
    ap.add_argument("--output-dir", "--report-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument(
        "--event-check",
        action="store_true",
        help="Also compare normalized trade and order fields in feed order",
    )
    ap.add_argument(
        "--diagnostic",
        action="store_true",
        help="Also test Wind times on a separate static TDX view",
    )
    sample = ap.add_mutually_exclusive_group()
    sample.add_argument("--symbols")
    sample.add_argument("--symbols-file", type=Path)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)
    day = args.date
    if not args.wind_root.strip():
        ap.error("Specify a Wind root containing the same-day symbol folders")
    if len(FIELDS) != 211 or len(set(FIELDS)) != 211:
        raise ValueError("Expected 211 distinct L2 fields")
    if not (day.isdigit() and len(day) == 8 and args.workers > 0 and args.limit >= 0):
        ap.error("Expected YYYYMMDD, positive workers and nonnegative limit")
    path = args.universe or ROOT / "data" / "l2_compare" / day / "universe.csv"
    active, digest = _universe(path, day)
    targets = active
    if args.symbols_file is not None:
        targets = args.symbols_file.read_text(encoding="utf-8-sig").split()
    elif args.symbols is not None:
        targets = [s.strip() for s in args.symbols.split(",")]
    if not targets or len(set(targets)) != len(targets) or set(targets) - set(active):
        ap.error("Expected unique active factor pool symbols")
    if args.limit:
        targets = targets[: args.limit]
    raw, wind = args.tdx_root.resolve(), Path(args.wind_root).resolve()
    out = args.output_dir.resolve() / f"{day}_{datetime.now():%H%M%S_%f}"
    _check_shadow(out)
    if out.is_relative_to(raw) or out.is_relative_to(wind):
        ap.error("Use a report directory outside input roots")
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    print(out, "active", len(active), "requested", len(targets), flush=True)
    summary = {
        "date": day,
        "active": len(active),
        "requested": len(targets),
        "full_pool": len(targets) == len(active),
        "universe_sha256": digest,
        "target": "wind_raw_replay",
        "event_check": args.event_check,
        "power_runtime": POWER_RUNTIME,
    }
    gaps, records, metrics = [], {}, {}
    tdx = raw / f"dt={day}"
    for symbol in active:
        for kind in ("img", "tck"):
            p = tdx / kind / f"{symbol}.bin.gz"
            if not p.is_file() or not p.stat().st_size:
                gaps.append((symbol, "tdx", f"Missing or empty {kind}"))
    ready = []
    for symbol in targets:
        missing = []
        for name in WIND:
            p = wind / symbol / name
            if not p.is_file() or not p.stat().st_size:
                missing.append(name)
        if missing:
            gaps.append((symbol, "wind", "Missing or empty " + ", ".join(missing)))
        else:
            ready.append(symbol)
    if ready and not any(source == "tdx" for _, source, _ in gaps):
        try:
            clocks, proposals, plan = _plan(raw, day, active, args.workers)
            summary["plan"] = plan
        except Exception as exc:
            gaps.append(("*", "tdx", f"{type(exc).__name__}: {exc}"))
        else:
            tasks = [
                (
                    raw,
                    day,
                    s,
                    clocks.get(s),
                    proposals.get(s),
                    wind / s,
                    args.diagnostic,
                )
                for s in ready
            ]

            def collect(results):
                for i, (symbol, rows, issues, info) in enumerate(results, 1):
                    records[symbol] = rows
                    metrics[symbol] = info
                    gaps.extend(issues)
                    if i % 100 == 0:
                        print(i, "/", len(tasks), "gaps", len(gaps), flush=True)

            worker = partial(_one, event_check=args.event_check)
            if args.workers == 1:
                collect(map(worker, tasks))
            else:
                with ProcessPoolExecutor(args.workers, initializer=_threads) as pool:
                    collect(pool.map(worker, tasks, chunksize=2))
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Universe changed during replay")
    summary["seconds"] = round(time.monotonic() - start, 2)
    _report(out, summary, targets, records, gaps, metrics, args.diagnostic)
    return 1 if gaps else 0


if __name__ == "__main__":
    raise SystemExit(main())
