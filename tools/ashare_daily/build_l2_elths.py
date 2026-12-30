#!/usr/bin/env python3
"""Fast L2 path: .img day row set + elths history_depth10 exact-share book overlay.

Deal/order stream and base 3s .img snapshots come from the Rust-collected
`.tck/.img`; elths provides exact-share 10-level book quantities overlaid on
matching timestamps (fixes TDX .img lot rounding while keeping .img's richer
closing-auction depth coverage).  Official midday/15:01:30 row-set rules are
then applied. Empty elths results retain the recovered .img quantities.

Example:
  python tools/ashare_daily/build_l2_elths.py --date 20261218 --workers 8 \
      --output-dir temp/shadow_elths_20261218
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOL_DIR = Path(__file__).resolve().parent
ELTHS_SRC = os.getenv("ELTHS_SRC", str(Path("D:/gitProject/elths/src")))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ashare_daily.l2_elths")


def _overlay_elths_on_img(
    im: pd.DataFrame, rows: list, *, symbol=None, date=None, source=None, stats=None,
) -> pd.DataFrame:
    """Only fill unprotected quantities on matching dated, numbered price levels."""
    from collections import Counter
    from datetime import datetime, timedelta, timezone

    from backend.shared.stock_utils import StockCodeUtil

    counts = Counter(raw_rows=len(rows), tdx_rows=len(im), matched_rows=0,
                     covered_levels=0, changed_levels=0, price_conflicts=0,
                     protected_levels=0, quantity_conflicts=0)
    code, market = StockCodeUtil.split_suffix(symbol) if symbol else (None, None)
    day = str(date or "").replace("-", "")
    shanghai = timezone(timedelta(hours=8))
    by_time = {}
    for row in rows:
        if not code or market not in {"SH", "SZ", "BJ"} or getattr(row, "code", None) != code:
            counts["wrong_code"] += 1
            continue
        ts = getattr(row, "timestamp", None)
        if type(ts) is not int or not 0 < ts < 0x80000000:
            counts["invalid_time"] += 1
            continue
        moment = datetime.fromtimestamp(ts, shanghai)
        if moment.strftime("%Y%m%d") != day:
            counts["wrong_date"] += 1
            continue
        ms = (moment.hour * 3600 + moment.minute * 60 + moment.second) * 1000
        if ms > 54_090_000:
            counts["out_of_range"] += 1
            continue
        if ms in by_time:
            counts["duplicate_rows"] += 1
            by_time[ms] = None  # no inferred order among ambiguous snapshots
        else:
            by_time[ms] = row

    times = np.rint(im.seconds.to_numpy() * 1000).astype(np.int64)
    positions = {ms: i for i, ms in enumerate(times)}
    if len(positions) != len(times):
        raise ValueError("Overlay requires normalized, unique TDX timestamps")
    if source is not None and len(source) != len(im):
        raise ValueError("Misaligned TDX source masks")
    counts["unmatched_rows"] = len(by_time.keys() - positions.keys())
    for side in ("bid", "ask"):
        price_cols = [f"{side}_price{i}" for i in range(1, 11)]
        size_cols = [f"{side}_vol{i}" for i in range(1, 11)]
        flags = [f"{side}_shares_valid_{i}" for i in range(1, 11)]
        prices = im[price_cols].to_numpy()
        sizes = im[size_cols].to_numpy(copy=True)
        exact = (source[flags].to_numpy(dtype=bool)
                 if source is not None and flags[0] in source
                 else np.zeros(prices.shape, dtype=bool))
        for ms, row in by_time.items():
            if row is None or ms not in positions:
                continue
            i = positions[ms]
            if side == "bid":
                counts["matched_rows"] += 1
            levels = getattr(row, f"{side}_levels", ())
            if len(levels) != 10:
                counts["unverified_layout"] += 10
                continue
            for j, level in enumerate(levels):
                if level.level != j + 1 or not level.valid:
                    counts["invalid_or_missing"] += 1
                    continue
                if (getattr(level, "unit", None) != "shares" or type(level.shares) is not int
                        or level.shares < 0 or level.shares >= 2**53):
                    counts["unverified_quantity"] += 1
                    continue
                if not (prices[i, j] > 0 and prices[i, j] == level.price):
                    counts["price_conflicts"] += 1
                    continue
                if exact[i, j]:
                    counts["protected_levels"] += 1
                    counts["quantity_conflicts"] += int(sizes[i, j] != level.shares)
                    continue
                counts["covered_levels"] += 1
                counts["changed_levels"] += int(sizes[i, j] != level.shares)
                sizes[i, j] = level.shares
        im[size_cols] = sizes
    counts["fallback_levels"] = int((times <= 54_090_000).sum()) * 20 - counts["covered_levels"]
    counts["stock_fallback"] = int(not counts["covered_levels"])
    if stats is not None:
        stats.update(counts)
    return im


def _build_elths_frames(tck, img, rows, symbol, *, date=None, stats=None):
    from ashare_daily import l2

    def overlay(frame, source):
        return _overlay_elths_on_img(
            frame, rows, symbol=symbol, date=date or img.attrs.get("header", {}).get("date"),
            source=source, stats=stats,
        )

    return l2._build_frames(tck, img, symbol, overlay=overlay)


def _worker(task):
    symbols, date_str, raw_root_s, l1_path_s, *options = task
    detailed = bool(options and options[0])
    audits = []
    if str(TOOL_DIR) not in sys.path:
        sys.path.insert(0, str(TOOL_DIR))
    if ELTHS_SRC not in sys.path:
        sys.path.insert(0, ELTHS_SRC)
    from ashare_daily import l2

    from backend.shared.stock_utils import StockCodeUtil
    from elths import ThsClient

    l1df = pd.read_parquet(l1_path_s)
    l1df["symbol"] = l1df["symbol"].astype(str)
    if not l1df.symbol.is_unique or not l1df.date.eq(pd.Timestamp(date_str)).all():
        raise ValueError("Duplicate symbols or wrong L1 date")
    l1_map = {r["symbol"]: r for r in l1df.to_dict(orient="records")}
    date_iso = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:]}"
    raw_root = Path(raw_root_s)
    out_rows = []
    errors = []
    fallback = 0
    try:
        client = ThsClient(timeout=10)
        client.connect_cached(qr_timeout=2)
    except Exception as exc:  # pragma: no cover
        error = ([], [("__client__", f"{type(exc).__name__}: {exc}")], 0)
        return (*error, audits) if detailed else error
    try:
        for sym in symbols:
            l1_row = l1_map.get(sym)
            if l1_row is None:
                errors.append((sym, "Missing L1 row"))
                continue
            try:
                code, market = StockCodeUtil.split_suffix(sym)
                if not code or market not in {"SH", "SZ", "BJ"}:
                    raise ValueError(f"Invalid L2 symbol {sym}")
                result = client.l2.history_depth10_audit(code, date=date_iso, timeout=15)
                stats = {
                    "symbol": sym, "date": date_str, "declared": result.declared_count,
                    "decoded": len(result.decoded), "truncated": result.truncated,
                    "request": result.request, "output": len(result.snapshots),
                    "date_headers": result.statuses.count("date_header"),
                    "invalid_times": result.statuses.count("invalid_time"),
                    "source_dates": sorted({s.trade_date for s in result.snapshots}),
                    "returned_datatypes": result.returned_datatypes,
                }
                audits.append(stats)
                if result.truncated:
                    raise ValueError("Truncated 4096 response")
                tck, img = l2.load_raw_for_symbol(raw_root, date_str, sym)
                if tck.empty or img.empty:
                    raise ValueError("Empty TDX input")
                snap, deal, order = _build_elths_frames(
                    tck, img, result.snapshots, sym, date=date_str, stats=stats
                )
                fallback += stats["stock_fallback"]
                row = dict(l1_row)
                row.update(l2.compute_frames(snap, deal, order, sym))
                out_rows.append(row)
            except Exception as exc:  # noqa: BLE001
                errors.append((sym, f"{type(exc).__name__}: {str(exc)[:160]}"))
    finally:
        try:
            client.close()
        except Exception:
            pass
    result = (out_rows, errors, fallback)
    return (*result, audits) if detailed else result


def main() -> int:
    ap = argparse.ArgumentParser(description="Build l1_l2_factors using elths depth10 snapshots")
    ap.add_argument("--date", required=True)
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--raw-root", default="")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--symbols", default="")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--audit-dir", default="")
    args = ap.parse_args()
    date_str = "".join(c for c in args.date if c.isdigit())[:8]
    if str(TOOL_DIR) not in sys.path:
        sys.path.insert(0, str(TOOL_DIR))
    from ashare_daily import l1, l2
    from ashare_daily.common import atomic_write_parquet, data_dir, partition_path, shadow_partition_path

    out_path = shadow_partition_path(args.output_dir, date_str)
    root = Path(args.data_dir) if args.data_dir else data_dir()
    raw_root = Path(args.raw_root) if args.raw_root else root.parent / "ashare_l2_raw"
    l1_path = partition_path(root, "6_ml_datasets/l1_factors", date_str)
    if not l1_path.is_file():
        raise SystemExit(f"missing {l1_path}")
    l1sym = pd.read_parquet(l1_path, columns=["symbol"])["symbol"].astype(str).tolist()
    if args.symbols:
        syms = [s.strip() for s in args.symbols.split(",") if s.strip()]
    else:
        syms = [s for s in l1sym if (raw_root / f"dt={date_str}" / "tck" / f"{s}.bin.gz").is_file()]
    if args.limit > 0:
        syms = syms[: args.limit]
    expected_cols = [c for c in l1.L1_COLUMNS if c != "time"] + list(l2.L2_COLUMNS)
    workers = max(1, int(args.workers))
    # distribute symbols contiguously so each worker keeps one elths login
    n_chunks = workers
    chunks = [syms[i::n_chunks] for i in range(n_chunks)]
    # round-robin preserves symbol coverage; fine
    tasks = [(chunk, date_str, str(raw_root), str(l1_path), True) for chunk in chunks if chunk]
    t0 = time.time()
    all_rows: list[dict] = []
    all_errors: list = []
    fallback_total = 0
    done_syms = 0
    max_workers = min(len(tasks), workers)
    if max_workers <= 1:
        results = []
        for task in tasks:
            results.append(_worker(task))
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(_worker, task) for task in tasks]
            results = []
            for fut in as_completed(futs):
                res = fut.result()
                results.append(res)
                done_syms += len(res[0])
                log.info("elths worker done: rows=%d errors=%d fallback=%d elapsed=%.1fs",
                         len(res[0]), len(res[1]), res[2], time.time() - t0)
    audits = []
    for rows, errs, fb, details in results:
        audits.extend(details)
        all_rows.extend(rows)
        all_errors.extend(errs)
        fallback_total += fb
    df = pd.DataFrame(all_rows)
    if not df.empty:
        l2.align_count_types(df)
        df["symbol"] = df["symbol"].astype(str)
        df["date"] = pd.to_datetime(date_str)
        df = df.reindex(columns=expected_cols).sort_values("symbol").reset_index(drop=True)
    if not df.empty:
        df.attrs.update(source="self_built_ashare_daily", l2_source="tdx+ths")
        atomic_write_parquet(df, out_path)
    rep = {
        "date": date_str, "rows": int(len(df)), "columns": int(len(df.columns)),
        "symbols_requested": len(syms), "workers": workers,
        "errors": len(all_errors), "error_sample": all_errors[:10],
        "elths_fallback_to_img": int(fallback_total),
        "covered_levels": sum(s.get("covered_levels", 0) for s in audits),
        "price_conflicts": sum(s.get("price_conflicts", 0) for s in audits),
        "output": str(out_path),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    if args.audit_dir:
        ad = Path(args.audit_dir)
        ad.mkdir(parents=True, exist_ok=True)
        (ad / f"elths_{date_str}_coverage.json").write_text(
            json.dumps(audits, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (ad / f"elths_{date_str}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
