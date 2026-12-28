#!/usr/bin/env python3
"""Build `6_ml_datasets/l1_l2_factors` (329 columns) from L1 + Rust-collected L2.

Example:
  python tools/ashare_daily/build_l2_daily.py --date 20261218 \
      --symbols 600519.SH,000001.SZ --output-dir temp/l1_l2_20261218
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ashare_daily import l1, l2  # noqa: E402
from ashare_daily.common import atomic_write_parquet, data_dir, partition_path  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ashare_daily.l2_build")

L1_L2_COLUMNS = [c for c in l1.L1_COLUMNS if c != "time"] + list(l2.L2_COLUMNS)


def _worker(task) -> tuple[str, dict | None, str | None]:
    symbol, l1_row, raw_root_s, date_str, columns, gap = task
    try:
        tck, img = l2.load_raw_for_symbol(Path(raw_root_s), date_str, symbol)
        out = {c: l1_row.get(c) for c in columns if c not in l2.L2_COLUMNS}
        out.update(l2.compute_l2_factors(tck, img, symbol=symbol, auction_gap_ms=gap))
        return symbol, out, None
    except Exception as exc:  # noqa: BLE001
        return symbol, None, f"{type(exc).__name__}: {exc}"


def build_l2_daily(
    date_str: str,
    *,
    root: Path | None = None,
    raw_root: Path | None = None,
    symbols: list[str] | None = None,
    output_dir: Path | None = None,
    workers: int = 8,
    limit: int = 0,
    auction_gap_ms: tuple[int, int] | None = None,
) -> dict:
    if auction_gap_ms is not None:
        start, end = auction_gap_ms
        if not 0 <= start < end <= 60000:
            raise ValueError("Expected 0 <= START < END <= 60000 ms")
    date_str = str(date_str).replace("-", "")[:8]
    root = Path(root) if root else data_dir()
    raw_root = Path(raw_root) if raw_root else root.parent / "ashare_l2_raw"
    t0 = time.time()
    l1_path = partition_path(root, "6_ml_datasets/l1_factors", date_str)
    if not l1_path.is_file():
        raise FileNotFoundError(f"missing l1_factors partition: {l1_path}")
    l1df = pd.read_parquet(l1_path)
    l1df["symbol"] = l1df["symbol"].astype(str)
    raw_dt = raw_root / f"dt={date_str}"
    if symbols:
        requested = [s.strip() for s in symbols if s.strip()]
    else:
        l1_symbols = set(l1df["symbol"].tolist())
        requested = sorted(
            p.name[:-len(".bin.gz")] for p in (raw_dt / "tck").glob("*.bin.gz")
            if p.name[:-len(".bin.gz")] in l1_symbols
        ) if (raw_dt / "tck").is_dir() else []
        if not requested:
            requested = l1df["symbol"].tolist()
    if limit and limit > 0:
        requested = requested[:limit]
    l1_record = {r["symbol"]: r for r in l1df.to_dict(orient="records")}
    valid_syms = [s for s in requested if s in l1_record and (raw_dt / "tck" / f"{s}.bin.gz").is_file()
                  and (raw_dt / "img" / f"{s}.bin.gz").is_file()]
    missing_raw = [s for s in requested if s not in valid_syms]
    rows: dict[str, dict] = {}
    errors: dict[str, str] = {}
    tasks = [
        (s, l1_record[s], str(raw_root), date_str, L1_L2_COLUMNS, auction_gap_ms)
        for s in valid_syms
    ]
    if workers <= 1:
        for t in tasks:
            sym, row, err = _worker(t)
            if row is not None:
                rows[sym] = row
            else:
                errors[sym] = err or "unknown"
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_worker, t): t[0] for t in tasks}
            done = 0
            for fut in as_completed(futs):
                sym, row, err = fut.result()
                if row is not None:
                    rows[sym] = row
                else:
                    errors[sym] = err or "unknown"
                done += 1
                if done % 200 == 0:
                    log.info("l2 factors %d/%d (%d ok, %d err)", done, len(tasks), len(rows), len(errors))
    ordered = [rows[s] for s in valid_syms if s in rows]
    df = pd.DataFrame(ordered, columns=L1_L2_COLUMNS)
    if not df.empty:
        l2.align_count_types(df)
        df["symbol"] = df["symbol"].astype(str)
        df["date"] = pd.to_datetime(date_str)
        df = df.sort_values("symbol").reset_index(drop=True)
    out_path = (Path(output_dir) / f"dt={date_str}" / "data.parquet") if output_dir else partition_path(root, "6_ml_datasets/l1_l2_factors", date_str)
    if not df.empty:
        atomic_write_parquet(df, out_path)
    report = {
        "date": date_str,
        "auction_gap_ms": auction_gap_ms,
        "rows": len(df),
        "columns": len(df.columns),
        "requested": len(requested),
        "skipped_no_raw": len(missing_raw),
        "errors": len(errors),
        "error_sample": dict(list(errors.items())[:10]),
        "output": str(out_path),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Build l1_l2_factors for a date")
    ap.add_argument("--date", required=True)
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--raw-root", default="")
    ap.add_argument("--symbols", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--output-dir", default="")
    ap.add_argument("--audit-dir", default="")
    ap.add_argument("--auction-gap-ms", nargs=2, type=int, metavar=("START", "END"))
    args = ap.parse_args()
    root = Path(args.data_dir) if args.data_dir else None
    raw_root = Path(args.raw_root) if args.raw_root else None
    out_dir = Path(args.output_dir) if args.output_dir else None
    syms = [s.strip() for s in args.symbols.split(",") if s.strip()] if args.symbols else None
    rep = build_l2_daily(args.date, root=root, raw_root=raw_root, symbols=syms,
                         output_dir=out_dir, workers=args.workers, limit=args.limit,
                         auction_gap_ms=tuple(args.auction_gap_ms) if args.auction_gap_ms else None)
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    if args.audit_dir:
        ad = Path(args.audit_dir)
        ad.mkdir(parents=True, exist_ok=True)
        (ad / f"l2_dt={rep['date']}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
