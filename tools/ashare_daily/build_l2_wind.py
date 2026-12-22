#!/usr/bin/env python3
"""Build l1_l2_factors (329 cols) from Wind/baidudesk raw L2 CSVs.

Source layout: <wind-root>/<symbol>/{行情.csv,逐笔成交.csv,逐笔委托.csv}
(GBK encoded; prices x10000; see ashare_daily/wind_io.py).

Example:
  python tools/ashare_daily/build_l2_wind.py --date 20261218 \
      --wind-root D:/BaiduNetdiskDownload/20261218 --workers 12 \
      --output-dir temp/shadow_wind_20261218
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOL_DIR = Path(__file__).resolve().parent
log = logging.getLogger("ashare_daily.l2_wind")


def _worker(task):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    symbols, date_str, wind_root_s, l1_path_s, l2_cols = task
    if str(TOOL_DIR) not in sys.path:
        sys.path.insert(0, str(TOOL_DIR))
    from ashare_daily import l2, wind_io
    from ashare_daily.l2_ref import hf_common

    l1df = pd.read_parquet(l1_path_s)
    l1df["symbol"] = l1df["symbol"].astype(str)
    l1_map = {r["symbol"]: r for r in l1df.to_dict(orient="records")}
    mods = l2._modules()
    flow_cols = ("flow_net_amount", "flow_buy_amount", "flow_sell_amount",
                 "flow_super_net", "flow_large_net", "flow_medium_net", "flow_small_net")
    wind_root = Path(wind_root_s)
    out_rows = []
    errors = []
    for sym in symbols:
        l1_row = l1_map.get(sym)
        folder = wind_root / sym
        if l1_row is None or not folder.is_dir():
            continue
        try:
            snap = wind_io.load_snapshot(folder)
            deal = wind_io.load_deal(folder)
            order = wind_io.load_order(folder)
            if snap.empty:
                errors.append((sym, "empty snapshot"))
                continue
            hf_common.set_context(snap=snap, deal=deal, order=order)
            f = {}
            for mod in mods:
                try:
                    r = mod.compute(sym)
                    if r:
                        f.update(r)
                except Exception:
                    continue
            for c in flow_cols:
                v = f.get(c, np.nan)
                try:
                    f[c] = float(v) / 1e4
                except Exception:
                    f[c] = np.nan
            row = {c: l1_row.get(c) for c in l1_row}
            for c in l2_cols:
                row[c] = l2._safe_float(f.get(c, np.nan))
            out_rows.append(row)
        except Exception as exc:  # noqa: BLE001
            errors.append((sym, f"{type(exc).__name__}: {str(exc)[:160]}"))
    return out_rows, errors


def main() -> int:
    ap = argparse.ArgumentParser(description="Build l1_l2_factors from Wind raw L2 CSVs")
    ap.add_argument("--date", required=True)
    ap.add_argument("--wind-root", required=True)
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--symbols", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--output-dir", default="")
    ap.add_argument("--audit-dir", default="")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    date_str = "".join(c for c in args.date if c.isdigit())[:8]
    if str(TOOL_DIR) not in sys.path:
        sys.path.insert(0, str(TOOL_DIR))
    from ashare_daily import l1, l2
    from ashare_daily.common import atomic_write_parquet, data_dir, partition_path

    root = Path(args.data_dir) if args.data_dir else data_dir()
    l1_path = partition_path(root, "6_ml_datasets/l1_factors", date_str)
    if not l1_path.is_file():
        raise SystemExit(f"missing {l1_path}")
    wind_root = Path(args.wind_root)
    if args.symbols:
        syms = [s.strip() for s in args.symbols.split(",") if s.strip()]
    else:
        l1sym = pd.read_parquet(l1_path, columns=["symbol"])["symbol"].astype(str).tolist()
        syms = [s for s in l1sym if (wind_root / s).is_dir()]
    if args.limit > 0:
        syms = syms[: args.limit]
    expected_cols = [c for c in l1.L1_COLUMNS if c != "time"] + list(l2.L2_COLUMNS)
    workers = max(1, int(args.workers))
    chunks = [syms[i::workers] for i in range(workers)]
    tasks = [(chunk, date_str, str(wind_root), str(l1_path), list(l2.L2_COLUMNS)) for chunk in chunks if chunk]
    t0 = time.time()
    all_rows = []
    all_errors = []
    if len(tasks) <= 1:
        results = [_worker(t) for t in tasks]
    else:
        results = []
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
            futs = [ex.submit(_worker, t) for t in tasks]
            for fut in as_completed(futs):
                res = fut.result()
                results.append(res)
                log.info("worker done rows=%d errors=%d elapsed=%.1fs", len(res[0]), len(res[1]), time.time() - t0)
    for rows, errors in results:
        all_rows.extend(rows)
        all_errors.extend(errors)
    df = pd.DataFrame(all_rows)
    if not df.empty:
        df["symbol"] = df["symbol"].astype(str)
        df["date"] = pd.to_datetime(date_str)
        df = df.reindex(columns=expected_cols).sort_values("symbol").reset_index(drop=True)
    out_path = (Path(args.output_dir) / f"dt={date_str}" / "data.parquet") if args.output_dir else partition_path(
        root, "6_ml_datasets/l1_l2_factors", date_str
    )
    if not df.empty:
        atomic_write_parquet(df, out_path)
    rep = {
        "date": date_str, "wind_root": str(wind_root), "rows": int(len(df)),
        "columns": int(len(df.columns)), "symbols_requested": len(syms),
        "workers": workers, "errors": len(all_errors), "error_sample": all_errors[:10],
        "output": str(out_path), "elapsed_seconds": round(time.time() - t0, 1),
    }
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    if args.audit_dir:
        ad = Path(args.audit_dir)
        ad.mkdir(parents=True, exist_ok=True)
        (ad / f"wind_{date_str}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
