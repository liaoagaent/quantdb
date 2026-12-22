#!/usr/bin/env python3
"""Fast L2 path: .img day row set + elths history_depth10 exact-share book overlay.

Deal/order stream and base 3s .img snapshots come from the Rust-collected
`.tck/.img`; elths provides exact-share 10-level book quantities overlaid on
matching timestamps (fixes TDX .img lot rounding while keeping .img's richer
closing-auction depth coverage).  Official midday/15:01:30 row-set rules are
then applied.  Falls back to .img-only or elths-only if one source is missing.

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


def _parse_hms(s: str) -> float:
    h, m, sec = str(s).split(":")
    return int(h) * 3600 + int(m) * 60 + float(sec)


def _elths_rows_frame(rows: list) -> pd.DataFrame:
    """Convert elths history_depth10 rows to a Wind-like 10-level snapshot frame."""
    def _time_of(r):
        return r["time"] if isinstance(r, dict) else r.time

    def _price_of(r):
        return r["price"] if isinstance(r, dict) else r.price

    def _bids_of(r):
        return r["bids"] if isinstance(r, dict) else r.book.bids

    def _asks_of(r):
        return r["asks"] if isinstance(r, dict) else r.book.asks

    n = len(rows)
    t = np.array([_parse_hms(_time_of(r)) for r in rows], dtype=float)
    bp = np.zeros((n, 10), dtype=float)
    bv = np.zeros((n, 10), dtype=float)
    ap = np.zeros((n, 10), dtype=float)
    av = np.zeros((n, 10), dtype=float)
    ep = np.array([_price_of(r) for r in rows], dtype=float)
    for i, r in enumerate(rows):
        for j, item in enumerate(_bids_of(r)[:10]):
            bp[i, j] = float(item[0])
            bv[i, j] = float(item[1])
        for j, item in enumerate(_asks_of(r)[:10]):
            ap[i, j] = float(item[0])
            av[i, j] = float(item[1])
    df = pd.DataFrame({"seconds": t, "elt_price": ep})
    for j in range(10):
        df[f"bid_price{j + 1}"] = bp[:, j]
        df[f"ask_price{j + 1}"] = ap[:, j]
        df[f"bid_vol{j + 1}"] = bv[:, j]
        df[f"ask_vol{j + 1}"] = av[:, j]
    return df.sort_values("seconds", kind="mergesort").drop_duplicates("seconds", keep="last").reset_index(drop=True)


def _img_rows_frame(img: pd.DataFrame, l2_mod) -> pd.DataFrame:
    """Build the raw .img snapshot frame (before official row-set enrichment)."""
    snap = pd.DataFrame({
        "seconds": l2_mod._time_sec(img["time_ms"].to_numpy()),
        "price_img": img["last"].to_numpy(dtype=float),
        "pre_close": img["pre_close"].to_numpy(dtype=float),
        "open": img["open"].to_numpy(dtype=float),
        "high": img["high"].to_numpy(dtype=float),
        "low": img["low"].to_numpy(dtype=float),
        "cum_volume": img["total_volume_shares"].to_numpy(dtype=float),
    })
    for i in range(1, 11):
        snap[f"ask_price{i}"] = img[f"ask_px_{i}"].to_numpy(dtype=float)
        snap[f"bid_price{i}"] = img[f"bid_px_{i}"].to_numpy(dtype=float)
        snap[f"ask_vol{i}"] = img[f"ask_vol_{i}"].to_numpy(dtype=float) * 100.0
        snap[f"bid_vol{i}"] = img[f"bid_vol_{i}"].to_numpy(dtype=float) * 100.0
    return snap.sort_values("seconds", kind="mergesort").drop_duplicates("seconds", keep="last").reset_index(drop=True)


def _overlay_elths_on_img(img: pd.DataFrame, rows: list, symbol: str, l2_mod) -> pd.DataFrame:
    """Fast hybrid: keep .img row set (closest to official timestamps) and overlay
    exact-share elths book levels on matching timestamps.

    elths carries fractional shares which TDX .img rounds to lots; .img in turn
    has better coverage in closing call-auction deep levels.  Overlay combines
    both and then applies the official midday/after-hours row-set rules.
    """
    im = _img_rows_frame(img, l2_mod)
    el = _elths_rows_frame(rows)
    if im.empty:
        return pd.DataFrame()
    elj = im[["seconds"]].join(el.set_index("seconds"), on="seconds")
    has_el = elj["elt_price"].notna().to_numpy()
    for side in ("bid", "ask"):
        for j in range(1, 11):
            pcol = f"{side}_price{j}"
            vcol = f"{side}_vol{j}"
            mask = has_el & (elj[pcol].to_numpy() > 0)
            im[pcol] = np.where(mask, elj[pcol].to_numpy(), im[pcol].to_numpy())
            im[vcol] = np.where(mask, elj[vcol].to_numpy(), im[vcol].to_numpy())
    im["price"] = np.where(
        has_el & (elj["elt_price"].to_numpy() > 0),
        elj["elt_price"].to_numpy(),
        im["price_img"].to_numpy(),
    )
    df = l2_mod.prepare_snapshot_frame(im, symbol)
    df = df[(df["seconds"] >= 33300.0) & (df["bid_price1"] > 0)].copy()
    if df.empty:
        return df
    df["pre_close"] = df["pre_close"].ffill().fillna(float(img["pre_close"].iloc[0]) if len(img) else 0.0)
    df["cum_volume"] = df["cum_volume"].ffill().fillna(0.0)
    df["volume"] = df["cum_volume"].diff().fillna(df["cum_volume"].iloc[0] if len(df) else 0.0).clip(lower=0.0)
    return df.reset_index(drop=True)


def _elths_only_snapshot(rows: list, img: pd.DataFrame, symbol: str, l2_mod) -> pd.DataFrame:
    """Fallback when .img is unavailable: elths snapshot + official row-set enrichment."""
    df = _elths_rows_frame(rows)
    if df.empty:
        return df
    df = l2_mod.prepare_snapshot_frame(df, symbol)
    df = df[(df["seconds"] >= 33300.0) & (df["bid_price1"] > 0)].copy()
    df["price"] = pd.to_numeric(df.get("elt_price"), errors="coerce").fillna(0.0)
    im = pd.DataFrame({
        "seconds": l2_mod._time_sec(img["time_ms"].to_numpy()) if len(img) else np.array([], dtype=float),
        "price_img": img["last"].to_numpy(dtype=float) if len(img) else np.array([], dtype=float),
        "pre_close": img["pre_close"].to_numpy(dtype=float) if len(img) else np.array([], dtype=float),
        "cum_volume": img["total_volume_shares"].to_numpy(dtype=float) if len(img) else np.array([], dtype=float),
    }).sort_values("seconds", kind="mergesort")
    if len(im):
        im = im.drop_duplicates("seconds", keep="last")
        df = pd.merge_asof(
            df.sort_values("seconds"), im, on="seconds", direction="backward"
        )
        df["pre_close"] = df["pre_close"].ffill().fillna(float(img["pre_close"].iloc[0]) if len(img) else 0.0)
        df["cum_volume"] = df["cum_volume"].fillna(0.0)
        df["volume"] = df["cum_volume"].diff().fillna(df["cum_volume"].iloc[0] if len(df) else 0.0).clip(lower=0.0)
    else:
        df["pre_close"] = 0.0
        df["cum_volume"] = 0.0
        df["volume"] = 0.0
    return df.reset_index(drop=True)


def _build_elths_frames(tck: pd.DataFrame, img: pd.DataFrame, rows: list, symbol: str):
    """Return (snap, deal, order): .img deal/order + hybrid elths/.img snapshots."""
    if str(TOOL_DIR) not in sys.path:
        sys.path.insert(0, str(TOOL_DIR))
    from ashare_daily import l2

    _, deal, order = l2._build_frames(tck, img, symbol)
    if not rows:
        snap, _, _ = l2._build_frames(tck, img, symbol)
        return snap, deal, order
    snap = _overlay_elths_on_img(img, rows, symbol, l2)
    if snap.empty:
        snap = _elths_only_snapshot(rows, img, symbol, l2)
    if snap.empty:
        snap, _, _ = l2._build_frames(tck, img, symbol)
    return snap, deal, order


def _worker(task):
    symbols, date_str, raw_root_s, l1_path_s, l2_cols = task
    if str(TOOL_DIR) not in sys.path:
        sys.path.insert(0, str(TOOL_DIR))
    if ELTHS_SRC not in sys.path:
        sys.path.insert(0, ELTHS_SRC)
    from ashare_daily import l2
    from ashare_daily.l2_ref import hf_common
    from elths import ThsClient

    l1df = pd.read_parquet(l1_path_s)
    l1df["symbol"] = l1df["symbol"].astype(str)
    l1_map = {r["symbol"]: r for r in l1df.to_dict(orient="records")}
    mods = l2._modules()
    flow_cols = ("flow_net_amount", "flow_buy_amount", "flow_sell_amount",
                 "flow_super_net", "flow_large_net", "flow_medium_net", "flow_small_net")
    date_iso = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:]}"
    raw_root = Path(raw_root_s)
    out_rows = []
    errors = []
    fallback = 0
    out_cols = [c for c in l1df.columns if c != "time"] + [c for c in l2_cols if c not in l1df.columns]
    # ensure exact final column order is handled by parent; dict keys are enough
    try:
        client = ThsClient(timeout=10)
        client.connect_cached(qr_timeout=2)
    except Exception as exc:  # pragma: no cover
        return [], [("__client__", f"{type(exc).__name__}: {exc}")], 0
    try:
        for sym in symbols:
            l1_row = l1_map.get(sym)
            if l1_row is None:
                continue
            try:
                code = sym.split(".")[0]
                erows = client.l2.history_depth10(code, date=date_iso, timeout=15)
                tck, img = l2.load_raw_for_symbol(raw_root, date_str, sym)
                if erows:
                    snap, deal, order = _build_elths_frames(tck, img, erows, sym)
                else:
                    snap, deal, order = l2._build_frames(tck, img, sym)
                    fallback += 1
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
    finally:
        try:
            client.close()
        except Exception:
            pass
    return out_rows, errors, fallback


def main() -> int:
    ap = argparse.ArgumentParser(description="Build l1_l2_factors using elths depth10 snapshots")
    ap.add_argument("--date", required=True)
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--raw-root", default="")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--symbols", default="")
    ap.add_argument("--output-dir", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--audit-dir", default="")
    args = ap.parse_args()
    date_str = "".join(c for c in args.date if c.isdigit())[:8]
    if str(TOOL_DIR) not in sys.path:
        sys.path.insert(0, str(TOOL_DIR))
    from ashare_daily import l1, l2
    from ashare_daily.common import atomic_write_parquet, data_dir, partition_path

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
    tasks = [(chunk, date_str, str(raw_root), str(l1_path), list(l2.L2_COLUMNS)) for chunk in chunks if chunk]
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
    for rows, errs, fb in results:
        all_rows.extend(rows)
        all_errors.extend(errs)
        fallback_total += fb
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
        "date": date_str, "rows": int(len(df)), "columns": int(len(df.columns)),
        "symbols_requested": len(syms), "workers": workers,
        "errors": len(all_errors), "error_sample": all_errors[:10],
        "elths_fallback_to_img": int(fallback_total),
        "output": str(out_path),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    if args.audit_dir:
        ad = Path(args.audit_dir)
        ad.mkdir(parents=True, exist_ok=True)
        (ad / f"elths_{date_str}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
