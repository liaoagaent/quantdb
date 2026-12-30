"""Loaders for Wind/baidudesk raw L2 CSV exports (`行情.csv`, `逐笔成交.csv`, `逐笔委托.csv`).

Ported from the original QuantMind L2 archive scripts (`hf_common.py`) without the
7z extraction helpers.  The directory layout is `<root>/<symbol>/{行情,逐笔成交,逐笔委托}.csv`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SNAP_COLS = [
    "wind_code", "exchange_code", "trade_date", "time",
    "price", "volume", "amount", "deal_count", "iopv",
    "trade_flag", "bs_flag", "cum_volume", "cum_amount",
    "high", "low", "open", "pre_close",
] + [f"ask_price{i}" for i in range(1, 11)] \
  + [f"ask_vol{i}" for i in range(1, 11)] \
  + [f"bid_price{i}" for i in range(1, 11)] \
  + [f"bid_vol{i}" for i in range(1, 11)] \
  + ["wavg_ask", "wavg_bid", "total_ask_vol", "total_bid_vol",
     "unweighted_index", "total_var", "up_cnt", "down_cnt", "flat_cnt"]

DEAL_COLS = [
    "wind_code", "exchange_code", "trade_date", "time",
    "deal_id", "deal_code", "order_code", "bs_flag",
    "price", "volume", "ask_seq", "bid_seq",
]

ORDER_COLS = [
    "wind_code", "exchange_code", "trade_date", "time",
    "order_id", "exch_order_id", "order_type", "order_code",
    "price", "volume",
]

SNAP_PRICE_COLS = ["price", "high", "low", "open", "pre_close", "wavg_ask", "wavg_bid"] \
    + [f"ask_price{i}" for i in range(1, 11)] + [f"bid_price{i}" for i in range(1, 11)]


def _read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, encoding="gbk", engine="pyarrow")
    except Exception:
        for enc in ("gb18030", "utf-8"):
            try:
                return pd.read_csv(path, encoding=enc, engine="pyarrow")
            except Exception:
                continue
    # fallback to C engine if pyarrow unavailable/failed
    for enc in ("gbk", "gb18030", "utf-8"):
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False)
        except Exception:
            continue
    return pd.DataFrame()


def _parse_time(time_series) -> pd.Series:
    t = pd.to_numeric(time_series, errors="coerce")
    ms = t % 1000
    t = (t // 1000).astype("int64")
    ss = t % 100
    t = t // 100
    mm = t % 100
    hh = t // 100
    return hh * 3600 + mm * 60 + ss + ms / 1000.0


def load_snapshot(
    stock_dir: str | Path, *, deal=None, auction_gap_ms=None, wind_gap_minute=None
) -> pd.DataFrame:
    p = Path(stock_dir) / "行情.csv"
    if not p.exists():
        return pd.DataFrame()
    df = _read_csv(p)
    if df.empty:
        return pd.DataFrame()
    n_cols = min(len(df.columns), len(SNAP_COLS))
    df = df.iloc[:, :n_cols].copy()
    df.columns = SNAP_COLS[:n_cols]
    for c in SNAP_COLS:
        if c in ("trade_flag", "bs_flag") and c in df.columns:
            df[c] = df[c].astype(str)
    for c in SNAP_PRICE_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce") / 10000.0
    df["seconds"] = _parse_time(df["time"])
    df["time"] = pd.to_numeric(df["time"], errors="coerce")
    # Newer Wind exports already include the official midday heartbeat rows
    # and stop at the official after-hours cutoff.  Rebuilding their rows
    # with the compressed-.img clock heuristic changes the row set on a few
    # stocks (extra/missing midday rows).  Older exports lack midday rows and
    # run past 15:01:30, so they still need the legacy enrichment path.
    sec = df["seconds"]
    has_lunch = bool(((sec > 41403) & (sec < 46800)).any())
    within_close = float(sec.max()) <= 54090.0 if len(sec) else False
    if has_lunch or within_close:
        return df.sort_values("seconds", kind="stable").reset_index(drop=True)
    return _enrich_snapshot(
        df, stock_dir, deal=deal, auction_gap_ms=auction_gap_ms,
        wind_gap_minute=wind_gap_minute,
    )


def _enrich_snapshot(
    df: pd.DataFrame, stock_dir: str | Path, *, deal=None, auction_gap_ms=None,
    wind_gap_minute=None,
) -> pd.DataFrame:
    from .book_replay import clock_offset
    from .snapshot_clock import prepare_snapshot_frame

    offset = None
    if deal is not None and not deal.empty and "cum_volume" in df:
        trades = deal.sort_values("seconds", kind="stable")
        offset = clock_offset(
            np.rint(trades.seconds.to_numpy() * 1000).astype(np.int64),
            trades.volume.to_numpy(dtype=np.int64).cumsum(),
            np.rint(df.seconds.to_numpy() * 1000).astype(np.int64),
            df.cum_volume.to_numpy(dtype=np.int64),
        )
    return prepare_snapshot_frame(
        df, Path(stock_dir).name, compressed=False, offset_ms=offset,
        auction_gap_ms=auction_gap_ms,
        wind_gap_minute=wind_gap_minute,
    )


def load_deal(stock_dir: str | Path) -> pd.DataFrame:
    p = Path(stock_dir) / "逐笔成交.csv"
    if not p.exists():
        return pd.DataFrame()
    df = _read_csv(p)
    if df.empty:
        return pd.DataFrame()
    n_cols = min(len(df.columns), len(DEAL_COLS))
    df = df.iloc[:, :n_cols].copy()
    df.columns = DEAL_COLS[:n_cols]
    for c in ("price", "volume", "ask_seq", "bid_seq", "deal_id", "deal_code", "order_code"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    # SZ `逐笔成交.csv` interleaves cancel records (成交代码=C, price=0); only keep real prints.
    df = df[df["price"].fillna(0) > 0].copy()
    bs = df["bs_flag"].astype(str).str.strip().str.upper()
    side_bs = bs.map({"B": 0, "S": 1})
    side_seq = (df["bid_seq"] > df["ask_seq"]).map({True: 0, False: 1})
    df["side"] = side_bs.where(side_bs.notna(), side_seq)
    df = df.dropna(subset=["side"]).copy()
    df["side"] = df["side"].astype(int)
    df["price"] = df["price"] / 10000.0
    df["volume"] = df["volume"].astype(float)
    df["amount"] = df["price"] * df["volume"]
    df["seconds"] = _parse_time(df["time"])
    return df


def load_order(stock_dir: str | Path) -> pd.DataFrame:
    p = Path(stock_dir) / "逐笔委托.csv"
    if not p.exists():
        return pd.DataFrame()
    df = _read_csv(p)
    if df.empty:
        return pd.DataFrame()
    n_cols = min(len(df.columns), len(ORDER_COLS))
    df = df.iloc[:, :n_cols].copy()
    df.columns = ORDER_COLS[:n_cols]
    ot = df["order_type"].astype(str).str.strip().str.upper()
    oc = df["order_code"].astype(str).str.strip().str.upper()
    # SH uses A(new)/D(cancel); SZ uses 0(new)/1(cancel)/U(other, kept as U).
    ot_norm = ot.replace({"0": "A", "1": "D"})
    df["order_type"] = ot_norm.where(ot_norm.isin(["A", "D", "U"]), None)
    df["order_code"] = oc.where(oc.isin(["B", "S"]), None)
    df = df.dropna(subset=["order_type", "order_code"]).copy()
    df["price"] = pd.to_numeric(df["price"], errors="coerce") / 10000.0
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
    df["seconds"] = _parse_time(df["time"])
    return df


__all__ = ["load_snapshot", "load_deal", "load_order", "SNAP_COLS", "DEAL_COLS", "ORDER_COLS"]
