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


def load_snapshot(stock_dir: str | Path) -> pd.DataFrame:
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
    # Reconstruct the midday row set on the raw stream first (a halted/one-sided
    # stock carries forward an ask=0/bid>0 row, which is then excluded below).
    df = _enrich_snapshot(df, stock_dir)
    # Drop rows without a bid (limit-up / empty book, e.g. 002506.SZ).  Rows
    # with bid>0 and ask==0 are kept: L2 modules filter ask_price1>0 where
    # needed, while volume-based segment factors see the same rows as official.
    df = df[df["bid_price1"] > 0].copy()
    return df


def _seconds_to_hhmmssmmm(sec: int) -> int:
    sec = int(round(sec))
    hh = sec // 3600
    mm = (sec % 3600) // 60
    ss = sec % 60
    if hh >= 24:
        hh -= 24
    return hh * 10_000_000 + mm * 100_000 + ss * 1_000


def _enrich_snapshot(df: pd.DataFrame, stock_dir: str | Path) -> pd.DataFrame:
    """Reconstruct the official baidudesk/Wind snapshot row set.

    The official snapshot parquet truncates at 15:01:30 and fills the lunch
    break by carrying forward the last morning quote at exchange cadence:
    SH every 30s 11:30:00..12:59:30 (180 rows), SZ every 60s
    11:31:00..12:59:00 (89 rows).  Adding those rows makes snapshot-derived
    factors line up with the official QuantDB dataset.
    """
    if df.empty:
        return df
    # Official snapshot source stops at 15:01:30 (1.5 minutes after close):
    # keep the closing-auction print and the first few 30s/60s after-hours rows.
    df = df[df["seconds"] <= 54090.0].copy()
    if df.empty:
        return df
    code = str(stock_dir).replace("\\", "/").rstrip("/").split("/")[-1].upper()
    secs = df["seconds"].astype(float)
    am = df[secs < 43200.0]
    if not am.empty:
        last = am.iloc[-1]
        # Official midday carry-forward cadence: SH every 30s 11:30:00..12:59:30
        # (180 rows), SZ every 60s 11:31:00..12:59:00 (89 rows).  SH rows are
        # concatenated even when a raw 11:30:00 timestamp already exists.
        if code.endswith(".SH"):
            marks = list(range(41400, 46771, 30))
        elif code.endswith(".SZ"):
            marks = list(range(41460, 46741, 60))
        else:
            marks = []
        if marks:
            add = pd.DataFrame([last.to_dict()] * len(marks))
            add["seconds"] = [float(m) for m in marks]
            add["time"] = [_seconds_to_hhmmssmmm(m) for m in marks]
            add["volume"] = 0.0
            add["amount"] = 0.0
            df = pd.concat([df, add], ignore_index=True)
    df = df.sort_values("seconds", kind="mergesort").reset_index(drop=True)
    return df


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
