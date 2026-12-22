"""Build ``dividend_factors`` from TDX local gbbq + daily unadjusted closes."""

from __future__ import annotations

import logging
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common import DEFAULT_DATA_DIR
from .fin_schema import is_a_share
from .tdx_fin import write_frame_atomic

log = logging.getLogger(__name__)

DEFAULT_GBBQ_PATH = Path(r"D:\softwore\tdx\T0002\hq_cache\gbbq")
DIVIDEND_REL_DIR = "3_financial_data/dividend_factors"
DIVIDEND_COLUMNS = [
    "time",
    "type",
    "interest",
    "allotPrice",
    "stockBonus",
    "allotment",
    "Symbol",
    "adj_factor",
]
DIV_CATEGORIES = (1, 15)
ADJ_BASE_DATE = pd.Timestamp("2016-01-01")
_MARKET_SUFFIX = {0: "SZ", 1: "SH", 2: "BJ"}


def load_gbbq_dividend_events(
    gbbq_path: str | Path = DEFAULT_GBBQ_PATH,
    *,
    symbols: set[str] | None = None,
) -> pd.DataFrame:
    """Parse gbbq category 1 (除权除息) and 15 (送转股) into event rows."""
    try:
        from eltdx.offline import read_gbbq
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("需要安装 eltdx 才能解析 gbbq 文件") from exc
    records = read_gbbq(gbbq_path)
    rows: list[dict[str, Any]] = []
    for rec in records:
        if rec.category not in DIV_CATEGORIES:
            continue
        suffix = _MARKET_SUFFIX.get(int(rec.market))
        if not suffix:
            continue
        symbol = f"{str(rec.code).zfill(6)}.{suffix}"
        if not is_a_share(symbol):
            continue
        if symbols is not None and symbol not in symbols:
            continue
        try:
            dt = pd.to_datetime(str(rec.datetime), format="%Y%m%d")
        except ValueError:
            continue
        rows.append(
            {
                "time": dt,
                "type": str(int(rec.category)),
                "interest": round(float(rec.hongli_panqianliutong), 2),
                "allotPrice": round(float(rec.peigujia_qianzongguben), 2),
                "stockBonus": round(float(rec.songgu_qianzongguben), 2),
                "allotment": round(float(rec.peigu_houzongguben), 2),
                "Symbol": symbol,
            }
        )
    df = pd.DataFrame(rows, columns=[c for c in DIVIDEND_COLUMNS if c != "adj_factor"])
    if len(df):
        df = df.drop_duplicates().sort_values(["Symbol", "time", "type"])
        df = df.reset_index(drop=True)
    return df


def _daily_partitions(data_dir: Path) -> list[tuple[str, Path]]:
    base = data_dir / "1_kline_data" / "daily_unadjusted"
    if not base.is_dir():
        return []
    out: list[tuple[str, Path]] = []
    for folder in base.glob("dt=*"):
        date = folder.name[3:]
        path = folder / "data.parquet"
        if date.isdigit() and len(date) == 8 and path.is_file():
            out.append((date, path))
    out.sort(key=lambda item: item[0])
    return out


def build_prev_close_lookup(
    events: pd.DataFrame,
    data_dir: str | Path = DEFAULT_DATA_DIR,
) -> dict[tuple[str, str], float]:
    """Return ``{(Symbol, YYYYMMDD): previous trading day's unadjusted close}``.

    Streams ``daily_unadjusted`` partitions once; before applying a partition's
    closes, finalizes all events dated on/before that partition date so they
    see strictly earlier closes.
    """
    if not len(events):
        return {}
    data_root = Path(data_dir)
    event_subset = events[events["time"] >= ADJ_BASE_DATE]
    if not len(event_subset):
        return {}
    event_dates = sorted(event_subset["time"].dt.strftime("%Y%m%d").unique())
    symbols_by_date: dict[str, set[str]] = {}
    for dt, sym in zip(
        event_subset["time"].dt.strftime("%Y%m%d"), event_subset["Symbol"]
    ):
        symbols_by_date.setdefault(dt, set()).add(sym)

    partitions = _daily_partitions(data_root)
    pending = deque(event_dates)
    last_close: dict[str, float] = {}
    lookup: dict[tuple[str, str], float] = {}
    for part_date, path in partitions:
        if not pending:
            break
        while pending and pending[0] <= part_date:
            ev_date = pending.popleft()
            for sym in symbols_by_date.get(ev_date, ()):
                prev = last_close.get(sym)
                if prev is not None and np.isfinite(prev):
                    lookup[(sym, ev_date)] = float(prev)
        frame = pd.read_parquet(path, columns=["symbol", "close"])
        closes = pd.to_numeric(frame["close"], errors="coerce")
        for sym, close in zip(frame["symbol"].astype(str), closes):
            if np.isfinite(close):
                last_close[sym] = float(close)
    if pending:
        log.warning(
            "daily_unadjusted ends before %d event dates (latest=%s)",
            len(pending),
            pending[-1],
        )
    return lookup


def compute_adjustment_factors(
    events: pd.DataFrame,
    *,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    base_date: pd.Timestamp = ADJ_BASE_DATE,
) -> pd.DataFrame:
    """Compute cumulative multiplicative qfq factors from 2016-01-01 onward."""
    if not len(events):
        out = events.copy()
        out["adj_factor"] = pd.Series(dtype="float64")
        return out[DIVIDEND_COLUMNS]
    events = events.sort_values(["Symbol", "time", "type"]).reset_index(drop=True)
    prev_lookup = build_prev_close_lookup(events, data_dir=data_dir)
    factors = np.full(len(events), np.nan, dtype=np.float64)
    for _, group in events.groupby("Symbol", sort=False):
        cum = 1.0
        has_valid = False
        for idx in group.index:
            ts = events.at[idx, "time"]
            if ts < base_date:
                continue
            event_type = str(events.at[idx, "type"])
            date_key = ts.strftime("%Y%m%d")
            prev = prev_lookup.get((events.at[idx, "Symbol"], date_key))
            if event_type == "15":
                # Official QuantDB carries forward the factor for type=15 rows.
                factors[idx] = cum
                continue
            if prev is not None and prev > 0:
                cash = float(events.at[idx, "interest"]) / 10.0
                bonus = float(events.at[idx, "stockBonus"]) / 10.0
                allot = float(events.at[idx, "allotment"]) / 10.0
                # allotPrice is 配股价（元/股）, unlike per-10-share ratio fields
                aprice = float(events.at[idx, "allotPrice"])
                ref = (prev - cash + aprice * allot) / (1.0 + bonus + allot)
                if ref > 0:
                    cum *= prev / ref
                    has_valid = True
            if has_valid:
                factors[idx] = cum
    events["adj_factor"] = factors
    return events[DIVIDEND_COLUMNS]


def load_dividend_factors(
    gbbq_path: str | Path = DEFAULT_GBBQ_PATH,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    *,
    symbols: set[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    events = load_gbbq_dividend_events(gbbq_path, symbols=symbols)
    events = compute_adjustment_factors(events, data_dir=data_dir)
    if start_date:
        start = pd.Timestamp(str(start_date))
        events = events[events["time"] >= start]
    if end_date:
        end = pd.Timestamp(str(end_date))
        events = events[events["time"] <= end]
    return events.reset_index(drop=True)


def write_dividend_factors(
    df: pd.DataFrame, out_root: str | Path, *, workers: int = 8
) -> int:
    base = Path(out_root) / DIVIDEND_REL_DIR
    base.mkdir(parents=True, exist_ok=True)
    tasks: list[tuple[pd.DataFrame, Path]] = []
    for symbol, group in df.groupby("Symbol", sort=True):
        frame = group.sort_values("time").reset_index(drop=True)[DIVIDEND_COLUMNS]
        frame["time"] = pd.to_datetime(frame["time"]).astype("datetime64[us]")
        tasks.append((frame, base / f"{symbol}.parquet"))
    if workers <= 1:
        for frame, path in tasks:
            write_frame_atomic(frame, path)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(lambda item: write_frame_atomic(*item), tasks))
    return len(tasks)


def build_dividend_factors(
    out_root: str | Path,
    gbbq_path: str | Path = DEFAULT_GBBQ_PATH,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    symbols: set[str] | None = None,
    write: bool = True,
) -> dict[str, Any]:
    df = load_dividend_factors(
        gbbq_path,
        data_dir,
        symbols=symbols,
        start_date=start_date,
        end_date=end_date,
    )
    files = write_dividend_factors(df, out_root) if write else 0
    return {
        "dataset": "dividend_factors",
        "rows": int(len(df)),
        "symbols": int(df["Symbol"].nunique()) if len(df) else 0,
        "out_files": files,
    }
