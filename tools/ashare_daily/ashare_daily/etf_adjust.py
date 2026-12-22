"""Build legacy ``etf_adjust_factors`` from TDX local day files + gbbq events."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .fin_schema import dataset_columns
from .tdx_local import DEFAULT_TDX_DIR
from .tdx_fin import write_frame_atomic

log = logging.getLogger(__name__)

ETF_REL_DIR = "3_financial_data/etf_adjust_factors"
ETF_PREFIXES = ("15", "51", "52", "53", "55", "56", "58")
_DAY_DTYPE = np.dtype(
    [
        ("date", "<u4"),
        ("open", "<u4"),
        ("high", "<u4"),
        ("low", "<u4"),
        ("close", "<u4"),
        ("amount", "<f4"),
        ("volume", "<u4"),
        ("reserved", "<u4"),
    ]
)


def _read_day_file(path: Path) -> pd.DataFrame:
    raw = path.read_bytes()
    if len(raw) < 32:
        return pd.DataFrame(columns=["date", "close"])
    arr = np.frombuffer(raw, dtype=_DAY_DTYPE)
    frame = pd.DataFrame(
        {
            "date": arr["date"].astype(str),
            "close": arr["close"].astype(float) / 100.0,
        }
    )
    return frame


def _load_fund_events(
    gbbq_path: str | Path,
    end_date: str,
) -> dict[str, list[dict[str, Any]]]:
    """Return Symbol -> raw gbbq category 1/11 events for ETF codes."""
    try:
        from eltdx.offline import read_gbbq
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("需要安装 eltdx 才能读取 gbbq") from exc
    records = read_gbbq(gbbq_path)
    out: dict[str, list[dict[str, Any]]] = {}
    suffix_map = {0: "SZ", 1: "SH", 2: "BJ"}
    for rec in records:
        if rec.category not in (1, 11):
            continue
        suffix = suffix_map.get(int(rec.market))
        if not suffix:
            continue
        code = str(rec.code).zfill(6)
        if not code.startswith(ETF_PREFIXES):
            continue
        date = str(rec.datetime)
        if date < "20160101" or date > end_date:
            continue
        symbol = f"{code}.{suffix}"
        out.setdefault(symbol, []).append(
            {
                "date": date,
                "category": int(rec.category),
                "interest": round(float(rec.hongli_panqianliutong), 3),
                "stock_bonus": round(float(rec.songgu_qianzongguben), 4),
            }
        )
    return out


def _trading_dates_after(
    last_date: str, end_date: str, tushare_root: Path
) -> list[str]:
    if last_date >= end_date:
        return []
    cal_path = tushare_root / "trade_cal" / "trade_cal.parquet"
    if cal_path.is_file():
        cal = pd.read_parquet(cal_path, columns=["exchange", "cal_date", "is_open"])
        cal = cal[
            (cal["exchange"] == "SSE")
            & (cal["is_open"] == 1)
            & (cal["cal_date"].astype(str) > last_date)
            & (cal["cal_date"].astype(str) <= end_date)
        ]
        return sorted(cal["cal_date"].astype(str).tolist())
    if last_date < end_date:
        # fallback weekdays
        days = pd.bdate_range(
            pd.Timestamp(last_date) + pd.Timedelta(days=1),
            pd.Timestamp(end_date),
        )
        return [d.strftime("%Y%m%d") for d in days]
    return []


def build_etf_factor_frame(
    symbol: str,
    day_df: pd.DataFrame,
    raw_events: list[dict[str, Any]],
    *,
    end_date: str,
    tushare_root: Path,
) -> pd.DataFrame:
    day_df = day_df[day_df["date"] >= "20160104"].reset_index(drop=True)
    if day_df.empty:
        return pd.DataFrame(columns=dataset_columns("etf_adjust_factors"))
    last_date = str(day_df["date"].iloc[-1])
    dates = day_df["date"].tolist()
    closes = dict(zip(day_df["date"], day_df["close"].astype(float)))
    # ETF day files can lag the reference snapshot by one trading day.
    if last_date < end_date and (
        pd.Timestamp(end_date) - pd.Timestamp(last_date)
    ).days <= 8:
        dates.extend(_trading_dates_after(last_date, end_date, tushare_root))

    events: dict[str, dict[str, Any]] = {}
    first_date = str(dates[0])
    for event in raw_events:
        if event["date"] < first_date:
            # gbbq can carry pre-listing events for newly listed funds
            continue
        effective = next((d for d in dates if d >= event["date"]), None)
        if effective is None or effective > end_date:
            continue
        rec = events.setdefault(
            effective,
            {
                "has1": False,
                "has11": False,
                "interest": 0.0,
                "stock_bonus": 0.0,
            },
        )
        if event["category"] == 1:
            rec["has1"] = True
            rec["interest"] = event["interest"]
        else:
            rec["has11"] = True
            rec["stock_bonus"] = event["stock_bonus"]

    factor = 1.0
    prev_close: float | None = None
    rows: list[dict[str, Any]] = []
    for ds in dates:
        typ = "0"
        interest = 0.0
        stock_bonus = 0.0
        if ds in events:
            ev = events[ds]
            d = float(ev["interest"])
            s = float(ev["stock_bonus"]) if ev["has11"] else 1.0
            if ev["has1"] and ev["has11"]:
                typ = "1+11"
                if prev_close and prev_close > 0:
                    factor = factor * s * prev_close / (
                        prev_close - s * d
                    )
            elif ev["has11"]:
                typ = "11"
                factor = factor * s
            elif ev["has1"]:
                typ = "1"
                if prev_close and prev_close > 0:
                    factor = factor * prev_close / (prev_close - d)
            interest = d
            stock_bonus = float(ev["stock_bonus"])
        rows.append(
            {
                "time": pd.Timestamp(ds),
                "type": typ,
                "interest": interest,
                "allotPrice": 0.0,
                "stockBonus": stock_bonus,
                "allotment": 0.0,
                "Symbol": symbol,
                "adj_factor": factor,
            }
        )
        close = closes.get(ds)
        if close is not None and np.isfinite(close):
            prev_close = float(close)
    frame = pd.DataFrame(rows, columns=dataset_columns("etf_adjust_factors"))
    frame["time"] = pd.to_datetime(frame["time"]).astype("datetime64[us]")
    return frame


def _discover_funds(tdx_root: Path, end_date: str) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    for mkt, suffix in (("sh", "SH"), ("sz", "SZ")):
        folder = tdx_root / "vipdoc" / mkt / "lday"
        if not folder.is_dir():
            continue
        for path in folder.glob("*.day"):
            code = path.stem[2:]
            if len(code) != 6 or not code.isdigit():
                continue
            if not code.startswith(ETF_PREFIXES):
                continue
            out.append((f"{code}.{suffix}", path))
    out.sort(key=lambda item: item[0])
    return out


def build_etf_adjust_factors(
    out_root: str | Path,
    *,
    end_date: str,
    tdx_root: str | Path = DEFAULT_TDX_DIR,
    gbbq_path: str | Path | None = None,
    tushare_root: str | Path = r"D:\tushare-data",
    write: bool = True,
    workers: int = 8,
) -> dict[str, Any]:
    end_date = str(end_date).replace("-", "")[:8]
    tdx_path = Path(tdx_root)
    if gbbq_path is None:
        gbbq_path = tdx_path / "T0002" / "hq_cache" / "gbbq"
    events = _load_fund_events(gbbq_path, end_date)
    funds = _discover_funds(tdx_path, end_date)
    base = Path(out_root) / ETF_REL_DIR
    if write:
        base.mkdir(parents=True, exist_ok=True)
    tasks: list[tuple[pd.DataFrame, Path]] = []
    total_rows = 0
    for symbol, path in funds:
        day_df = _read_day_file(path)
        if day_df.empty or str(day_df["date"].iloc[0]) > end_date:
            continue
        frame = build_etf_factor_frame(
            symbol,
            day_df,
            events.get(symbol, []),
            end_date=end_date,
            tushare_root=Path(tushare_root),
        )
        if frame.empty:
            continue
        total_rows += len(frame)
        tasks.append((frame, base / f"{symbol}.parquet"))
    if write:
        if workers <= 1:
            for frame, path in tasks:
                write_frame_atomic(frame, path)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(
                    pool.map(
                        lambda item: write_frame_atomic(item[0], item[1]), tasks
                    )
                )
    return {
        "dataset": "etf_adjust_factors",
        "end_date": end_date,
        "symbols": len(tasks),
        "rows": total_rows,
        "event_symbols": len(events),
        "out_files": len(tasks) if write else 0,
    }
