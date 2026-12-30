"""Build legacy ``etf_adjust_factors`` from TDX local day files + gbbq events."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .eastmoney_fund import load_em_fund_events_batch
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
            "close": arr["close"].astype(float) / 1000.0,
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
    day_df = day_df[day_df["date"].between("20160104", end_date)].reset_index(
        drop=True
    )
    if day_df.empty:
        return pd.DataFrame(columns=dataset_columns("etf_adjust_factors"))
    last_date = str(day_df["date"].iloc[-1])
    dates = day_df["date"].tolist()
    closes = dict(zip(day_df["date"], day_df["close"].astype(float), strict=True))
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
            # The event table is per ten units. ETF bars are per unit.
            d = float(ev["interest"]) / 10.0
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
            interest = float(ev["interest"])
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


def merge_em_dividend_events(
    raw_events: list[dict[str, Any]],
    em_events: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Merge EastMoney F10 dividend events into TDX gbbq events.

    EastMoney provides cleaner per-10-share cash amounts and, for a few money
    market ETFs, the effective 除息日 differs from TDX gbbq by one day.  TDX
    events remain authoritative for splits (category 11) and for dividends not
    covered by EastMoney.
    """
    tdx_divs = [dict(e) for e in raw_events if int(e.get("category", 0)) == 1]
    others = [dict(e) for e in raw_events if int(e.get("category", 0)) != 1]
    em_divs: list[dict[str, Any]] = []
    for div in (em_events or {}).get("dividends", []) or []:
        date8 = str(div.get("ex_date", "")).replace("-", "")
        try:
            interest = float(div.get("interest", 0.0))
        except (TypeError, ValueError):
            continue
        if len(date8) != 8 or not date8.isdigit() or interest <= 0:
            continue
        em_divs.append(
            {
                "date": date8,
                "category": 1,
                "interest": round(interest, 4),
                "stock_bonus": 0.0,
            }
        )
    used = [False] * len(tdx_divs)
    merged: list[dict[str, Any]] = []
    for em in sorted(em_divs, key=lambda item: item["date"]):
        em_ts = pd.Timestamp(em["date"])
        best_idx = -1
        best_key: tuple[int, float] | None = None
        for idx, tdx in enumerate(tdx_divs):
            if used[idx]:
                continue
            day_diff = abs((pd.Timestamp(str(tdx["date"])) - em_ts).days)
            if day_diff > 10:
                continue
            amount_diff = abs(float(tdx.get("interest", 0.0)) - em["interest"])
            tol = max(0.02, abs(em["interest"]) * 0.05)
            if amount_diff > tol:
                continue
            key = (day_diff, amount_diff)
            if best_key is None or key < best_key:
                best_key = key
                best_idx = idx
        if best_idx >= 0:
            used[best_idx] = True
        merged.append(em)
    for idx, tdx in enumerate(tdx_divs):
        if not used[idx]:
            merged.append(tdx)
    merged.extend(others)
    merged.sort(key=lambda item: (str(item["date"]), int(item["category"])))
    return merged


def _preserve_official_history(
    frame: pd.DataFrame, official_path: Path
) -> pd.DataFrame:
    """Keep official historical factor rows and append only newer dates."""
    if not official_path.is_file():
        return frame
    try:
        official = pd.read_parquet(official_path)
    except Exception as exc:  # noqa: BLE001
        log.warning("read official etf adjust failed %s: %s", official_path, exc)
        return frame
    if official.empty or "time" not in official.columns:
        return frame
    official = official.copy()
    official["time"] = pd.to_datetime(official["time"])
    frame = frame.copy()
    frame["time"] = pd.to_datetime(frame["time"])
    max_official = official["time"].max()
    newer = frame[frame["time"] > max_official]
    merged = pd.concat([official, newer], ignore_index=True)
    cols = list(dataset_columns("etf_adjust_factors"))
    existing = [c for c in cols if c in merged.columns]
    merged = merged[existing]
    merged = merged.sort_values(["time", "type"] if "type" in merged.columns else ["time"])
    return merged.reset_index(drop=True)


def build_etf_adjust_factors(
    out_root: str | Path,
    *,
    end_date: str,
    tdx_root: str | Path = DEFAULT_TDX_DIR,
    gbbq_path: str | Path | None = None,
    tushare_root: str | Path = r"D:\tushare-data",
    write: bool = True,
    workers: int = 8,
    use_eastmoney: bool = True,
    refresh_events: bool = False,
    em_cache_root: str | Path | None = None,
    em_offline: bool = False,
    em_require_tdx_history: bool = True,
    official_root: str | Path | None = None,
) -> dict[str, Any]:
    end_date = str(end_date).replace("-", "")[:8]
    tdx_path = Path(tdx_root)
    if gbbq_path is None:
        gbbq_path = tdx_path / "T0002" / "hq_cache" / "gbbq"
    events = _load_fund_events(gbbq_path, end_date)
    funds = _discover_funds(tdx_path, end_date)
    if use_eastmoney:
        em_map = load_em_fund_events_batch(
            [symbol for symbol, _ in funds],
            cache_root=em_cache_root,
            refresh=refresh_events,
            workers=max(1, min(workers + 4, 16)),
            offline=em_offline,
        )
        for symbol, raw in events.items():
            events[symbol] = merge_em_dividend_events(
                raw, em_map.get(symbol)
            )
        if not em_require_tdx_history:
            # EastMoney-only funds can be added explicitly, but by default we
            # keep the TDX event universe so EastMoney pages with fund-code
            # history inherited from another fund cannot introduce events
            # unsupported by the official baseline.
            for symbol, em_events in em_map.items():
                if symbol not in events:
                    merged = merge_em_dividend_events([], em_events)
                    if merged:
                        events[symbol] = merged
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
        if official_root is not None:
            frame = _preserve_official_history(
                frame, Path(official_root) / f"{symbol}.parquet"
            )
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
