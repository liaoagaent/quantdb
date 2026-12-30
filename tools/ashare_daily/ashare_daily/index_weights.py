"""Extend the official six-column index weight history with dated snapshots."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from .common import atomic_write_parquet
from .tushare_api import TushareApiClient

log = logging.getLogger(__name__)
INDEX_REL_DIR = "2_base_sector/index_weights"
INDEX_NAMES = {
    "000010.SH": "上证180",
    "000016.SH": "上证50",
    "000019.SH": "治理指数",
    "000021.SH": "180治理",
    "000160.SH": "沪新丝路",
    "000300.SH": "沪深300",
    "000688.SH": "科创50",
    "000852.SH": "中证1000",
    "000905.SH": "中证500",
    "000906.SH": "中证800",
    "399006.SZ": "创业板指",
    "930649.SH": "中证安防",
    "930660.SH": "CSSW体育",
    "930661.SH": "CSSW互金",
    "H00160.SH": "沪新丝路全收益",
}
INDEX_CODES = tuple(INDEX_NAMES)
WEIGHT_COLUMNS = ["IndexCode", "IndexName", "Enddt", "Symbol", "Name", "Weight"]


def _trading_days(root: Path) -> list[str]:
    path = root / "2_base_sector/trading_calendar/trading_days.parquet"
    if not path.is_file():
        return []
    cal = pd.read_parquet(path)
    opened = pd.to_numeric(cal["IsTradingDay"], errors="coerce").eq(1)
    dates = cal.loc[opened, "TradingDate"]
    return sorted(dates.astype(str).str.replace("-", "").str[:8].unique())


def _validate_weights(symbols: pd.Series, weights: pd.Series) -> None:
    if (
        symbols.duplicated().any()
        or not symbols.str.fullmatch(r"\d{6}\.(SH|SZ|BJ)", na=False).all()
    ):
        raise ValueError("duplicate or invalid index constituent")
    # The monthly source rounds percentage weights to three decimal places.
    if (
        weights.isna().any()
        or not weights.between(0, 100).all()
        or abs(weights.sum() - 100) > 0.5
    ):
        raise ValueError("incomplete or invalid index weights")


def _new_snapshot(
    code: str, raw: pd.DataFrame, day: str, prev: pd.DataFrame, names: dict
) -> pd.DataFrame:
    if "index_code" in raw and not raw["index_code"].eq(code).all():
        raise ValueError("response contains another index")
    if "trade_date" in raw and not raw["trade_date"].astype(str).eq(day).all():
        raise ValueError("response contains another snapshot date")
    symbols = raw["con_code"].astype(str).str.upper()
    weights = pd.to_numeric(raw["weight"], errors="raise")
    _validate_weights(symbols, weights)
    previous_names = prev.set_index("Symbol")["Name"].to_dict()
    return pd.DataFrame(
        {
            "IndexCode": code,
            "IndexName": prev["IndexName"].iloc[0] if len(prev) else INDEX_NAMES[code],
            "Enddt": day,
            "Symbol": symbols,
            "Name": symbols.map({**names, **previous_names}).astype("string"),
            "Weight": weights.astype("float64"),
        }
    ).sort_values("Symbol")


def _extend_history(
    path: Path,
    target: str | None,
    calendar: list[str],
    names: dict,
    client: TushareApiClient,
    refresh: bool,
    write: bool,
) -> dict[str, Any]:
    code = path.stem
    old = (
        pd.read_parquet(path)
        if path.is_file()
        else pd.DataFrame(columns=WEIGHT_COLUMNS)
    )
    if set(old.columns) != set(WEIGHT_COLUMNS):
        raise ValueError("undated or unknown weight schema, kept original file")
    last = str(old["Enddt"].max()) if len(old) else ""
    previous_day = min(target, last) if target else last
    prev = old.loc[old["Enddt"].astype(str).eq(previous_day)]
    if len(prev):
        _validate_weights(prev["Symbol"], prev["Weight"])
    if target and last >= target:
        if prev.empty:
            raise ValueError(f"gap in existing index history on {target}")
        return {
            "source": "existing",
            "snapshot_date": target,
            "rows": len(prev),
            "rows_added": 0,
        }

    raw, effective = client.latest_index_weight(code, as_of=target, refresh=refresh)
    if len(raw):
        effective = pd.Timestamp(effective).strftime("%Y%m%d")
        if target and effective > target:
            raise ValueError(f"future weight snapshot {effective} for {target}")
    else:
        effective = ""
    target = target or max(effective, last)
    if not last and not effective:
        raise ValueError("missing index history and weight snapshot")
    if calendar and target not in calendar:
        raise ValueError(f"{target} absent from trading calendar")

    fresh = None
    if effective > last:
        fresh = _new_snapshot(code, raw, effective, prev, names)
    # A daily row records the constituents effective that trading day. Never
    # carry the previous month through a scheduled rebalance without new data.
    days = [d for d in calendar if last < d <= target and (last or d >= effective)]
    month_ends = {
        day
        for day, following in zip(calendar, calendar[1:], strict=False)
        if day[:6] != following[:6]
    }
    if not calendar and target > last:
        if effective != target:
            raise ValueError("trading calendar required to carry index weights")
        days = [target]
    if (
        calendar
        and calendar[-1] == target
        and pd.offsets.BMonthEnd().is_on_offset(pd.Timestamp(target))
    ):
        month_ends.add(target)
    additions = []
    source_day = last
    for day in days:
        if fresh is not None and day >= effective > source_day:
            prev = fresh
            source_day = effective
        if not source_day or (source_day < day and day in month_ends):
            raise ValueError(f"missing rebalance snapshot for {day}")
        additions.append(prev.assign(Enddt=day))

    if write and additions:
        new = pd.concat(additions, ignore_index=True)
        if len(old):
            new = new[old.columns].astype(old.dtypes)
            new = pd.concat([old, new], ignore_index=True)
        atomic_write_parquet(new, path)
    return {
        "source": "tushare_index_weight" if fresh is not None else "history_carry",
        "source_date": source_day,
        "snapshot_date": target,
        "rows": len(prev),
        "rows_added": sum(map(len, additions)),
        "weight_sum": round(float(prev["Weight"].sum()), 4),
    }


def build_index_weights(
    out_root: str | Path,
    *,
    trade_date: str | None = None,
    client: TushareApiClient | None = None,
    refresh: bool = False,
    write: bool = True,
    index_codes: tuple[str, ...] = INDEX_CODES,
) -> dict[str, Any]:
    """Keep all dated history, appending only complete trading-day snapshots."""
    root = Path(out_root)
    target = pd.Timestamp(trade_date).strftime("%Y%m%d") if trade_date else None
    client = client or TushareApiClient()
    calendar = _trading_days(root)
    names = {}
    instruments = root / "2_base_sector/instrument_detail/instrument_list.parquet"
    if instruments.is_file():
        frame = pd.read_parquet(instruments, columns=["Symbol", "Name", "HqDate"])
        if target:
            frame = frame.loc[frame["HqDate"].astype(str) <= target]
        names = frame.set_index("Symbol")["Name"].to_dict()

    stats = {}
    for code in index_codes:
        path = root / INDEX_REL_DIR / f"{code}.parquet"
        try:
            stats[code] = _extend_history(
                path, target, calendar, names, client, refresh, write
            )
        except Exception as exc:  # isolate a failed index without hiding the error
            log.warning("index_weight %s update failed: %s", code, exc)
            stats[code] = {
                "error": str(exc),
                "rows": 0,
                "rows_added": 0,
                "kept_existing": path.is_file(),
            }
    return stats
