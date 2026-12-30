#!/usr/bin/env python3
"""Update 2_base_sector/margin_trading for a target date from Eastmoney API.

Source: datacenter-web.eastmoney.com report RPTA_WEB_RZRQ_GGMX (两融个股明细).
Mapping:
  RZYE / 1e4 -> finance_balance (万元)
  RQYL       -> slo_volume (股)
  RZMRE / 1e4 -> finance_buy (万元)
  RZCHE / 1e4 -> finance_repay (万元)
  RQCHL      -> slo_repay (股)
  RZJME / 1e4 -> finance_net (万元)
  RQJMG      -> slo_net (股)
Rows are filtered to A-share margin-eligible stocks in instrument_detail (exclude ETFs/funds).
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ashare_daily.common import (  # noqa: E402
    atomic_write_parquet,
    data_dir,
    list_partition_dates,
    partition_path,
)
from ashare_daily.fin_schema import is_a_share  # noqa: E402

log = logging.getLogger("ashare_daily.margin")
URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
MARGIN_REL = "2_base_sector/margin_trading"
DAILY_REL = "1_kline_data/daily_unadjusted"
WIRE_FIELDS = {
    "finance_balance": "RZYE",
    "slo_volume": "RQYL",
    "finance_buy": "RZMRE",
    "finance_repay": "RZCHE",
    "slo_repay": "RQCHL",
    "finance_net": "RZJME",
    "slo_net": "RQJMG",
}
MARGIN_COLUMNS = [
    "symbol",
    "time",
    *WIRE_FIELDS,
]


def _day(value: str) -> str:
    value = str(value)
    if not re.fullmatch(r"\d{8}|\d{4}-\d{2}-\d{2}", value):
        raise ValueError(f"invalid margin date {value!r}")
    if len(value) == 8:  # Python 3.10 requires separators in fromisoformat.
        value = f"{value[:4]}-{value[4:6]}-{value[6:]}"
    return date.fromisoformat(value).strftime("%Y%m%d")


def _fetch_page(
    date_iso: str, page: int, page_size: int = 500, timeout: int = 20
) -> dict:
    import requests

    params = {
        "reportName": "RPTA_WEB_RZRQ_GGMX",
        "columns": "ALL",
        "filter": f"(DATE='{date_iso}')",
        "pageNumber": page,
        "pageSize": page_size,
        "sortTypes": "-1",
        "sortColumns": "RZYE",
        "source": "WEB",
        "client": "WEB",
    }
    r = requests.get(URL, params=params, timeout=timeout)
    r.raise_for_status()
    return r.json()


def fetch_margin(date_str: str, timeout: int = 20) -> pd.DataFrame:
    """Only a complete, single-date response can become a partition."""
    date_str = _day(date_str)
    date_iso = pd.Timestamp(date_str).date().isoformat()
    rows: list[dict] = []
    page = 1
    required = {"DATE", "SECUCODE", *WIRE_FIELDS.values()}
    while True:
        j = _fetch_page(date_iso, page, timeout=timeout)
        if not isinstance(j, dict) or "result" not in j:
            raise ValueError(f"{date_str}: malformed margin response")
        res = j["result"] or {}
        if not isinstance(res, dict):
            raise ValueError(f"{date_str}: invalid margin result")
        data = res.get("data") or []
        if j.get("success") is False and str(j.get("code")) != "9201":
            raise ValueError(f"{date_str}: margin API error {j.get('code')}")
        if not data:
            if page > 1 or int(res.get("count") or 0) or int(res.get("pages") or 0) > 1:
                raise ValueError(f"incomplete margin response at page {page}")
            return pd.DataFrame(columns=MARGIN_COLUMNS)
        if not isinstance(data, list) or not all(
            isinstance(row, dict) and required.issubset(row) for row in data
        ):
            raise ValueError(f"{date_str}: invalid margin fields on page {page}")
        pages, count = int(res.get("pages") or 0), int(res.get("count") or 0)
        if page == 1:
            expected_pages, expected_count, size = pages, count, len(data)
            if pages != (count + size - 1) // size or count <= 0:
                raise ValueError(f"{date_str}: invalid margin page metadata")
        if (pages, count) != (expected_pages, expected_count) or len(data) != min(
            size, expected_count - len(rows)
        ):
            raise ValueError(f"{date_str}: incomplete margin response at page {page}")
        rows.extend(data)
        if page == pages:
            break
        page += 1
        time.sleep(0.05)
    df = pd.DataFrame(rows)
    dates = pd.to_datetime(df["DATE"].astype(str), errors="coerce")
    if not dates.eq(pd.Timestamp(date_str)).all():
        raise ValueError(f"{date_str}: wrong margin date")
    symbols = df["SECUCODE"].astype(str)
    if (
        symbols.isna().any()
        or symbols.duplicated().any()
        or not symbols.str.fullmatch(r"\d{6}\.(SH|SZ|BJ)").all()
    ):
        raise ValueError(f"{date_str}: duplicate or invalid margin symbol")
    out = pd.DataFrame({"symbol": symbols, "time": dates})
    for col, field in WIRE_FIELDS.items():
        values = pd.to_numeric(df[field], errors="raise")
        out[col] = (values / 1e4).round(2) if col.startswith("finance_") else values
    return out


def _eligible_symbols(
    root: Path, day: str, *, existing: bool = False
) -> set[str] | None:
    base = root / "2_base_sector/instrument_detail"
    archive = base / "history" / f"dt={day}.parquet"
    path = archive if archive.is_file() else base / "instrument_list.parquet"
    if not path.is_file():
        return None
    inst = pd.read_parquet(path)
    if path != archive and "HqDate" not in inst:
        return None
    if "HqDate" in inst:
        dates = inst.HqDate.astype(str).str.replace("-", "", regex=False).str[:8]
        if not dates.str.fullmatch(r"\d{8}").all():
            raise ValueError(f"{day}: wrong instrument date in {path}")
        # Historical weekly partitions may predate the first dated snapshot.
        # Never judge them against today's (or another session's) membership.
        if existing and path != archive and not dates.eq(day).all():
            return None
        if not dates.eq(day).all():
            raise ValueError(f"{day}: wrong instrument date in {path}")
    flags = pd.to_numeric(inst.BelongRZRQ, errors="coerce")
    if (
        inst.Symbol.isna().any()
        or inst.Symbol.duplicated().any()
        or not flags.isin([0, 1]).all()
    ):
        raise ValueError(f"{day}: invalid margin eligibility snapshot")
    eligible = set(inst.loc[flags.eq(1) & inst.Symbol.map(is_a_share), "Symbol"])
    if not eligible:
        raise ValueError(f"{day}: empty margin universe")
    return eligible


def _validate_coverage(df: pd.DataFrame, day: str, eligible: set[str]) -> None:
    # A missing exchange (particularly BJ) can still pass 90% nationwide.
    observed = set(df.symbol)
    for market in ("SH", "SZ", "BJ"):
        expected = {symbol for symbol in eligible if symbol.endswith(f".{market}")}
        matched = len(observed & expected)
        if matched * 10 < len(expected) * 9:
            raise ValueError(
                f"{day}: incomplete margin coverage {market} {matched}/{len(expected)}"
            )


def _validate_partition(df: pd.DataFrame, day: str) -> None:
    if list(df) != MARGIN_COLUMNS or df.empty:
        raise ValueError(f"{day}: empty or malformed margin partition")
    if not pd.to_datetime(df.time).eq(pd.Timestamp(day)).all():
        raise ValueError(f"{day}: wrong margin partition date")
    if (
        df.symbol.isna().any()
        or df.symbol.duplicated().any()
        or not df.symbol.map(is_a_share).all()
    ):
        raise ValueError(f"{day}: duplicate or non-A-share margin symbol")
    # Official files have occasional missing repayments and net values.
    values = df[list(WIRE_FIELDS)]
    if (
        len(values.select_dtypes("number").columns) != len(WIRE_FIELDS)
        or values.isna().all().any()
        or df.isna().to_numpy().mean() > 0.1
        or np.isinf(values.to_numpy(dtype=float, na_value=np.nan)).any()
    ):
        raise ValueError(f"{day}: invalid margin values")


def update_margin(
    root: Path,
    date_str: str,
    *,
    force: bool = False,
    timeout: int = 20,
    filter_universe: bool = True,
) -> dict:
    date_str = _day(date_str)
    out_path = partition_path(root, MARGIN_REL, date_str)
    if out_path.is_file() and not force:
        df = pd.read_parquet(out_path)
        _validate_partition(df, date_str)
        eligible = (
            _eligible_symbols(root, date_str, existing=True)
            if filter_universe
            else None
        )
        if eligible is not None:
            _validate_coverage(df, date_str, eligible)
        return {
            "date": date_str,
            "rows": len(df),
            "coverage_checked": eligible is not None,
            "skipped": True,
            "available": True,
            "output": str(out_path),
        }
    df = fetch_margin(date_str, timeout=timeout)
    if df.empty:
        return {
            "date": date_str,
            "rows": 0,
            "available": False,
            "output": str(out_path),
        }
    df = df[df.symbol.map(is_a_share)]
    if filter_universe:
        eligible = _eligible_symbols(root, date_str)
        if eligible is None:
            raise ValueError(f"{date_str}: missing margin eligibility snapshot")
        df = df[df.symbol.isin(eligible)]
        _validate_coverage(df, date_str, eligible)
    _validate_partition(df, date_str)
    df = df.sort_values("symbol").reset_index(drop=True)
    atomic_write_parquet(df, out_path)
    return {
        "date": date_str,
        "rows": int(len(df)),
        "coverage_checked": filter_universe,
        "available": True,
        "output": str(out_path),
    }


def backfill_margin(root: Path, date_str: str, *, lookback: int = 3) -> dict:
    """Retry missing T+1 reports and flag partial reports with dated snapshots."""
    day = _day(date_str)
    if type(lookback) is not int or lookback < 0:
        raise ValueError("lookback must be a non-negative integer")
    if lookback == 0:
        return {}
    calendar = root / "2_base_sector/trading_calendar/trading_days.parquet"
    if calendar.is_file():
        cal = pd.read_parquet(calendar, columns=["TradingDate", "IsTradingDay"])
        dates = cal.loc[pd.to_numeric(cal.IsTradingDay).eq(1), "TradingDate"]
        sessions = dates.astype(str).str.replace("-", "", regex=False).str[:8]
    else:
        sessions = list_partition_dates(root, DAILY_REL)
    sessions = pd.to_datetime(sessions, format="%Y%m%d", errors="coerce")
    prior = pd.DatetimeIndex(sessions).dropna().unique().sort_values()
    prior = prior[(prior < pd.Timestamp(day)) & (prior.weekday < 5)]
    reports = {}
    for d in prior[-lookback:].strftime("%Y%m%d"):
        if not partition_path(root, DAILY_REL, d).is_file():
            continue
        try:
            path = partition_path(root, MARGIN_REL, d)
            if path.is_file():
                eligible = _eligible_symbols(root, d, existing=True)
                if eligible is not None:
                    df = pd.read_parquet(path)
                    _validate_partition(df, d)
                    _validate_coverage(df, d, eligible)
                continue
            reports[d] = update_margin(root, d)
        except Exception as exc:  # noqa: BLE001
            log.warning("margin backfill %s failed: %s", d, exc)
            reports[d] = {
                "date": d,
                "available": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
    return reports


def main() -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    ap = argparse.ArgumentParser(description="Update margin_trading from Eastmoney")
    ap.add_argument("--date", required=True)
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-universe-filter", action="store_true")
    args = ap.parse_args()
    root = Path(args.data_dir) if args.data_dir else data_dir()
    rep = update_margin(
        root, args.date, force=args.force, filter_universe=not args.no_universe_filter
    )
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return int(rep.get("available") is False)


if __name__ == "__main__":
    raise SystemExit(main())
