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
import sys
import time
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ashare_daily.common import atomic_write_parquet, data_dir, partition_path  # noqa: E402

log = logging.getLogger("ashare_daily.margin")
URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
MARGIN_COLUMNS = [
    "symbol", "time", "finance_balance", "slo_volume", "finance_buy",
    "finance_repay", "slo_repay", "finance_net", "slo_net",
]


def _fetch_page(date_iso: str, page: int, page_size: int = 500, timeout: int = 20) -> dict:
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
    date_str = str(date_str).replace("-", "")[:8]
    date_iso = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:]}"
    rows: list[dict] = []
    page = 1
    while True:
        j = _fetch_page(date_iso, page, timeout=timeout)
        res = j.get("result") or {}
        data = res.get("data") or []
        if not data:
            break
        rows.extend(data)
        pages = int(res.get("pages") or 1)
        if page >= pages or len(data) < 500:
            break
        page += 1
        time.sleep(0.05)
    if not rows:
        return pd.DataFrame(columns=MARGIN_COLUMNS)
    df = pd.DataFrame(rows)
    df["symbol"] = df["SECUCODE"].astype(str)
    df["time"] = pd.Timestamp(date_str)
    out = pd.DataFrame({
        "symbol": df["symbol"],
        "time": df["time"],
        "finance_balance": pd.to_numeric(df["RZYE"], errors="coerce").fillna(0) / 1e4,
        "slo_volume": pd.to_numeric(df["RQYL"], errors="coerce").fillna(0),
        "finance_buy": pd.to_numeric(df["RZMRE"], errors="coerce").fillna(0) / 1e4,
        "finance_repay": pd.to_numeric(df["RZCHE"], errors="coerce").fillna(0) / 1e4,
        "slo_repay": pd.to_numeric(df["RQCHL"], errors="coerce").fillna(0),
        "finance_net": pd.to_numeric(df["RZJME"], errors="coerce").fillna(0) / 1e4,
        "slo_net": pd.to_numeric(df["RQJMG"], errors="coerce").fillna(0),
    })
    for c in ("finance_balance", "finance_buy", "finance_repay", "finance_net"):
        out[c] = out[c].round(2)
    return out


def update_margin(root: Path, date_str: str, *, force: bool = False, timeout: int = 20,
                  filter_universe: bool = True) -> dict:
    date_str = str(date_str).replace("-", "")[:8]
    out_path = partition_path(root, "2_base_sector/margin_trading", date_str)
    if out_path.is_file() and not force:
        df = pd.read_parquet(out_path)
        return {"date": date_str, "rows": len(df), "skipped": True, "output": str(out_path)}
    df = fetch_margin(date_str, timeout=timeout)
    if df.empty:
        return {"date": date_str, "rows": 0, "available": False, "output": str(out_path)}
    if filter_universe:
        inst_path = root / "2_base_sector" / "instrument_detail" / "instrument_list.parquet"
        if inst_path.is_file():
            inst = pd.read_parquet(inst_path, columns=["Symbol", "BelongRZRQ"])
            eligible = set(inst.loc[inst["BelongRZRQ"].astype(str) == "1", "Symbol"].astype(str))
            if eligible:
                df = df[df["symbol"].isin(eligible)]
    df = df.reindex(columns=MARGIN_COLUMNS).sort_values("symbol").reset_index(drop=True)
    atomic_write_parquet(df, out_path)
    return {"date": date_str, "rows": int(len(df)), "available": True, "output": str(out_path)}


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Update margin_trading from Eastmoney")
    ap.add_argument("--date", required=True)
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-universe-filter", action="store_true")
    args = ap.parse_args()
    root = Path(args.data_dir) if args.data_dir else data_dir()
    rep = update_margin(root, args.date, force=args.force, filter_universe=not args.no_universe_filter)
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
