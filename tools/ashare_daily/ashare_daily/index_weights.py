"""Build legacy ``index_weights`` snapshots via Tushare Pro ``index_weight``."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from .common import atomic_write_parquet
from .tushare_api import TushareApiClient

log = logging.getLogger(__name__)
INDEX_REL_DIR = "2_base_sector/index_weights"
INDEX_CODES = (
    "000016.SH",
    "000300.SH",
    "000688.SH",
    "000852.SH",
    "000905.SH",
    "000906.SH",
    "399006.SZ",
)


def build_index_weights(
    out_root: str | Path,
    *,
    trade_date: str | None = None,
    client: TushareApiClient | None = None,
    refresh: bool = False,
    write: bool = True,
) -> dict[str, Any]:
    """Fetch index constituent weights and write one parquet per index.

    When ``trade_date`` is given, fetch that month's snapshot (use the latest
    trade_date <= requested day).  Otherwise fetch latest available snapshot.
    """
    client = client or TushareApiClient()
    base = Path(out_root) / INDEX_REL_DIR
    if write:
        base.mkdir(parents=True, exist_ok=True)
    stats: dict[str, Any] = {}
    for index_code in INDEX_CODES:
        latest: str | None = None
        if trade_date:
            dt = str(trade_date).replace("-", "")[:8]
            month_start = f"{dt[:6]}01"
            # if trade_date is not month-end, query the month containing it
            df = client.index_weight(
                index_code, month_start, dt, refresh=refresh
            )
            if len(df):
                df["trade_date"] = df["trade_date"].astype(str)
                latest = df["trade_date"].max()
                df = df[df["trade_date"] == latest].copy()
            else:
                df = pd.DataFrame(
                    columns=["index_code", "trade_date", "con_code", "weight"]
                )
        else:
            df, latest = client.latest_index_weight(
                index_code, refresh=refresh
            )
        out = pd.DataFrame(
            {
                "Symbol": df["con_code"].astype(str).str.upper()
                if len(df)
                else [],
                "Weight": pd.to_numeric(df["weight"], errors="coerce")
                if len(df)
                else [],
                "IndexCode": index_code,
            }
        )
        if len(out):
            out = out.sort_values("Symbol").reset_index(drop=True)
        if write:
            atomic_write_parquet(out, base / f"{index_code}.parquet")
        stats[index_code] = {
            "rows": int(len(out)),
            "weight_sum": round(float(out["Weight"].sum()), 4) if len(out) else 0.0,
            "snapshot_date": latest if len(df) else None,
        }
    return stats
