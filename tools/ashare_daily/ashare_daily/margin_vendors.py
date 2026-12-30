"""Read fresh vendor margin details and count securities, including ETFs."""

from __future__ import annotations

import numpy as np
import pandas as pd
import requests

import margin_update

from . import tushare_api

_TS_METRICS = {
    "rzye": "finance_balance",
    "rzmre": "finance_buy",
    "rqyl": "slo_volume",
}
_FIELDS = ("ts_code", "trade_date", *_TS_METRICS)


def _tushare(day: str, timeout: float) -> pd.DataFrame:
    # The standard API client caches even empty responses. A publication probe
    # must bypass both cache reads and writes on each observation.
    token = tushare_api._read_token()
    if not token:
        raise RuntimeError("Missing Tushare token")
    frames = []
    offset = 0
    for _ in range(10):
        response = requests.post(
            tushare_api.API_URL,
            json={
                "api_name": "margin_detail",
                "token": token,
                "params": {"trade_date": day, "offset": offset, "limit": 5000},
                "fields": ",".join(_FIELDS),
            },
            timeout=timeout,
            allow_redirects=False,
        )
        response.raise_for_status()
        if response.status_code != 200:
            raise RuntimeError("Unexpected Tushare HTTP status")
        payload = response.json()
        if not isinstance(payload, dict) or payload.get("code") != 0:
            # Never log the server message, which may echo request details.
            raise RuntimeError("Tushare margin_detail request rejected")
        data = payload.get("data")
        if not isinstance(data, dict):
            raise ValueError("Invalid Tushare response")
        fields, items, more = (
            data.get("fields"),
            data.get("items"),
            data.get("has_more"),
        )
        if (
            not isinstance(fields, list)
            or len(fields) != len(_FIELDS)
            or set(fields) != set(_FIELDS)
            or not isinstance(items, list)
            or not isinstance(more, bool)
            or (not items and (more or offset))
            or any(
                not isinstance(row, list) or len(row) != len(fields) for row in items
            )
        ):
            raise ValueError("Invalid Tushare margin page")
        frame = pd.DataFrame(items, columns=fields)
        if not frame.trade_date.eq(day).all():
            raise ValueError("Wrong Tushare margin date")
        frames.append(frame)
        # The API can return count=0 with thousands of items.
        if not more:
            break
        offset += len(items)
    else:
        raise ValueError("Incomplete Tushare margin response")
    return pd.concat(frames, ignore_index=True).rename(
        columns={"ts_code": "symbol", **_TS_METRICS}
    )


def probe_vendor(source: str, day: str, timeout: float = 8) -> dict[str, int]:
    """Return all three market counts. Invalid or truncated data raises."""
    day = margin_update._day(day)
    if source == "eastmoney":
        df = margin_update.fetch_margin(day, timeout=timeout)
    elif source == "tushare":
        df = _tushare(day, timeout)
    else:
        raise ValueError("Unknown margin vendor")

    counts = {"SH": 0, "SZ": 0, "BJ": 0}
    if df.empty:
        return counts
    symbols = df.symbol.astype(str)
    if (
        symbols.duplicated().any()
        or not symbols.str.fullmatch(r"\d{6}\.(SH|SZ|BJ)").all()
    ):
        raise ValueError("Duplicate or invalid margin symbol")
    values = (
        df[list(_TS_METRICS.values())]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(float)
    )
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid margin balance, buy amount or loan volume")
    totals = symbols.str.split(".").str[-1].value_counts()
    return {market: int(totals.get(market, 0)) for market in counts}
