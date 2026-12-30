"""Tushare Pro HTTP API client with disk cache (token read from env/.env)."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from .fin_schema import REPO_ROOT, cache_dir

log = logging.getLogger(__name__)
API_URL = "https://api.tushare.pro"


def _read_token() -> str:
    token = os.getenv("TUSHARE_TOKEN", "").strip()
    if token:
        return token
    env_path = REPO_ROOT / ".env"
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            if key.strip() == "TUSHARE_TOKEN":
                return value.strip().strip('"').strip("'")
    raise RuntimeError("TUSHARE_TOKEN not found in environment or .env")


class TushareApiClient:
    def __init__(
        self,
        cache_root: str | Path | None = None,
        *,
        timeout: float = 60.0,
        retries: int = 2,
        offline: bool = False,
    ) -> None:
        self.cache_root = Path(cache_root) if cache_root else cache_dir() / "tushare_api"
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.retries = retries
        self.offline = offline
        if offline:
            try:
                self._token = _read_token()
            except RuntimeError:
                self._token = ""
        else:
            self._token = _read_token()
        self.session = requests.Session()

    def _cache_path(self, api_name: str, key: str) -> Path:
        digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]
        return self.cache_root / f"{api_name}_{digest}.parquet"

    def query(
        self,
        api_name: str,
        params: dict[str, Any] | None = None,
        fields: str = "",
        *,
        refresh: bool = False,
    ) -> pd.DataFrame:
        params = params or {}
        key = json.dumps(
            {"api_name": api_name, "params": params, "fields": fields},
            sort_keys=True,
            ensure_ascii=False,
        )
        path = self._cache_path(api_name, key)
        if path.is_file() and (not refresh or self.offline):
            return pd.read_parquet(path)
        if self.offline and not path.is_file():
            raise RuntimeError(f"offline mode: no cached Tushare response for {api_name}")
        payload = {
            "api_name": api_name,
            "token": self._token,
            "params": params,
            "fields": fields,
        }
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                resp = self.session.post(API_URL, json=payload, timeout=self.timeout)
                data = resp.json()
                if data.get("code") != 0:
                    msg = str(data.get("msg") or "")
                    if "每分钟" in msg or "频" in msg:
                        time.sleep(2 + attempt)
                        continue
                    raise RuntimeError(f"Tushare {api_name} error: {msg[:200]}")
                inner = data.get("data") or {}
                frame = pd.DataFrame(
                    inner.get("items") or [], columns=inner.get("fields") or []
                )
                frame.to_parquet(path, index=False)
                return frame
            except RuntimeError:
                raise
            except Exception as exc:  # pragma: no cover - network
                last_error = exc
                time.sleep(1 + attempt)
        raise RuntimeError(f"Tushare {api_name} request failed: {last_error}")

    def daily_basic(
        self, trade_date: str, *, refresh: bool = False
    ) -> pd.DataFrame:
        date = str(trade_date).replace("-", "")[:8]
        return self.query(
            "daily_basic",
            {"trade_date": date},
            fields=(
                "ts_code,trade_date,close,turnover_rate,turnover_rate_f,"
                "volume_ratio,pe,pe_ttm,pb,ps,ps_ttm,dv_ratio,dv_ttm,"
                "total_share,float_share,free_share,total_mv,circ_mv"
            ),
            refresh=refresh,
        )

    def bak_daily(self, trade_date: str, *, refresh: bool = False) -> pd.DataFrame:
        date = str(trade_date).replace("-", "")[:8]
        return self.query(
            "bak_daily",
            {"trade_date": date},
            fields=(
                "ts_code,trade_date,name,pct_change,close,change,open,high,low,"
                "pre_close,vol_ratio,turn_over,swing,vol,amount,total_share,"
                "float_share,pe,industry,area,float_mv,total_mv"
            ),
            refresh=refresh,
        )

    def index_weight(
        self,
        index_code: str,
        start_date: str,
        end_date: str,
        *,
        refresh: bool = False,
    ) -> pd.DataFrame:
        return self.query(
            "index_weight",
            {
                "index_code": index_code,
                "start_date": start_date,
                "end_date": end_date,
            },
            fields="index_code,trade_date,con_code,weight",
            refresh=refresh,
        )

    def latest_index_weight(
        self,
        index_code: str,
        *,
        as_of: str | None = None,
        refresh: bool = False,
    ) -> tuple[pd.DataFrame, str]:
        """Fetch the latest monthly ``index_weight`` snapshot up to ``as_of``."""
        end = pd.Timestamp(as_of or pd.Timestamp.today().strftime("%Y%m%d"))
        # Query whole months to share cache entries, then apply the point-in-time
        # cutoff. A month-end response may postdate a historical replay.
        for offset in range(6):
            month = end.to_period("M") - offset
            try:
                df = self.index_weight(
                    index_code,
                    month.start_time.strftime("%Y%m%d"),
                    month.end_time.strftime("%Y%m%d"),
                    refresh=refresh and not self.offline,
                )
            except RuntimeError as exc:
                if self.offline and "no cached Tushare response" in str(exc):
                    continue
                raise
            if len(df):
                dates = df["trade_date"].astype(str)
                eligible = dates[dates <= end.strftime("%Y%m%d")]
                if eligible.empty:
                    continue
                latest = eligible.max()
                snap = df[dates == latest].copy()
                return snap, latest
        return pd.DataFrame(columns=["index_code", "trade_date", "con_code", "weight"]), ""

    def fund_daily(
        self, trade_date: str, *, refresh: bool = False
    ) -> pd.DataFrame:
        date = str(trade_date).replace("-", "")[:8]
        return self.query(
            "fund_daily",
            {"trade_date": date},
            fields=(
                "ts_code,trade_date,open,high,low,close,pre_close,"
                "change,pct_chg,vol,amount"
            ),
            refresh=refresh,
        )

    def fund_basic(self, *, refresh: bool = False) -> pd.DataFrame:
        return self.query(
            "fund_basic",
            {"market": "E"},
            fields="ts_code,name,management,found_date,list_date,market,fund_type,status",
            refresh=refresh,
        )

    def trade_calendar(
        self,
        start_date: str,
        end_date: str,
        *,
        exchange: str = "SSE",
        refresh: bool = False,
    ) -> pd.DataFrame:
        return self.query(
            "trade_cal",
            {
                "exchange": exchange,
                "start_date": str(start_date).replace("-", "")[:8],
                "end_date": str(end_date).replace("-", "")[:8],
            },
            fields="exchange,cal_date,is_open,pretrade_date",
            refresh=refresh,
        )

    def new_share(self, *, refresh: bool = False) -> pd.DataFrame:
        """Fetch IPO issue prices (Tushare ``new_share`` starts around 2010)."""
        year = pd.Timestamp.today().year
        frames = []
        for y in range(2010, year + 1):
            df = self.query(
                "new_share",
                {"start_date": f"{y}0101", "end_date": f"{y}1231"},
                fields="ts_code,name,ipo_date,price",
                refresh=refresh,
            )
            if len(df):
                frames.append(df)
        if not frames:
            return pd.DataFrame(columns=["ts_code", "name", "ipo_date", "price"])
        out = pd.concat(frames, ignore_index=True)
        out["ts_code"] = out["ts_code"].astype(str).str.upper()
        out = out.sort_values(["ts_code", "ipo_date"]).drop_duplicates(
            "ts_code", keep="last"
        )
        return out

    def active_cb_underlyings(self, *, refresh: bool = False) -> set[str]:
        """Return A-share codes with an active convertible bond."""
        df = self.query(
            "cb_basic",
            {},
            fields="ts_code,bond_short_name,stk_code,list_date,delist_date",
            refresh=refresh,
        )
        if not len(df):
            return set()
        active = df[
            df["delist_date"].isna()
            | (df["delist_date"].astype(str).str.strip() == "")
        ]
        return {
            str(code).upper()
            for code in active["stk_code"].dropna()
            if str(code).strip()
        }
