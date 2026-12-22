"""EastMoney (东方财富) F10 / datacenter adapters for financial datasets.

Supported endpoints (no token required):
- NewFinanceAnalysis ``zcfzbAjaxNew`` / ``lrbAjaxNew`` / ``xjllbAjaxNew``
  (full statements, selectable report dates)
- NewFinanceAnalysis ``ZYZBAjaxNew`` (main financial indicators)
- datacenter ``RPT_F10_EH_HOLDERNUM`` (holder count)
- datacenter ``RPT_F10_EH_EQUITY`` (share structure changes)
- datacenter ``RPT_SHAREBONUS_DET`` (dividend / bonus plan)
- datacenter ``RPT_F10_BASIC_ORGINFO`` (company profile)

All responses are cached on disk under ``QM_FIN_CACHE_DIR/eastmoney``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from datetime import date
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import requests

from .fin_schema import (
    cache_dir,
    dataset_columns,
    load_eastmoney_mapping,
    normalize_symbol,
    symbol_from_digits,
    to_schema_dtypes,
)

log = logging.getLogger(__name__)

F10_BASE = "https://emweb.securities.eastmoney.com/PC_HSF10/NewFinanceAnalysis/"
DATACENTER_URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"

_STATEMENT_ENDPOINT = {
    "balance": "zcfzbAjaxNew",
    "income": "lrbAjaxNew",
    "cashflow": "xjllbAjaxNew",
}
_META_COLS = {
    "Symbol",
    "m_timetag",
    "m_anntime",
    "SECUCODE",
    "SECURITY_CODE",
    "SECURITY_NAME_ABBR",
    "ORG_CODE",
    "ORG_TYPE",
    "REPORT_DATE",
    "REPORT_TYPE",
    "REPORT_DATE_NAME",
    "SECURITY_TYPE_CODE",
    "NOTICE_DATE",
    "UPDATE_DATE",
    "CURRENCY",
}


def recent_report_dates(n: int = 12, as_of: date | None = None) -> list[str]:
    """Return recent quarter-end report dates (YYYY-MM-DD), newest first."""
    today = as_of or date.today()
    year, month = today.year, today.month
    end_month = ((month - 1) // 3) * 3
    if end_month == 0:
        year -= 1
        end_month = 12
    out: list[str] = []
    for _ in range(n):
        day = 31 if end_month in (3, 12) else 30
        out.append(f"{year:04d}-{end_month:02d}-{day:02d}")
        end_month -= 3
        if end_month <= 0:
            end_month = 12
            year -= 1
    return out


class EastMoneyClient:
    def __init__(
        self,
        cache_root: str | Path | None = None,
        *,
        timeout: float = 30.0,
        retries: int = 2,
        sleep_seconds: float = 0.2,
    ) -> None:
        self.cache_root = Path(cache_root) if cache_root else cache_dir() / "eastmoney"
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.retries = retries
        self.sleep_seconds = sleep_seconds
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
                "Referer": "https://data.eastmoney.com/",
            }
        )
        self._company_type_cache: dict[str, int] = {}

    def _cache_path(self, tag: str, key: str) -> Path:
        digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]
        folder = self.cache_root / tag
        folder.mkdir(parents=True, exist_ok=True)
        return folder / f"{digest}.json"

    def get_json(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        *,
        cache_tag: str,
        cache_key: str | None = None,
        refresh: bool = False,
    ) -> Any:
        key = cache_key or f"{url}?{sorted((params or {}).items())}"
        path = self._cache_path(cache_tag, key)
        if path.is_file() and not refresh:
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                log.warning("corrupt cache json, refetching: %s", path)
        last_exc: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                resp = self.session.get(url, params=params, timeout=self.timeout)
                resp.raise_for_status()
                data = resp.json()
                path.write_text(
                    json.dumps(data, ensure_ascii=False), encoding="utf-8"
                )
                return data
            except Exception as exc:  # network / json error
                last_exc = exc
                if attempt < self.retries:
                    time.sleep(self.sleep_seconds * (attempt + 1))
        raise RuntimeError(f"EastMoney request failed: {url} params={params}") from last_exc

    @staticmethod
    def _market_code(symbol: str) -> str:
        symbol = normalize_symbol(symbol)
        code, suffix = symbol.split(".")
        return f"{suffix}{code}"

    def detect_company_type(self, symbol: str, *, refresh: bool = False) -> int:
        symbol = normalize_symbol(symbol)
        if symbol in self._company_type_cache:
            return self._company_type_cache[symbol]
        try:
            raw = self.fetch_main_indicators_raw(symbol, refresh=refresh)
            org_type = ""
            if len(raw) and "ORG_TYPE" in raw.columns:
                org_type = str(raw["ORG_TYPE"].dropna().iloc[0])
        except Exception:  # pragma: no cover - fallback below
            org_type = ""
        if "银行" in org_type:
            ctype = 3
        elif "证券" in org_type:
            ctype = 1
        elif "保险" in org_type:
            ctype = 2
        else:
            ctype = 4
        self._company_type_cache[symbol] = ctype
        return ctype

    def _fetch_f10_statement_type(
        self,
        symbol: str,
        endpoint: str,
        dates: list[str],
        ctype: int,
        *,
        refresh: bool = False,
    ) -> list[dict[str, Any]]:
        """Fetch F10 statement rows; the endpoint returns at most 5 dates/call."""
        all_rows: list[dict[str, Any]] = []
        for start in range(0, len(dates), 5):
            chunk = dates[start : start + 5]
            params = {
                "companyType": ctype,
                "reportDateType": 0,
                "reportType": 1,
                "dates": ",".join(chunk),
                "code": self._market_code(symbol),
            }
            payload = self.get_json(
                F10_BASE + endpoint,
                params,
                cache_tag="f10_statements",
                cache_key=f"{endpoint}|{ctype}|{params['code']}|{params['dates']}",
                refresh=refresh,
            )
            data = payload.get("data") if isinstance(payload, dict) else None
            if isinstance(data, list):
                all_rows.extend(row for row in data if isinstance(row, dict))
        return all_rows

    def fetch_statement_raw(
        self,
        symbol: str,
        statement: str,
        report_dates: str | Iterable[str] | None = None,
        *,
        company_type: int | None = None,
        refresh: bool = False,
    ) -> pd.DataFrame:
        endpoint = _STATEMENT_ENDPOINT.get(statement)
        if endpoint is None:
            raise KeyError(f"unsupported EastMoney statement: {statement}")
        symbol = normalize_symbol(symbol)
        if report_dates is None:
            dates = recent_report_dates(12)
        elif isinstance(report_dates, str):
            dates = [report_dates]
        else:
            dates = [str(d) for d in report_dates]
        dates = [d.replace("/", "-") for d in dates]
        ctype = company_type or self.detect_company_type(symbol, refresh=refresh)
        rows = self._fetch_f10_statement_type(
            symbol, endpoint, dates, ctype, refresh=refresh
        )
        tried = {ctype}
        if not rows:
            for fallback in (4, 3, 1, 2):
                if fallback in tried:
                    continue
                tried.add(fallback)
                rows = self._fetch_f10_statement_type(
                    symbol, endpoint, dates, fallback, refresh=refresh
                )
                if rows:
                    self._company_type_cache[symbol] = fallback
                    break
        if not rows:
            return pd.DataFrame()
        raw = pd.DataFrame(rows)
        raw = self._normalize_f10_frame(raw)
        return raw

    @staticmethod
    def _normalize_f10_frame(raw: pd.DataFrame) -> pd.DataFrame:
        out = raw.copy()
        if "SECUCODE" in out.columns:
            out["Symbol"] = out["SECUCODE"].astype(str).str.upper()
        if "REPORT_DATE" in out.columns:
            out["m_timetag"] = (
                out["REPORT_DATE"].astype(str).str.slice(0, 10).str.replace("-", "")
            )
        if "NOTICE_DATE" in out.columns:
            out["m_anntime"] = (
                out["NOTICE_DATE"].astype(str).str.slice(0, 10).str.replace("-", "")
            )
        return out

    def fetch_statement(
        self,
        symbol: str,
        statement: str,
        report_dates: str | Iterable[str] | None = None,
        *,
        refresh: bool = False,
    ) -> pd.DataFrame:
        symbol = normalize_symbol(symbol)
        if report_dates is None:
            requested = recent_report_dates(12)
        elif isinstance(report_dates, str):
            requested = [report_dates]
        else:
            requested = [str(d) for d in report_dates]
        requested = [d.replace("/", "-") for d in requested]
        fetch_dates = list(requested)
        if statement == "income":
            prev = {d for d in (_prev_quarter_date(x) for x in requested) if d}
            fetch_dates = sorted(set(fetch_dates) | prev, reverse=True)
        raw = self.fetch_statement_raw(
            symbol, statement, fetch_dates, refresh=refresh
        )
        if raw.empty:
            return pd.DataFrame(columns=dataset_columns(statement))
        sq_frame = None
        if statement == "income":
            cfg = load_eastmoney_mapping()
            col_map = (
                cfg.get("f10_statements", {})
                .get("income", {})
                .get("columns", {})
            )
            cols = [
                spec["em_col"]
                for spec in col_map.values()
                if isinstance(spec, dict) and spec.get("mode") == "sq"
            ]
            sq_frame = _to_single_quarter_em(raw, value_cols=cols) if cols else None
        out = to_official_statement(
            raw, statement, single_quarter_frame=sq_frame
        )
        requested_ymd = {d.replace("-", "") for d in requested}
        if len(out):
            out = out[out["m_timetag"].isin(requested_ymd)].reset_index(drop=True)
        return out

    def fetch_main_indicators_raw(
        self, symbol: str, *, refresh: bool = False
    ) -> pd.DataFrame:
        symbol = normalize_symbol(symbol)
        params = {"type": 0, "code": self._market_code(symbol)}
        payload = self.get_json(
            F10_BASE + "ZYZBAjaxNew",
            params,
            cache_tag="f10_indicators",
            cache_key=f"{params['code']}",
            refresh=refresh,
        )
        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, list) or not data:
            return pd.DataFrame()
        return self._normalize_f10_frame(pd.DataFrame(data))

    def fetch_main_indicators(self, symbol: str, *, refresh: bool = False) -> pd.DataFrame:
        raw = self.fetch_main_indicators_raw(symbol, refresh=refresh)
        if raw.empty:
            return pd.DataFrame(columns=dataset_columns("pershare_index"))
        return to_official_indicators(raw)

    def _fetch_datacenter(
        self,
        report_name: str,
        *,
        filt: str | None = None,
        page_size: int = 500,
        sort_columns: str | None = None,
        sort_types: int | None = None,
        refresh: bool = False,
        cache_tag: str = "datacenter",
    ) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        page = 1
        while True:
            params: dict[str, Any] = {
                "reportName": report_name,
                "columns": "ALL",
                "pageNumber": page,
                "pageSize": page_size,
            }
            if filt:
                params["filter"] = filt
            if sort_columns:
                params["sortColumns"] = sort_columns
                params["sortTypes"] = sort_types if sort_types is not None else -1
            key = f"{report_name}|{filt}|{sort_columns}|{page_size}|{page}"
            payload = self.get_json(
                DATACENTER_URL,
                params,
                cache_tag=cache_tag,
                cache_key=key,
                refresh=refresh,
            )
            result = payload.get("result") if isinstance(payload, dict) else None
            data = (result or {}).get("data") or []
            if not data:
                break
            rows.extend(data)
            pages = int((result or {}).get("pages") or 1)
            if page >= pages:
                break
            page += 1
        if not rows:
            return pd.DataFrame()
        raw = pd.DataFrame(rows)
        out = raw.copy()
        if "SECUCODE" in out.columns:
            out["Symbol"] = out["SECUCODE"].astype(str).str.upper()
        elif "SECURITY_CODE" in out.columns:
            out["Symbol"] = out["SECURITY_CODE"].map(symbol_from_digits)
        return out

    def fetch_holder_num(self, symbol: str, *, refresh: bool = False) -> pd.DataFrame:
        symbol = normalize_symbol(symbol)
        raw = self._fetch_datacenter(
            "RPT_F10_EH_HOLDERNUM",
            filt=f'(SECURITY_CODE="{symbol[:6]}")',
            sort_columns="END_DATE",
            sort_types=-1,
            refresh=refresh,
            cache_tag="f10_holdernum",
        )
        if raw.empty:
            return pd.DataFrame(columns=dataset_columns("holder_num"))
        raw["m_timetag"] = raw["END_DATE"].astype(str).str.slice(0, 10).str.replace("-", "")
        raw["m_anntime"] = (
            raw["NOTICE_DATE"].astype(str).str.slice(0, 10).str.replace("-", "")
            if "NOTICE_DATE" in raw.columns
            else raw["m_timetag"]
        )
        raw = raw[raw["m_timetag"].str[4:].isin(["0331", "0630", "0930", "1231"])]
        raw = raw.drop_duplicates(["Symbol", "m_timetag"], keep="first")
        out = pd.DataFrame(
            {
                "Symbol": raw["Symbol"],
                "m_timetag": raw["m_timetag"],
                "m_anntime": raw["m_anntime"],
                "holder_num": pd.to_numeric(
                    raw.get("HOLDER_TOTAL_NUM"), errors="coerce"
                ),
            }
        )
        for col in dataset_columns("holder_num"):
            if col not in out.columns:
                out[col] = np.nan
        return to_schema_dtypes(out, "holder_num")

    def fetch_equity_changes(self, symbol: str, *, refresh: bool = False) -> pd.DataFrame:
        symbol = normalize_symbol(symbol)
        raw = self._fetch_datacenter(
            "RPT_F10_EH_EQUITY",
            filt=f'(SECURITY_CODE="{symbol[:6]}")',
            sort_columns="END_DATE",
            sort_types=-1,
            refresh=refresh,
            cache_tag="f10_equity",
        )
        if raw.empty:
            return pd.DataFrame(columns=dataset_columns("capital"))
        raw["m_timetag"] = raw["END_DATE"].astype(str).str.slice(0, 10).str.replace("-", "")
        raw["m_anntime"] = (
            raw["NOTICE_DATE"].astype(str).str.slice(0, 10).str.replace("-", "")
            if "NOTICE_DATE" in raw.columns
            else raw["m_timetag"]
        )
        out = pd.DataFrame(
            {
                "Symbol": raw["Symbol"],
                "m_timetag": raw["m_timetag"],
                "m_anntime": raw["m_anntime"],
                "total_capital": pd.to_numeric(raw.get("TOTAL_SHARES"), errors="coerce"),
                "circulating_capital": pd.to_numeric(
                    raw.get("UNLIMITED_SHARES"), errors="coerce"
                ),
                "restrict_circulating_capital": pd.to_numeric(
                    raw.get("LIMITED_SHARES"), errors="coerce"
                ),
                "circulating_b_shares": pd.to_numeric(
                    raw.get("B_FREE_SHARE"), errors="coerce"
                ),
                "circulating_h_shares": pd.to_numeric(
                    raw.get("H_FREE_SHARE"), errors="coerce"
                ),
                "free_float_shares": pd.to_numeric(
                    raw.get("FREELIQCI_SHARES"), errors="coerce"
                ),
            }
        )
        return to_schema_dtypes(out, "capital")

    def fetch_dividends(self, symbol: str, *, refresh: bool = False) -> pd.DataFrame:
        symbol = normalize_symbol(symbol)
        raw = self._fetch_datacenter(
            "RPT_SHAREBONUS_DET",
            filt=f'(SECURITY_CODE="{symbol[:6]}")',
            sort_columns="REPORT_DATE",
            sort_types=-1,
            refresh=refresh,
            cache_tag="f10_dividend",
        )
        if raw.empty or "EX_DIVIDEND_DATE" not in raw.columns:
            return pd.DataFrame(
                columns=[
                    "time",
                    "type",
                    "interest",
                    "allotPrice",
                    "stockBonus",
                    "allotment",
                    "Symbol",
                    "adj_factor",
                ]
            )
        raw = raw[raw["EX_DIVIDEND_DATE"].notna()].copy()
        if raw.empty:
            return pd.DataFrame()
        times = pd.to_datetime(
            raw["EX_DIVIDEND_DATE"].astype(str).str.slice(0, 10), errors="coerce"
        )
        interest = pd.to_numeric(raw.get("PRETAX_BONUS_RMB"), errors="coerce")
        stock_bonus = pd.to_numeric(raw.get("BONUS_IT_RATIO"), errors="coerce")
        out = pd.DataFrame(
            {
                "time": times,
                "type": "1",
                "interest": interest.fillna(0.0),
                "allotPrice": np.nan,
                "stockBonus": stock_bonus.fillna(0.0),
                "allotment": np.nan,
                "Symbol": raw["Symbol"],
                "adj_factor": np.nan,
            }
        )
        return out.dropna(subset=["time"]).sort_values(["Symbol", "time"]).reset_index(
            drop=True
        )

    def fetch_company_profile(self, symbol: str, *, refresh: bool = False) -> pd.DataFrame:
        symbol = normalize_symbol(symbol)
        return self._fetch_datacenter(
            "RPT_F10_BASIC_ORGINFO",
            filt=f'(SECURITY_CODE="{symbol[:6]}")',
            refresh=refresh,
            cache_tag="f10_profile",
        )

    def fetch_announcements_for_period(
        self,
        report_date: str,
        statement: str = "income",
        *,
        refresh: bool = False,
    ) -> pd.DataFrame:
        """Bulk fetch NOTICE_DATE for one report date from RPT_DMSK_FN_*."""
        report_name = {
            "balance": "RPT_DMSK_FN_BALANCE",
            "income": "RPT_DMSK_FN_INCOME",
            "cashflow": "RPT_DMSK_FN_CASHFLOW",
        }[statement]
        ymd = report_date.replace("-", "")
        em_date = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:8]}"
        raw = self._fetch_datacenter(
            report_name,
            filt=f"(REPORT_DATE='{em_date}')",
            sort_columns="SECURITY_CODE",
            sort_types=1,
            refresh=refresh,
            cache_tag=f"bulk_{statement}",
        )
        if raw.empty:
            return pd.DataFrame(columns=["Symbol", "m_timetag", "m_anntime"])
        out = pd.DataFrame(
            {
                "Symbol": raw["SECUCODE"].astype(str).str.upper(),
                "m_timetag": ymd,
                "m_anntime": raw["NOTICE_DATE"]
                .astype(str)
                .str.slice(0, 10)
                .str.replace("-", ""),
            }
        )
        return out.drop_duplicates(["Symbol", "m_timetag"], keep="last")


def _prev_quarter_date(report_date: str) -> str | None:
    """Return previous quarter-end date (YYYY-MM-DD) for income conversion."""
    text = report_date.replace("/", "-")
    if len(text) != 10:
        return None
    year, month, day = text[:4], int(text[5:7]), text[8:10]
    mapping = {
        3: (year, 12, 31, -1),
        6: (year, 3, 31, 0),
        9: (year, 6, 30, 0),
        12: (year, 9, 30, 0),
    }
    if month not in mapping:
        return None
    y, m, d, delta = mapping[month]
    if delta:
        y = f"{int(y) + delta:04d}"
    return f"{y}-{m:02d}-{d:02d}"


def _to_single_quarter_em(
    raw: pd.DataFrame, value_cols: list[str] | None = None
) -> pd.DataFrame:
    data = raw.sort_values(["Symbol", "m_timetag"]).reset_index(drop=True)
    if value_cols is None:
        flow_cols = [
            c
            for c in data.columns
            if c not in _META_COLS
            and pd.api.types.is_numeric_dtype(data[c])
            and not str(c).endswith(("_YOY", "_QOQ"))
        ]
    else:
        flow_cols = [c for c in value_cols if c in data.columns]
    if not flow_cols:
        return data
    lookup = data.set_index(["Symbol", "m_timetag"])
    prev_period = {"0630": "0331", "0930": "0630", "1231": "0930"}
    out = data.copy()
    for idx, row in data.iterrows():
        end_date = str(row["m_timetag"])
        prev_mmdd = prev_period.get(end_date[4:])
        if prev_mmdd is None:
            continue
        key = (row["Symbol"], end_date[:4] + prev_mmdd)
        if key not in lookup.index:
            continue
        prev = lookup.loc[key]
        if isinstance(prev, pd.DataFrame):
            prev = prev.iloc[-1]
        for col in flow_cols:
            val, pval = row[col], prev[col]
            if pd.notna(val) and pd.notna(pval):
                out.at[idx, col] = float(val) - float(pval)
    return out


def to_official_statement(
    raw: pd.DataFrame,
    statement: str,
    mapping_cfg: dict[str, Any] | None = None,
    *,
    single_quarter_frame: pd.DataFrame | None = None,
) -> pd.DataFrame:
    cfg_all = mapping_cfg or load_eastmoney_mapping()
    col_map = (
        cfg_all.get("f10_statements", {})
        .get(statement, {})
        .get("columns", {})
    )
    out = pd.DataFrame(
        {
            "Symbol": raw["Symbol"].astype(str),
            "m_timetag": raw["m_timetag"].astype(str),
            "m_anntime": raw["m_anntime"].astype(str)
            if "m_anntime" in raw.columns
            else raw["m_timetag"].astype(str),
        }
    )
    sq_by_key = None
    if single_quarter_frame is not None and len(single_quarter_frame):
        sq_by_key = single_quarter_frame.set_index(["Symbol", "m_timetag"])
    for official_col, spec in col_map.items():
        em_col = spec.get("em_col") if isinstance(spec, dict) else str(spec)
        mode = spec.get("mode", "raw") if isinstance(spec, dict) else "raw"
        if mode == "sq" and sq_by_key is not None:
            keys = list(zip(out["Symbol"], out["m_timetag"]))
            if em_col in sq_by_key.columns:
                sq_map = sq_by_key[em_col]
                values = [sq_map.get(key, np.nan) for key in keys]
            else:
                values = [np.nan] * len(keys)
            out[official_col] = pd.to_numeric(pd.Series(values), errors="coerce")
        elif em_col in raw.columns:
            out[official_col] = pd.to_numeric(raw[em_col], errors="coerce")
    for col in dataset_columns(statement):
        if col not in out.columns:
            out[col] = np.nan
    return to_schema_dtypes(out, statement)


_INDICATOR_MAP = {
    "EPSJB": "s_fa_eps_basic",
    "EPSKCJB": "s_fa_eps_deducted",
    "BPS": "s_fa_bps",
    "MGZBGJ": "s_fa_surpluscapitalps",
    "MGWFPLR": "s_fa_undistributedps",
    "MGJYXJJE": "s_fa_ocfps",
    "ROEJQ": "s_fa_weighted_roe",
    "TOTALOPERATEREVETZ": "inc_revenue_rate",
    "PARENTNETPROFITTZ": "inc_net_profit_rate",
    "ZCFZL": "gear_ratio",
    "XSJLL": "net_profit_margin",
    "XSMLL": "gross_margin",
    "LD": "current_ratio",
    "SD": "quick_ratio",
    "QYCS": "equity_multiplier",
    "KCFJCXSYJLR": "deducted_net_profit_2",
}


def to_official_indicators(raw: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "Symbol": raw["Symbol"].astype(str),
            "m_timetag": raw["m_timetag"].astype(str),
            "m_anntime": raw["m_anntime"].astype(str)
            if "m_anntime" in raw.columns
            else raw["m_timetag"].astype(str),
        }
    )
    for em_col, official_col in _INDICATOR_MAP.items():
        if em_col in raw.columns:
            out[official_col] = pd.to_numeric(raw[em_col], errors="coerce")
    for col in dataset_columns("pershare_index"):
        if col not in out.columns:
            out[col] = np.nan
    return to_schema_dtypes(out, "pershare_index")


def merge_capital_sources(
    tdx_period_df: pd.DataFrame,
    em_equity_df: pd.DataFrame,
    *,
    start_date: str = "20160101",
) -> pd.DataFrame:
    """Merge TDX report-period capital rows with EM share-change events.

    TDX gpcw provides exact report-period values; EastMoney ``RPT_F10_EH_EQUITY``
    supplies intra-period share-change events.  When dates overlap the TDX row
    wins (matches official QuantDB values).
    """
    keys = ["Symbol", "m_timetag"]
    tdx = tdx_period_df.copy()
    em = em_equity_df.copy()
    if len(em):
        em = em[em["m_timetag"].astype(str) >= start_date]
        em = em.drop_duplicates(keys, keep="last")
    tdx_keys = set(zip(tdx["Symbol"], tdx["m_timetag"].astype(str)))
    if len(em):
        mask = [
            (sym, str(dt)) not in tdx_keys
            for sym, dt in zip(em["Symbol"], em["m_timetag"])
        ]
        extra = em[mask] if len(em) else em
    else:
        extra = em
    merged = pd.concat([tdx, extra], ignore_index=True)
    merged = merged.drop_duplicates(keys, keep="first")
    merged = merged.sort_values(keys).reset_index(drop=True)
    return to_schema_dtypes(merged, "capital")
