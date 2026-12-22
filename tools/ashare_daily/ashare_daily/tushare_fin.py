"""Adapters for local Tushare Pro parquet data (``D:\\tushare-data``).

The local cache contains recent VIP statement snapshots plus trade calendar and
basic company tables.  Statement adapters map the overlapping columns into the
official QuantDB legacy schema; coverage is intentionally partial and gaps stay
NaN so callers can distinguish "source does not cover" from real zeros.

Note: QuantDB ``income`` stores single-quarter flow values while Tushare CVIP
income statements are year-to-date cumulative.  The income adapter subtracts
the prior quarter within the same fiscal year before applying the column map.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .fin_schema import (
    dataset_columns,
    load_tushare_mapping,
    normalize_symbol,
    to_schema_dtypes,
)

log = logging.getLogger(__name__)

DEFAULT_TUSHARE_DIR = Path(r"D:\tushare-data")

_TS_FILES = {
    "balance": "balancesheet_vip/balancesheet_vip.parquet",
    "income": "income_vip/income_vip.parquet",
    "cashflow": "cashflow_vip/cashflow_vip.parquet",
    "pershare_index": "fina_indicator_vip/fina_indicator_vip.parquet",
    "per_share": "fina_indicator_vip/fina_indicator_vip.parquet",
    "holder_num": "stk_holdernumber/stk_holdernumber.parquet",
}

_META_COLS = {
    "ts_code",
    "ann_date",
    "f_ann_date",
    "end_date",
    "report_type",
    "comp_type",
    "end_type",
    "update_flag",
}


def _read_parquet(root: Path, relative: str) -> pd.DataFrame:
    path = root / relative
    if not path.is_file():
        raise FileNotFoundError(f"Tushare local file not found: {path}")
    return pd.read_parquet(path)


def _norm_date_series(series: pd.Series) -> pd.Series:
    return series.astype(str).str.replace(r"\D", "", regex=True).str[:8]


def _dedupe_ts(df: pd.DataFrame) -> pd.DataFrame:
    """Keep one row per (ts_code, end_date), preferring the updated filing."""
    df = df.copy()
    df["end_date"] = _norm_date_series(df["end_date"])
    for col in ("ann_date", "f_ann_date"):
        if col in df.columns:
            df[col] = _norm_date_series(df[col])
    sort_cols = [
        c for c in ("update_flag", "f_ann_date", "ann_date") if c in df.columns
    ]
    if sort_cols:
        df = df.sort_values(["ts_code", "end_date", *sort_cols])
    else:
        df = df.sort_values(["ts_code", "end_date"])
    return df.drop_duplicates(["ts_code", "end_date"], keep="last").reset_index(
        drop=True
    )


def _single_quarter_flows(df: pd.DataFrame, flow_cols: list[str]) -> pd.DataFrame:
    """Convert year-to-date income items to single-quarter values."""
    data = df.sort_values(["ts_code", "end_date"]).reset_index(drop=True)
    lookup = data.set_index(["ts_code", "end_date"])
    prev_period = {"0630": "0331", "0930": "0630", "1231": "0930"}
    out = data.copy()
    for idx, row in data.iterrows():
        end_date = str(row["end_date"])
        mmdd = end_date[4:]
        prev_mmdd = prev_period.get(mmdd)
        if prev_mmdd is None:
            continue
        key = (row["ts_code"], end_date[:4] + prev_mmdd)
        if key not in lookup.index:
            continue
        prev = lookup.loc[key]
        if isinstance(prev, pd.DataFrame):
            prev = prev.iloc[-1]
        for col in flow_cols:
            if col in data.columns and pd.notna(row[col]) and pd.notna(prev[col]):
                out.at[idx, col] = float(row[col]) - float(prev[col])
    return out


def normalize_tushare_statement(
    dataset: str,
    raw: pd.DataFrame,
    mapping_cfg: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Map a raw Tushare VIP table to QuantDB legacy schema (partial columns)."""
    cfg_all = mapping_cfg or load_tushare_mapping()
    cfg = cfg_all["datasets"].get(dataset, {})
    col_map: dict[str, dict[str, Any]] = cfg.get("columns", {})
    data = _dedupe_ts(raw)
    sq_cols = cfg.get("single_quarter_cols") or []
    if sq_cols:
        data = _single_quarter_flows(data, [c for c in sq_cols if c in data.columns])

    n = len(data)
    out = pd.DataFrame(
        {
            "Symbol": data["ts_code"].map(normalize_symbol).astype("string"),
            "m_timetag": data["end_date"].astype("string"),
        }
    )
    if "f_ann_date" in data.columns:
        ann = data["f_ann_date"]
    else:
        ann = pd.Series([None] * n, index=data.index)
    if "ann_date" in data.columns:
        ann = ann.where(ann.notna() & (ann.astype(str) != "None"), data["ann_date"])
    out["m_anntime"] = ann.astype("string")
    for official_col, spec in col_map.items():
        ts_col = spec.get("ts_col") if isinstance(spec, dict) else str(spec)
        if ts_col in data.columns:
            out[official_col] = pd.to_numeric(data[ts_col], errors="coerce")
    for col in dataset_columns(dataset):
        if col not in out.columns:
            out[col] = np.nan
    return to_schema_dtypes(out, dataset)


def load_tushare_dataset(
    dataset: str,
    root: str | Path = DEFAULT_TUSHARE_DIR,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    mapping_cfg: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    root_path = Path(root)
    if dataset == "holder_num":
        return _load_holder_number(root_path, start_date, end_date)
    rel = _TS_FILES.get(dataset)
    if rel is None:
        raise KeyError(f"unsupported Tushare financial dataset: {dataset}")
    raw = _read_parquet(root_path, rel)
    if "end_date" not in raw.columns:
        raise KeyError(f"Tushare table for {dataset} missing end_date")
    raw = raw.copy()
    raw["end_date"] = _norm_date_series(raw["end_date"])
    if start_date:
        raw = raw[raw["end_date"] >= _norm_date_series(pd.Series([start_date]))[0]]
    if end_date:
        raw = raw[raw["end_date"] <= _norm_date_series(pd.Series([end_date]))[0]]
    df = normalize_tushare_statement(dataset, raw, mapping_cfg)
    stats = {
        "source": "tushare_local",
        "dataset": dataset,
        "rows": int(len(df)),
        "symbols": int(df["Symbol"].nunique()) if len(df) else 0,
        "partial": True,
        "start": str(df["m_timetag"].min()) if len(df) else None,
        "end": str(df["m_timetag"].max()) if len(df) else None,
    }
    return df, stats


def _load_holder_number(
    root: Path,
    start_date: str | None,
    end_date: str | None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    rel = _TS_FILES["holder_num"]
    raw = _read_parquet(root, rel)
    raw = raw.copy()
    raw["end_date"] = _norm_date_series(raw["end_date"])
    raw["ann_date"] = _norm_date_series(raw["ann_date"])
    if start_date:
        raw = raw[raw["end_date"] >= _norm_date_series(pd.Series([start_date]))[0]]
    if end_date:
        raw = raw[raw["end_date"] <= _norm_date_series(pd.Series([end_date]))[0]]
    raw = raw.sort_values(["ts_code", "end_date", "ann_date"]).drop_duplicates(
        ["ts_code", "end_date"], keep="last"
    )
    out = pd.DataFrame(
        {
            "Symbol": raw["ts_code"].map(normalize_symbol).astype("string"),
            "m_timetag": raw["end_date"].astype("string"),
            "m_anntime": raw["ann_date"].astype("string"),
            "holder_num": pd.to_numeric(raw["holder_num"], errors="coerce"),
        }
    )
    for col in dataset_columns("holder_num"):
        if col not in out.columns:
            out[col] = np.nan
    out = to_schema_dtypes(out, "holder_num")
    stats = {
        "source": "tushare_local",
        "dataset": "holder_num",
        "rows": int(len(out)),
        "symbols": int(out["Symbol"].nunique()) if len(out) else 0,
        "partial": True,
        "start": str(out["m_timetag"].min()) if len(out) else None,
        "end": str(out["m_timetag"].max()) if len(out) else None,
    }
    return out, stats


def load_trade_calendar(
    root: str | Path = DEFAULT_TUSHARE_DIR,
    *,
    start_date: str = "20160104",
    end_date: str = "20261231",
    exchange: str = "SSE",
) -> pd.DataFrame:
    """Return official-shaped trading calendar from Tushare local trade_cal."""
    df = _read_parquet(Path(root), "trade_cal/trade_cal.parquet")
    df = df.copy()
    df["cal_date"] = _norm_date_series(df["cal_date"])
    if "exchange" in df.columns and (df["exchange"] == exchange).any():
        df = df[df["exchange"] == exchange]
    df = df[(df["cal_date"] >= _norm_date_series(pd.Series([start_date]))[0])]
    df = df[(df["cal_date"] <= _norm_date_series(pd.Series([end_date]))[0])]
    if "is_open" in df.columns:
        df = df[pd.to_numeric(df["is_open"], errors="coerce") == 1]
    out = pd.DataFrame(
        {
            "TradingDate": sorted(df["cal_date"].astype(str).unique()),
            "IsTradingDay": 1,
        }
    )
    return out


def load_tushare_announcements(root: str | Path = DEFAULT_TUSHARE_DIR) -> pd.DataFrame:
    """Collect announcement dates from local VIP statements (recent periods)."""
    root_path = Path(root)
    frames = []
    for rel in (
        "balancesheet_vip/balancesheet_vip.parquet",
        "income_vip/income_vip.parquet",
        "cashflow_vip/cashflow_vip.parquet",
    ):
        path = root_path / rel
        if not path.is_file():
            continue
        raw = pd.read_parquet(path, columns=["ts_code", "end_date", "ann_date", "f_ann_date"])
        raw = raw.copy()
        raw["Symbol"] = raw["ts_code"].map(normalize_symbol)
        raw["m_timetag"] = _norm_date_series(raw["end_date"])
        raw["m_anntime"] = _norm_date_series(raw["f_ann_date"]).where(
            raw["f_ann_date"].notna(), _norm_date_series(raw["ann_date"])
        )
        frames.append(raw[["Symbol", "m_timetag", "m_anntime"]])
    if not frames:
        return pd.DataFrame(columns=["Symbol", "m_timetag", "m_anntime"])
    out = pd.concat(frames, ignore_index=True)
    out = out.dropna(subset=["Symbol", "m_timetag", "m_anntime"])
    out = out[out["m_anntime"].astype(str) != ""]
    return out.drop_duplicates(["Symbol", "m_timetag"], keep="last").reset_index(
        drop=True
    )


def load_stock_basic(root: str | Path = DEFAULT_TUSHARE_DIR) -> pd.DataFrame:
    df = _read_parquet(Path(root), "stock_basic/stock_basic.parquet")
    if "ts_code" in df.columns:
        df = df.copy()
        df["Symbol"] = df["ts_code"].map(normalize_symbol)
    return df


def build_tushare_dataset(
    dataset: str,
    out_root: str | Path,
    root: str | Path = DEFAULT_TUSHARE_DIR,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    write: bool = True,
) -> dict[str, Any]:
    from .tdx_fin import write_by_symbol

    df, stats = load_tushare_dataset(
        dataset, root, start_date=start_date, end_date=end_date
    )
    stats["out_files"] = write_by_symbol(df, dataset, out_root) if write else 0
    return stats
