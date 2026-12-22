"""Schema, symbol and path helpers for the QuantDB legacy financial datasets."""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]

LEGACY_SCHEMA_PATH = (
    REPO_ROOT / "config" / "features" / "ashare_legacy_dataset_schemas.json"
)
TDX_MAPPING_PATH = (
    REPO_ROOT / "config" / "features" / "ashare_tdx_fin_mapping.json"
)
TUSHARE_MAPPING_PATH = (
    REPO_ROOT / "config" / "features" / "ashare_tushare_fin_mapping.json"
)
EASTMONEY_MAPPING_PATH = (
    REPO_ROOT / "config" / "features" / "ashare_em_fin_mapping.json"
)

FIN_DATASETS = (
    "balance",
    "income",
    "cashflow",
    "pershare_index",
    "per_share",
    "capital",
    "holder_num",
)
FIN_REL_DIRS = {
    "balance": "3_financial_data/balance",
    "income": "3_financial_data/income",
    "cashflow": "3_financial_data/cashflow",
    "pershare_index": "3_financial_data/pershare_index",
    "per_share": "3_financial_data/per_share",
    "capital": "3_financial_data/capital",
    "holder_num": "3_financial_data/holder_num",
    "dividend_factors": "3_financial_data/dividend_factors",
    "etf_adjust_factors": "3_financial_data/etf_adjust_factors",
}
INT_DATASETS = {"capital", "holder_num"}
DATE_COLUMNS = ("m_timetag", "m_anntime")

_A_SHARE_RE = re.compile(
    r"^(?:60\d{4}|68\d{4})\.SH$"
    r"|^(?:00\d{4}|30\d{4})\.SZ$"
    r"|^(?:(?:4|8)\d{5}|92\d{4})\.BJ$"
)


def normalize_symbol(symbol: str) -> str:
    """Normalize a symbol to the suffix form used by QuantDB (e.g. 600036.SH)."""
    text = str(symbol).strip().upper()
    if not text:
        raise ValueError("empty symbol")
    if "." in text:
        code, suffix = text.split(".", 1)
        suffix = suffix.upper()
        if suffix not in {"SH", "SZ", "BJ"}:
            raise ValueError(f"unsupported market suffix: {symbol}")
        return f"{code.zfill(6)}.{suffix}"
    if text[:2] in {"SH", "SZ", "BJ"} and len(text) == 8:
        return f"{text[2:]}.{text[:2]}"
    return symbol_from_digits(text)


def symbol_from_digits(code: str) -> str:
    """Infer the exchange suffix from a 6-digit A-share code.

    TDX gpcw records do not carry a reliable market identifier (all rows have
    market_id=0), so the suffix must be derived from the code prefix.
    """
    digits = re.sub(r"\D", "", str(code)).zfill(6)
    if digits.startswith(("60", "68")):
        suffix = "SH"
    elif digits.startswith(("00", "30")):
        suffix = "SZ"
    elif digits.startswith(("4", "8", "92")):
        suffix = "BJ"
    else:
        raise ValueError(f"cannot infer A-share market for code: {code!r}")
    return f"{digits}.{suffix}"


def is_a_share(symbol: str) -> bool:
    return bool(_A_SHARE_RE.match(str(symbol).upper()))


def cache_dir() -> Path:
    env = os.getenv("QM_FIN_CACHE_DIR", "").strip()
    if env:
        return Path(env)
    return REPO_ROOT / "data" / "ashare_fin_cache"


@lru_cache(maxsize=1)
def load_legacy_schemas() -> dict[str, Any]:
    return json.loads(LEGACY_SCHEMA_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_tdx_mapping() -> dict[str, Any]:
    return json.loads(TDX_MAPPING_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_tushare_mapping() -> dict[str, Any]:
    return json.loads(TUSHARE_MAPPING_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_eastmoney_mapping() -> dict[str, Any]:
    return json.loads(EASTMONEY_MAPPING_PATH.read_text(encoding="utf-8"))


def dataset_columns(dataset: str) -> list[str]:
    key = f"3_financial_data/{dataset}"
    schema = load_legacy_schemas()
    if key not in schema:
        raise KeyError(f"legacy schema not found for dataset: {dataset}")
    return list(schema[key]["columns"])


def numeric_columns(dataset: str) -> list[str]:
    return [
        c for c in dataset_columns(dataset) if c not in {"Symbol", *DATE_COLUMNS}
    ]


def to_schema_dtypes(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """Cast a dataset frame to official column order and parquet dtypes."""
    columns = dataset_columns(dataset)
    out = df.copy()
    for col in columns:
        if col not in out.columns:
            out[col] = np.nan
    out = out[columns]
    for col in columns:
        if col in {"Symbol", "m_timetag", "m_anntime"}:
            out[col] = out[col].astype("string")
        elif dataset in INT_DATASETS:
            vals = pd.to_numeric(out[col], errors="coerce").to_numpy(dtype=float)
            ints = np.where(np.isfinite(vals), np.rint(vals), np.nan)
            out[col] = pd.array(ints, dtype="Int64")
        else:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
    return out


def conformance_report(
    df: pd.DataFrame, dataset: str
) -> dict[str, Any]:
    """Small structural check used by builders and tests."""
    expected = dataset_columns(dataset)
    return {
        "dataset": dataset,
        "rows": int(len(df)),
        "symbols": int(df["Symbol"].nunique()) if "Symbol" in df else 0,
        "columns_ok": list(df.columns) == expected,
        "missing_columns": [c for c in expected if c not in df.columns],
        "extra_columns": [c for c in df.columns if c not in expected],
    }
