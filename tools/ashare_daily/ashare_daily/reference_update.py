"""Self-update the low-frequency reference datasets (26-dataset lake).

The daily OHLCV/technical/sentiment/features/L1/L2 datasets are produced by
``derive.py`` / ``l1.py`` / ``l2.py``.  This module covers the remaining
datasets that are not rewritten every day:

* snapshots: ``instrument_detail``, ``sector_concept``, ``index_weights``,
  ``trading_calendar``
* periodic panels: ``balance``, ``income``, ``cashflow``, ``pershare_index``,
  ``per_share``, ``capital``, ``holder_num``, ``dividend_factors``,
  ``etf_adjust_factors``
* supporting ETF kline for ``etf_factors``
* formula snapshots: ``factor_dictionary`` and ``etf_factors``

Design rules
------------
* Official history is never overwritten or recalculated: financial panels are
  merged by key (existing official rows win, only new keys are appended).
* Local caches (TDX local files, ``D:\\tushare-data``, project cache) are the
  default source.  Network refresh only happens when ``online=True``.
* New snapshots are written atomically and the previous official snapshot is
  archived under ``history/`` when the dataset layout has one.
"""

from __future__ import annotations

import logging
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any
from collections.abc import Iterable

import duckdb
import numpy as np
import pandas as pd

from .common import atomic_write_parquet, list_partition_dates, partition_path
from .etf_adjust import (
    ETF_PREFIXES,
    _discover_funds,
    _load_fund_events,
    _read_day_file,
    build_etf_factor_frame,
    merge_em_dividend_events,
)
from .etf_factors import build_etf_factor_snapshot
from .eastmoney_fund import load_em_fund_events_batch
from .factor_dictionary import build_factor_dictionary_snapshot
from .fin_schema import (
    FIN_DATASETS,
    FIN_REL_DIRS,
    cache_dir,
    dataset_columns,
    is_a_share,
    load_legacy_schemas,
    to_schema_dtypes,
)
from .index_weights import INDEX_CODES, build_index_weights
from .instrument_detail import (
    INSTRUMENT_REL_DIR,
    _fmt2,
    build_instrument_detail_frame,
)
from .instrument_snapshot import instrument_asof, snapshot_day, with_frozen_industry
from .sector_concept import (
    SECTOR_REL_DIR,
    _check_concepts,
    archive_concepts,
    archive_industry_map,
    build_sector_members,
    concept_stamp,
)
from .sector_source import prepare_sector_source
from .tdx_dividend import DEFAULT_GBBQ_PATH, load_gbbq_dividend_events
from .tdx_fin import (
    DEFAULT_GPCW_DIR,
    list_gpcw_files,
    load_tdx_dataset,
    write_frame_atomic,
)
from .tdx_local import DEFAULT_TDX_DIR
from .tushare_api import TushareApiClient
from .tushare_fin import (
    DEFAULT_TUSHARE_DIR,
    load_trade_calendar,
    load_tushare_dataset,
)

log = logging.getLogger(__name__)

EVENT_DATASETS = {"dividend_factors", "etf_adjust_factors"}
FIN_KEYS: dict[str, tuple[str, ...]] = {
    **dict.fromkeys(FIN_DATASETS, ("m_timetag",)),
    "dividend_factors": ("time", "type"),
    "etf_adjust_factors": ("time", "type"),
}
ALL_LOW_FREQ_DATASETS = (
    "instrument_detail",
    "sector_concept",
    "index_weights",
    "trading_calendar",
    "balance",
    "income",
    "cashflow",
    "pershare_index",
    "per_share",
    "capital",
    "holder_num",
    "dividend_factors",
    "etf_adjust_factors",
    "etf_kline",
    "factor_dictionary",
    "etf_factors",
)
ALL_SELF_UPDATE_DATASETS = ("daily_unadjusted", *ALL_LOW_FREQ_DATASETS)
LOW_FREQ_13 = (
    "instrument_detail",
    "sector_concept",
    "index_weights",
    "trading_calendar",
    "balance",
    "income",
    "cashflow",
    "pershare_index",
    "per_share",
    "capital",
    "holder_num",
    "dividend_factors",
    "etf_adjust_factors",
)
ETF_KLINE_REL = "4_bond_etf/etf_kline"
ETF_KLINE_COLUMNS = [
    "symbol",
    "time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
]
ETF_DAY_DTYPE = np.dtype(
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


# ---------------------------------------------------------------------------
# generic merge helpers
# ---------------------------------------------------------------------------
def _norm_date_series(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.replace(r"\D", "", regex=True)
        .str[:8]
    )


def _normalize_frame(frame: pd.DataFrame, dataset: str) -> pd.DataFrame:
    if dataset in EVENT_DATASETS:
        cols = dataset_columns(dataset)
        out = frame.copy()
        for c in cols:
            if c not in out.columns:
                out[c] = np.nan
        out = out[cols]
        out["Symbol"] = out["Symbol"].astype(str).str.upper()
        out["time"] = pd.to_datetime(out["time"]).astype("datetime64[us]")
        out["type"] = out["type"].astype(str)
        for c in cols:
            if c not in {"Symbol", "time", "type"}:
                out[c] = pd.to_numeric(out[c], errors="coerce").astype("float64")
        return out
    return to_schema_dtypes(frame, dataset)


def _row_keys(frame: pd.DataFrame, dataset: str) -> list[tuple[str, ...]]:
    if dataset in EVENT_DATASETS:
        dates = pd.to_datetime(frame["time"]).dt.strftime("%Y-%m-%d")
        types = frame["type"].astype(str)
        return list(zip(dates, types, strict=True))
    dates = _norm_date_series(frame["m_timetag"])
    return [(d,) for d in dates]


def _existing_keys(existing: pd.DataFrame, dataset: str) -> set[tuple[str, ...]]:
    if dataset in EVENT_DATASETS:
        dates = pd.to_datetime(existing["time"]).dt.strftime("%Y-%m-%d")
        types = existing["type"].astype(str)
        return set(zip(dates, types, strict=True))
    return {(d,) for d in _norm_date_series(existing["m_timetag"])}


def _max_existing_key(existing: pd.DataFrame, dataset: str) -> Any:
    if dataset in EVENT_DATASETS:
        return pd.to_datetime(existing["time"]).max()
    dates = _norm_date_series(existing["m_timetag"])
    return dates.max() if len(dates) else ""


def merge_fin_rows(
    new_df: pd.DataFrame,
    dataset: str,
    data_root: str | Path,
    *,
    write: bool = True,
) -> dict[str, Any]:
    """Append new keys from ``new_df`` into per-symbol official/self files.

    Existing rows (official history) are preserved byte-for-value; only keys
    not yet present for a symbol are appended.  Re-running is idempotent.
    """
    dataset = str(dataset)
    if dataset not in FIN_KEYS:
        raise KeyError(f"unsupported merged dataset: {dataset}")
    if new_df is None or not len(new_df):
        return {
            "dataset": dataset,
            "rows_in": 0,
            "rows_added": 0,
            "symbols_with_new": 0,
            "files_written": 0,
            "dry_run": not write,
        }
    new_norm = _normalize_frame(new_df, dataset)
    base = Path(data_root) / FIN_REL_DIRS[dataset]
    if write:
        base.mkdir(parents=True, exist_ok=True)
    rows_in = int(len(new_norm))
    groups = [
        (str(symbol), group)
        for symbol, group in new_norm.groupby("Symbol", sort=True)
    ]

    def _process(item: tuple[str, pd.DataFrame]) -> tuple[str, int] | None:
        symbol, group = item
        path = base / f"{symbol}.parquet"
        existing = pd.read_parquet(path) if path.is_file() else None
        if existing is not None and len(existing):
            # Fast path: daily increments are strictly newer than all existing
            # keys, so no per-row overlap scan is needed for the whole history.
            if dataset in EVENT_DATASETS:
                group_newer = pd.Timestamp(group["time"].min()) > _max_existing_key(
                    existing, dataset
                )
            else:
                group_newer = (
                    str(
                        _norm_date_series(
                            pd.Series([group["m_timetag"].min()])
                        ).iloc[0]
                    )
                    > _max_existing_key(existing, dataset)
                )
            if group_newer:
                add = group.copy()
            else:
                existing_keys = _existing_keys(existing, dataset)
                mask = [k not in existing_keys for k in _row_keys(group, dataset)]
                add = group.loc[mask].copy()
            if not len(add):
                return None
            if dataset in EVENT_DATASETS:
                add = add.drop_duplicates(subset=["time", "type"], keep="last")
            else:
                add = add.drop_duplicates(subset=["m_timetag"], keep="last")
            combined = pd.concat([existing, add], ignore_index=True)
            if dataset in EVENT_DATASETS:
                combined["time"] = pd.to_datetime(combined["time"]).astype(
                    "datetime64[us]"
                )
                combined["type"] = combined["type"].astype(str)
                combined = combined.sort_values(["time", "type"]).reset_index(
                    drop=True
                )
            else:
                combined = combined.sort_values("m_timetag").reset_index(drop=True)
        else:
            combined = group.sort_values(
                "time" if dataset in EVENT_DATASETS else "m_timetag"
            ).reset_index(drop=True)
            add = combined
        if not len(add):
            return None
        if write:
            write_frame_atomic(combined, path)
        return symbol, int(len(add))

    if len(groups) > 16:
        with ThreadPoolExecutor(max_workers=min(8, len(groups))) as pool:
            outcomes = list(pool.map(_process, groups))
    else:
        outcomes = [_process(item) for item in groups]
    symbols_with_new = [sym for out in outcomes if out for sym in [out[0]]]
    rows_added = sum(out[1] for out in outcomes if out)
    files_written = len(symbols_with_new)
    return {
        "dataset": dataset,
        "rows_in": rows_in,
        "rows_added": rows_added,
        "symbols_with_new": len(symbols_with_new),
        "symbols_sample": symbols_with_new[:10],
        "files_written": files_written,
        "dry_run": not write,
    }


def _reported_periods(dataset: str, data_root: Path) -> dict[str, str]:
    """Quarterly cutoffs are per issuer. Capital can also have mid-quarter rows."""
    base = Path(data_root) / FIN_REL_DIRS[dataset]
    if not any(base.glob("*.parquet")):
        return {}
    with duckdb.connect() as con:
        return dict(
            con.execute(
                """
                SELECT Symbol, max(CAST(m_timetag AS VARCHAR))
                FROM read_parquet(?, union_by_name=true)
                WHERE right(CAST(m_timetag AS VARCHAR), 4)
                      IN ('0331','0630','0930','1231')
                GROUP BY Symbol
                """,
                [(base / "*.parquet").as_posix()],
            ).fetchall()
        )


def _aggregate_latest_event_time(dataset: str, data_root: Path) -> str | None:
    base = Path(data_root) / FIN_REL_DIRS[dataset]
    if not list(base.glob("*.parquet")):
        return None
    con = duckdb.connect()
    try:
        glob = (base / "*.parquet").as_posix()
        value = con.execute(
            f"SELECT max(time) FROM read_parquet('{glob}', union_by_name=true)"
        ).fetchone()[0]
    finally:
        con.close()
    if value is None:
        return None
    return pd.Timestamp(value).strftime("%Y%m%d")


def _write_snapshot_with_history(
    frame: pd.DataFrame,
    path: Path,
    trade_date: str,
    *,
    archive_history: bool = True,
    write: bool = True,
) -> dict[str, Any]:
    """Atomically replace a snapshot, archiving the previous official copy."""
    if snapshot_day(frame, path) != trade_date:
        raise ValueError(f"instrument HqDate does not match {trade_date}: {path}")
    archived: str | None = None
    changed = True
    if path.is_file():
        old = pd.read_parquet(path)
        old_day = snapshot_day(old, path)
        if old_day > trade_date:
            # Historical backfills write their own archive below, never the
            # live snapshot. The caller also preserves existing archives.
            target = path.parent / "history" / f"dt={trade_date}.parquet"
            return {
                "changed": not target.is_file(),
                "archived": None,
                "out": str(target),
                "preserved_master": old_day,
            }
        changed = not old.reset_index(drop=True).equals(frame.reset_index(drop=True))
        if write and changed and archive_history:
            hdir = path.parent / "history"
            hpath = hdir / f"dt={old_day}.parquet"
            if not hpath.is_file():
                hdir.mkdir(parents=True, exist_ok=True)
                write_frame_atomic(old, hpath)
                archived = str(hpath)
    if write and changed:
        write_frame_atomic(frame, path)
    return {"changed": bool(changed), "archived": archived, "out": str(path)}


# ---------------------------------------------------------------------------
# trading_calendar
# ---------------------------------------------------------------------------
def update_trading_calendar(
    data_root: str | Path,
    *,
    tushare_root: str | Path = DEFAULT_TUSHARE_DIR,
    online: bool = False,
    client: TushareApiClient | None = None,
    write: bool = True,
) -> dict[str, Any]:
    path = (
        Path(data_root)
        / "2_base_sector"
        / "trading_calendar"
        / "trading_days.parquet"
    )
    existing = pd.read_parquet(path) if path.is_file() else None
    frames: list[pd.DataFrame] = []
    try:
        local_cal = load_trade_calendar(
            tushare_root, start_date="19900101", end_date="20351231"
        )
        if len(local_cal):
            frames.append(local_cal[["TradingDate", "IsTradingDay"]])
    except Exception as exc:  # noqa: BLE001
        log.warning("local trade_cal unavailable: %s", exc)
    if online:
        try:
            client = client or TushareApiClient()
            year = datetime.now().year
            cal = client.trade_calendar(
                f"{year - 1}0101", f"{year + 2}1231", refresh=True
            )
            if len(cal):
                opened = cal[
                    pd.to_numeric(cal["is_open"], errors="coerce").fillna(0) == 1
                ]
                frames.append(
                    pd.DataFrame(
                        {
                            "TradingDate": _norm_date_series(opened["cal_date"]),
                            "IsTradingDay": 1,
                        }
                    )
                )
        except Exception as exc:  # noqa: BLE001
            log.warning("online trade_cal refresh failed: %s", exc)
    if not frames and existing is None:
        raise FileNotFoundError(f"trading_calendar unavailable: {path}")
    new_parts: list[pd.DataFrame] = []
    for f in frames:
        f = f.copy()
        f["TradingDate"] = _norm_date_series(f["TradingDate"])
        f["IsTradingDay"] = pd.to_numeric(
            f.get("IsTradingDay", 1), errors="coerce"
        ).fillna(1).astype("int64")
        new_parts.append(f[["TradingDate", "IsTradingDay"]])
    if existing is not None:
        old = existing.copy()
        old["TradingDate"] = _norm_date_series(old["TradingDate"])
        old["IsTradingDay"] = pd.to_numeric(
            old["IsTradingDay"], errors="coerce"
        ).fillna(1).astype("int64")
        max_old = str(old["TradingDate"].max())
        future = [
            f[f["TradingDate"] > max_old] for f in new_parts if len(f)
        ]
        merged = pd.concat([old, *future], ignore_index=True)
        merged = merged.drop_duplicates("TradingDate", keep="first")
    else:
        merged = pd.concat(new_parts, ignore_index=True)
        merged = merged.drop_duplicates("TradingDate", keep="first")
    merged = merged.sort_values("TradingDate").reset_index(drop=True)
    before = len(existing) if existing is not None else 0
    added = int(len(merged) - before)
    changed = existing is None or added > 0 or not existing.equals(merged)
    if write and changed:
        atomic_write_parquet(merged, path)
    return {
        "dataset": "trading_calendar",
        "rows_before": before,
        "rows_after": int(len(merged)),
        "rows_added": added,
        "changed": bool(changed),
        "out": str(path),
    }


# ---------------------------------------------------------------------------
# instrument_detail / sector_concept / index_weights
# ---------------------------------------------------------------------------
def _apply_instrument_dtypes(out: pd.DataFrame) -> pd.DataFrame:
    schema = load_legacy_schemas()["2_base_sector/instrument_detail"]
    columns = list(schema["columns"])
    for col in columns:
        if col not in out.columns:
            out[col] = np.nan
    out = out[columns].copy()
    dtypes = schema.get("dtypes", {})
    for col, dtype in dtypes.items():
        if col not in out.columns:
            continue
        if "int" in dtype.lower():
            vals = pd.to_numeric(out[col], errors="coerce").fillna(0)
            out[col] = vals.round().astype("int64")
        elif "float" in dtype.lower():
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
        else:
            out[col] = out[col].astype(str)
    return out.reset_index(drop=True)


def _build_instrument_detail_local(
    data_root: Path,
    trade_date: str,
    tdx_root: Path,
) -> pd.DataFrame:
    """Update an existing snapshot from local valuation/features if offline."""
    out = instrument_asof(data_root, trade_date).astype(object)
    symbols = out["Symbol"].astype(str).str.upper()
    out["Symbol"] = symbols
    val_path = partition_path(data_root, "5_technical_derived/valuation", trade_date)
    feat_path = partition_path(data_root, "6_ml_datasets/features_daily", trade_date)
    val = pd.read_parquet(val_path) if val_path.is_file() else None
    feat = pd.read_parquet(feat_path) if feat_path.is_file() else None
    if val is None or val.empty or feat is None or feat.empty:
        raise ValueError(f"{trade_date}: missing valuation or features_daily")
    out["HqDate"] = trade_date
    val_idx = None
    if val is not None and len(val):
        val["symbol"] = val["symbol"].astype(str).str.upper()
        val_idx = val.drop_duplicates("symbol", keep="last").set_index("symbol")
        v = val_idx.reindex(symbols)
        if "total_capital" in v.columns:
            vals = pd.to_numeric(v["total_capital"], errors="coerce").to_numpy()
            ok = np.isfinite(vals)
            out.loc[ok, "J_zgb"] = (np.rint(vals[ok] / 100.0) * 100).astype(np.int64)
        if "circulating_capital" in v.columns:
            vals = pd.to_numeric(v["circulating_capital"], errors="coerce").to_numpy()
            ok = np.isfinite(vals)
            out.loc[ok, "ActiveCapital"] = (np.rint(vals[ok] / 100.0) * 100).astype(np.int64)
        for dst, src, scale in (
            ("Zsz", "total_mv", 1e-8),
            ("Ltsz", "float_mv", 1e-8),
            ("DynaPE", "pe_static", 1.0),
            ("StaticPE_TTM", "pe_ttm", 1.0),
            ("PB_MRQ", "pb", 1.0),
            ("DYRatio", "dividend_rate", 100.0),
        ):
            if src not in v.columns:
                continue
            vals = pd.to_numeric(v[src], errors="coerce").to_numpy(dtype=float) * scale
            ok = np.isfinite(vals)
            if ok.any():
                out.loc[ok, dst] = [_fmt2(x) for x in vals[ok]]
    if feat is not None and len(feat):
        feat["symbol"] = feat["symbol"].astype(str).str.upper()
        feat_idx = feat.drop_duplicates("symbol", keep="last").set_index("symbol")
        f = feat_idx.reindex(symbols)
        mapping = {
            "BelongHS300": "in_hs300",
            "BelongHSGT": "is_hsgt",
            "BelongRZRQ": "is_margin",
            "BelongHasKQZ": "is_kcb_creatable",
            "IsSTGP": "is_st",
            "IsQuitGP": "is_quit_risk",
            "IsHKGP": "is_hk",
            "rs_hycode_sim": "industry_code",
            "rs_hyname": "industry_name",
            "blockzscode": "sector_code",
            "tdx_dycode": "region_area_code",
            "tdx_dyname": "region_area_name",
            "MainBusiness": "main_business",
            "J_start": "list_date",
        }
        for dst, src in mapping.items():
            if src not in f.columns:
                continue
            vals = f[src].to_numpy()
            ok = pd.notna(vals)
            if not ok.any():
                continue
            if dst.startswith("Belong") or dst.startswith("Is"):
                series = pd.to_numeric(pd.Series(vals), errors="coerce").fillna(0)
                text = series.map(lambda x: "1" if x > 0 else "0").to_numpy()
            elif dst == "J_start":
                text = np.array(
                    [str(x).replace("-", "")[:8] for x in vals], dtype=object
                )
            else:
                text = np.array([str(x) for x in vals], dtype=object)
            out.loc[ok, dst] = text[ok]
        int_map = {
            "FreeLtgb": "free_float_shares",
            "EverZTCount": "ever_zt_count",
            "YearZTDay": "year_zt_days",
        }
        for dst, src in int_map.items():
            if src not in f.columns:
                continue
            vals = pd.to_numeric(f[src], errors="coerce").to_numpy(dtype=float)
            ok = np.isfinite(vals)
            if ok.any():
                out.loc[ok, dst] = np.rint(vals[ok]).astype(np.int64)
        float_map = {
            "IPO_Price": "ipo_price",
            "ZTPrice": "zt_price",
            "DTPrice": "dt_price",
            "fHSL": "hs_turnover",
            "fLianB": "seal_strength",
            "ZAF": "zaf",
            "DynaPE": "dyna_pe",
            "StaticPE_TTM": "static_pe_ttm",
            "DYRatio": "div_yield",
            "PB_MRQ": "pb_mrq",
        }
        for dst, src in float_map.items():
            if src not in f.columns:
                continue
            vals = pd.to_numeric(f[src], errors="coerce").to_numpy(dtype=float)
            ok = np.isfinite(vals)
            if ok.any():
                out.loc[ok, dst] = [_fmt2(x) for x in vals[ok]]
    # Recompute limit prices from the local close & ST flag.
    from .instrument_detail import _limit_prices

    if val_idx is not None:
        closes = pd.to_numeric(
            val_idx.reindex(symbols).get("close", np.nan), errors="coerce"
        ).to_numpy(dtype=float)
        st_flags = out.get("IsSTGP", pd.Series("0", index=out.index)).astype(str).to_numpy()
        zt_vals = []
        dt_vals = []
        for sym, pre_close, is_st in zip(symbols, closes, st_flags, strict=True):
            if not np.isfinite(pre_close):
                zt_vals.append(None)
                dt_vals.append(None)
                continue
            zt, dt = _limit_prices(pre_close, sym, is_st == "1")
            zt_vals.append(zt)
            dt_vals.append(dt)
        mask = [v is not None for v in zt_vals]
        if any(mask):
            out.loc[mask, "ZTPrice"] = [v for v, ok in zip(zt_vals, mask, strict=True) if ok]
            out.loc[mask, "DTPrice"] = [v for v, ok in zip(dt_vals, mask, strict=True) if ok]
    return _apply_instrument_dtypes(with_frozen_industry(out, data_root, trade_date))


def update_instrument_detail(
    data_root: str | Path,
    trade_date: str,
    *,
    tdx_root: str | Path = DEFAULT_TDX_DIR,
    tushare_root: str | Path = DEFAULT_TUSHARE_DIR,
    client: TushareApiClient | None = None,
    online: bool = False,
    refresh: bool = False,
    write: bool = True,
) -> dict[str, Any]:
    data_root = Path(data_root)
    trade_date = str(trade_date).replace("-", "")[:8]
    path = data_root / INSTRUMENT_REL_DIR / "instrument_list.parquet"
    hist_dir = path.parent / "history"
    hpath = hist_dir / f"dt={trade_date}.parquet"
    master_day = (
        snapshot_day(pd.read_parquet(path, columns=["HqDate"]), path)
        if path.is_file()
        else None
    )
    source = "local"
    frame: pd.DataFrame
    if master_day == trade_date:
        frame = pd.read_parquet(path)
        source = "existing"
    elif hpath.is_file():
        frame = instrument_asof(data_root, trade_date)
        source = "history"
    # The online builder also reads live TDX metadata. Its industry, business
    # and regional fields are not a point-in-time source for historical dates.
    elif online and trade_date == pd.Timestamp.now(tz="Asia/Shanghai").strftime(
        "%Y%m%d"
    ):
        client = client or TushareApiClient()
        try:
            frame = build_instrument_detail_frame(
                trade_date,
                tdx_root=tdx_root,
                tushare_root=tushare_root,
                data_dir=data_root,
                client=client,
                refresh=refresh,
            )
            frame = with_frozen_industry(frame, data_root, trade_date)
            source = "tushare_api"
        except Exception as exc:  # noqa: BLE001
            log.warning("instrument_detail online refresh failed: %s", exc)
            frame = _build_instrument_detail_local(data_root, trade_date, Path(tdx_root))
    else:
        frame = _build_instrument_detail_local(data_root, trade_date, Path(tdx_root))
    res = _write_snapshot_with_history(frame, path, trade_date, write=write)
    if write:
        hist_dir.mkdir(parents=True, exist_ok=True)
        if not hpath.is_file():
            write_frame_atomic(frame, hpath)
    return {
        "dataset": "instrument_detail",
        "source": source,
        "trade_date": trade_date,
        "rows": int(len(frame)),
        "symbols": int(frame["Symbol"].nunique()) if len(frame) else 0,
        **res,
    }


def update_sector_concept(
    data_root: str | Path,
    trade_date: str | None = None,
    *,
    tdx_root: str | Path = DEFAULT_TDX_DIR,
    tushare_root: str | Path = DEFAULT_TUSHARE_DIR,
    client: TushareApiClient | None = None,
    online: bool = False,
    fetch_board_config: bool = False,
    refresh: bool = False,
    write: bool = True,
) -> dict[str, Any]:
    area_map = None
    if online and trade_date:
        try:
            client = client or TushareApiClient()
            bak = client.bak_daily(trade_date, refresh=refresh)
            area_map = {
                str(code).upper(): str(area).strip()
                for code, area in zip(bak["ts_code"], bak["area"], strict=True)
                if pd.notna(area) and str(area).strip()
            }
        except Exception as exc:  # noqa: BLE001
            log.warning("online sector area refresh failed: %s", exc)
    with prepare_sector_source(
        Path(data_root),
        trade_date,
        Path(tdx_root),
        online=online or fetch_board_config,
        write=write,
    ) as source:
        stamp = concept_stamp(source) if trade_date else {}
        frame = build_sector_members(
            tdx_root=source,
            tushare_root=Path(tushare_root),
            area_map=area_map,
        )
        archive = archive_concepts(
            Path(data_root), source, trade_date, frame, stamp, write=write
        )
        industry = archive_industry_map(
            Path(data_root), source, trade_date, write=write
        )
        # An immutable archive can exist while the desktop has moved to another
        # session. Never append that unrelated frame on a historical rerun.
        merge_ok = archive["status"] in {"ready", "archived"}
        if archive["status"] == "exists":
            day = str(trade_date).replace("-", "")
            merge_ok = not _check_concepts(Path(data_root), source, day, frame, stamp)
    path = Path(data_root) / SECTOR_REL_DIR / "sector_members.parquet"
    old = pd.read_parquet(path) if path.is_file() else None
    if trade_date and not merge_ok:
        # A stale or partial catalog cannot be merged into the live snapshot.
        return {
            "dataset": "sector_concept",
            "concept_archive": archive,
            "industry_archive": industry,
            "rows": len(old) if old is not None else 0,
            "rows_added": 0,
            "changed": False,
            "out": str(path),
        }
    if old is not None and len(old):
        # Keep the official snapshot rows and append memberships that are new
        # in the local build; never drop official rows on a partial local TDX
        # snapshot.
        existing_keys = set(
            zip(old["SectorCode"].astype(str), old["Symbol"].astype(str), strict=True)
        )
        add_mask = [
            (str(code), str(sym)) not in existing_keys
            for code, sym in zip(frame["SectorCode"], frame["Symbol"], strict=True)
        ]
        add = frame.loc[add_mask]
        rows_added = int(len(add))
        merged = (
            pd.concat([old, add], ignore_index=True)
            .drop_duplicates(["SectorCode", "Symbol"])
            .sort_values(["SectorCode", "Symbol"])
            .reset_index(drop=True)
        )
        changed = rows_added > 0
        frame = merged
    else:
        rows_added = int(len(frame))
        changed = old is None or not old.reset_index(drop=True).equals(
            frame.reset_index(drop=True)
        )
    if write and changed:
        atomic_write_parquet(frame, path)
    return {
        "dataset": "sector_concept",
        "concept_archive": archive,
        "industry_archive": industry,
        "rows": int(len(frame)),
        "rows_added": rows_added,
        "sectors": int(frame["SectorCode"].nunique()) if len(frame) else 0,
        "symbols": int(frame["Symbol"].nunique()) if len(frame) else 0,
        "changed": bool(changed),
        "out": str(path),
    }


def update_index_weights(
    data_root: str | Path,
    trade_date: str | None,
    *,
    client: TushareApiClient | None = None,
    online: bool = False,
    refresh: bool = False,
    write: bool = True,
) -> dict[str, Any]:
    stats = build_index_weights(
        data_root,
        trade_date=trade_date,
        client=client or TushareApiClient(offline=not online),
        refresh=refresh or online,
        write=write,
        index_codes=INDEX_CODES,
    )
    changed = [code for code, rec in stats.items() if rec["rows_added"]]
    skipped = [code for code, rec in stats.items() if rec.get("error")]
    return {
        "dataset": "index_weights",
        "trade_date": trade_date,
        "indices": stats,
        "changed": changed,
        "skipped": skipped,
    }


# ---------------------------------------------------------------------------
# financial panels (7 datasets)
# ---------------------------------------------------------------------------
def _is_quarter_end(period: str) -> bool:
    return len(period) == 8 and period[4:] in {"0331", "0630", "0930", "1231"}


def _tushare_local_has_new(
    dataset: str, tushare_root: Path, latest: str | None
) -> bool:
    files = {
        "balance": "balancesheet_vip/balancesheet_vip.parquet",
        "income": "income_vip/income_vip.parquet",
        "cashflow": "cashflow_vip/cashflow_vip.parquet",
        "pershare_index": "fina_indicator_vip/fina_indicator_vip.parquet",
        "holder_num": "stk_holdernumber/stk_holdernumber.parquet",
    }
    rel = files.get(dataset)
    if not rel:
        return False
    path = Path(tushare_root) / rel
    if not path.is_file():
        return False
    try:
        raw = pd.read_parquet(path, columns=["end_date"])
    except Exception:  # noqa: BLE001
        return True
    dates = _norm_date_series(raw["end_date"])
    if dataset == "holder_num":
        dates = dates[dates.map(_is_quarter_end)]
    if not len(dates):
        return False
    mx = str(dates.max())
    return latest is None or mx >= latest


def _income_context(start: str) -> str:
    if start.endswith("0331"):
        return start
    return (pd.Timestamp(start) - pd.offsets.QuarterEnd()).strftime("%Y%m%d")


def _online_tushare_fin_new(
    dataset: str,
    latest: str | None,
    *,
    client: TushareApiClient,
    today: str,
) -> pd.DataFrame:
    """Include the currently reporting quarter and the YTD context for income."""
    if dataset in EVENT_DATASETS:
        return pd.DataFrame()
    api_map = {
        "balance": "balancesheet_vip",
        "income": "income_vip",
        "cashflow": "cashflow_vip",
        "pershare_index": "fina_indicator_vip",
        "holder_num": "stk_holdernumber",
    }
    api = api_map.get(dataset)
    if not api:
        return pd.DataFrame()
    start = latest or "20160331"
    if dataset == "income":
        start = _income_context(start)
    query_periods = pd.date_range(
        start, today, freq=pd.offsets.QuarterEnd()
    ).strftime("%Y%m%d")
    frames: list[pd.DataFrame] = []
    for period in query_periods:
        try:
            raw = client.query(api, {"period": period}, fields="", refresh=True)
        except Exception as exc:
            raise RuntimeError(f"{api} unavailable for {period}") from exc
        if len(raw):
            raw = raw.copy()
            raw["end_date"] = _norm_date_series(raw["end_date"])
            frames.append(raw)
    if not frames:
        return pd.DataFrame()
    raw = pd.concat(frames, ignore_index=True)
    if dataset == "holder_num":
        raw["holder_num"] = pd.to_numeric(raw.get("holder_num"), errors="coerce")
        out = pd.DataFrame(
            {
                "Symbol": raw["ts_code"].astype(str).str.upper(),
                "m_timetag": _norm_date_series(raw["end_date"]),
                "m_anntime": _norm_date_series(
                    raw.get("ann_date", raw["end_date"])
                ),
                "holder_num": raw["holder_num"],
            }
        )
        for col in dataset_columns("holder_num"):
            if col not in out.columns:
                out[col] = np.nan
        out = to_schema_dtypes(out, "holder_num")
        out = out[_norm_date_series(out["m_timetag"]).map(_is_quarter_end)]
    else:
        from .tushare_fin import normalize_tushare_statement

        out = normalize_tushare_statement(dataset, raw)
    if len(out) and latest:
        dates = _norm_date_series(out["m_timetag"])
        out = out[dates.map(_is_quarter_end) & (dates >= latest)]
    elif len(out):
        dates = _norm_date_series(out["m_timetag"])
        out = out[dates.map(_is_quarter_end)]
    return out


def update_financial_datasets(
    data_root: str | Path,
    *,
    trade_date: str | None = None,
    datasets: Iterable[str] | None = None,
    gpcw_dir: str | Path = DEFAULT_GPCW_DIR,
    tushare_root: str | Path = DEFAULT_TUSHARE_DIR,
    announcements: str | Path | None = None,
    source: str = "auto",
    online: bool = False,
    client: TushareApiClient | None = None,
    write: bool = True,
) -> dict[str, Any]:
    """Incrementally append new report periods for the 7 financial datasets."""
    data_root = Path(data_root)
    datasets = list(datasets or FIN_DATASETS)
    ann_path = Path(announcements) if announcements else cache_dir() / "announcements.parquet"
    ann_arg = str(ann_path) if ann_path.is_file() else None
    today = pd.Timestamp(trade_date or datetime.now()).strftime("%Y%m%d")
    # Tushare VIP also carries delisted/OTC issuers with valid-looking codes.
    # Preserve existing history, include new IPOs from today's raw bars,
    # and include suspended stocks listed in the instrument snapshot.
    universe = set()
    instruments = data_root / INSTRUMENT_REL_DIR / "instrument_list.parquet"
    bars = partition_path(data_root, "1_kline_data/daily_unadjusted", today)
    if instruments.is_file():
        universe.update(pd.read_parquet(instruments, columns=["Symbol"]).Symbol)
    if bars.is_file():
        universe.update(pd.read_parquet(bars, columns=["symbol"]).symbol)
    if online and client is None:
        client = TushareApiClient()
    results: dict[str, Any] = {}
    for ds in datasets:
        try:
            cutoffs = _reported_periods(ds, data_root)
        except Exception as exc:  # noqa: BLE001
            results[ds] = {"dataset": ds, "error": f"read history: {exc}"}
            continue
        latest = max(cutoffs.values(), default=None)
        # Annual reports and Q1 are often published in the same month.
        start = (
            (pd.Timestamp(latest) - pd.offsets.QuarterEnd()).strftime("%Y%m%d")
            if latest
            else None
        )
        stats: dict[str, Any] = {
            "dataset": ds,
            "latest_official": latest,
            "source": None,
            "rows_added": 0,
            "symbols_with_new": 0,
            "files_written": 0,
        }
        frames: list[pd.DataFrame] = []
        sources = []
        failures = []
        if source in {"auto", "tdx"}:
            period_files = list_gpcw_files(
                gpcw_dir,
                start_date=start,
                end_date=today,
            )
            new_periods = [
                p for p, _ in period_files if _is_quarter_end(p)
            ]
            if new_periods:
                try:
                    frame, tdx_stats = load_tdx_dataset(
                        ds,
                        gpcw_dir,
                        start_date=min(new_periods),
                        end_date=max(new_periods),
                        announcements=ann_arg,
                    )
                    frame["Symbol"] = frame["Symbol"].astype(str).str.upper()
                    # The historical importer falls back to the period end for
                    # an unknown announcement. Never publish that placeholder.
                    frame = frame[frame["m_anntime"] != frame["m_timetag"]]
                    if len(frame):
                        frames.append(frame)
                        sources.append("tdx_gpcw")
                        stats["tdx_stats"] = tdx_stats
                except Exception as exc:  # noqa: BLE001
                    failures.append(f"tdx_gpcw: {exc}")
                    log.warning("TDX %s update failed: %s", ds, exc)
        if source in {"auto", "tushare"}:
            if not _tushare_local_has_new(ds, Path(tushare_root), start):
                stats["tushare_local"] = "no_new_period"
            else:
                try:
                    ts_frame, ts_stats = load_tushare_dataset(
                        ds, tushare_root,
                        start_date=_income_context(start) if ds == "income" and start else start,
                        end_date=today,
                    )
                    ts_frame["Symbol"] = ts_frame["Symbol"].astype(str).str.upper()
                    dates = _norm_date_series(ts_frame["m_timetag"])
                    mask = ts_frame["Symbol"].map(is_a_share) & dates.map(
                        _is_quarter_end
                    )
                    if start:
                        mask &= dates >= start
                    ts_frame = ts_frame.loc[mask]
                    if len(ts_frame):
                        frames.append(ts_frame)
                        sources.append("tushare_local")
                        stats["tushare_stats"] = ts_stats
                except Exception as exc:  # noqa: BLE001
                    failures.append(f"tushare_local: {exc}")
                    log.info("Tushare local %s fallback failed: %s", ds, exc)
        if online and client is not None and source in {"auto", "tushare"}:
            try:
                ts_frame = _online_tushare_fin_new(
                    ds, start, client=client, today=today
                )
                if len(ts_frame):
                    frames.append(ts_frame)
                    sources.append("tushare_api")
            except Exception as exc:  # noqa: BLE001
                failures.append(f"tushare_api: {exc}")
                log.warning("Tushare API %s update failed: %s", ds, exc)
        if frames:
            new_df = pd.concat(frames, ignore_index=True)
            dates = _norm_date_series(new_df["m_timetag"])
            ann = _norm_date_series(new_df["m_anntime"])
            prior = new_df["Symbol"].map(cutoffs).fillna("")
            eligible = (
                new_df["Symbol"].map(is_a_share)
                & dates.map(_is_quarter_end)
                & dates.gt(prior)
                & ann.between(dates, today)
                & pd.to_datetime(ann, format="%Y%m%d", errors="coerce").notna()
            )
            if universe:
                listed = new_df["Symbol"].isin(universe)
                stats["outside_universe"] = int((eligible & ~listed).sum())
                eligible &= listed
            if ds == "holder_num":
                # GPCW can return a zero placeholder before holder disclosure.
                # Inserting it would prevent the later real filing from merging.
                valid_holders = pd.to_numeric(
                    new_df["holder_num"], errors="coerce"
                ).gt(0).fillna(False)
                stats["invalid_holder_rows"] = int((eligible & ~valid_holders).sum())
                eligible &= valid_holders
            new_df = new_df.loc[eligible]
            new_df = new_df.drop_duplicates(
                subset=["Symbol", "m_timetag"], keep="first"
            )
            stats["source"] = "+".join(sources)
            try:
                stats.update(merge_fin_rows(new_df, ds, data_root, write=write))
            except Exception as exc:  # noqa: BLE001
                stats["error"] = f"merge failed: {exc}"
        else:
            stats["skipped"] = "no usable financial source"
        if failures:
            stats["source_errors"] = failures
        results[ds] = stats
    return results


# ---------------------------------------------------------------------------
# dividend_factors
# ---------------------------------------------------------------------------
def _gbbq_cache_path(gbbq_path: str | Path, kind: str) -> Path:
    path = Path(gbbq_path)
    try:
        stat = path.stat()
        stamp = f"{stat.st_mtime_ns}_{stat.st_size}"
    except OSError:
        stamp = "missing"
    return cache_dir() / "gbbq_cache" / f"{path.name}_{stamp}_{kind}.parquet"


def _load_gbbq_dividend_cached(gbbq_path: str | Path) -> pd.DataFrame:
    cache = _gbbq_cache_path(gbbq_path, "dividend_a")
    if cache.is_file():
        return pd.read_parquet(cache)
    frame = load_gbbq_dividend_events(gbbq_path)
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".tmp.parquet")
        frame.to_parquet(tmp, index=False)
        tmp.replace(cache)
    except OSError:
        pass
    return frame


def _load_gbbq_etf_cached(
    gbbq_path: str | Path, end_date: str
) -> dict[str, list[dict[str, Any]]]:
    cache = _gbbq_cache_path(gbbq_path, "dividend_etf")
    frame: pd.DataFrame | None = None
    if cache.is_file():
        try:
            frame = pd.read_parquet(cache)
        except Exception:  # noqa: BLE001
            frame = None
    if frame is None:
        raw = _load_fund_events(gbbq_path, "99991231")
        rows = []
        for symbol, events in raw.items():
            for ev in events:
                rows.append({"Symbol": symbol, **ev})
        frame = pd.DataFrame(
            rows,
            columns=[
                "Symbol",
                "date",
                "category",
                "interest",
                "stock_bonus",
            ],
        )
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_suffix(".tmp.parquet")
            frame.to_parquet(tmp, index=False)
            tmp.replace(cache)
        except OSError:
            pass
    out: dict[str, list[dict[str, Any]]] = {}
    if not len(frame):
        return out
    sub = frame[frame["date"].astype(str) <= str(end_date)]
    for rec in sub.itertuples(index=False):
        out.setdefault(str(rec.Symbol), []).append(
            {
                "date": str(rec.date),
                "category": int(rec.category),
                "interest": float(rec.interest),
                "stock_bonus": float(rec.stock_bonus),
            }
        )
    return out


def _prev_close_lookup(
    events: pd.DataFrame, data_root: Path
) -> dict[tuple[str, str], float]:
    if not len(events):
        return {}
    dates = sorted(
        {
            pd.Timestamp(t).strftime("%Y%m%d")
            for t in events["time"]
            if pd.notna(t)
        }
    )
    lookup: dict[tuple[str, str], float] = {}
    part_root = data_root / "1_kline_data" / "daily_unadjusted"
    part_dates = sorted(
        p.name[3:] for p in part_root.glob("dt=*") if p.name[3:].isdigit()
    )
    for event_date in dates:
        prior = [d for d in part_dates if d < event_date]
        if not prior:
            continue
        path = part_root / f"dt={prior[-1]}" / "data.parquet"
        if not path.is_file():
            continue
        day = pd.read_parquet(path, columns=["symbol", "close"])
        syms = set(events.loc[events["time"].dt.strftime("%Y%m%d") == event_date, "Symbol"])
        day = day[day["symbol"].astype(str).isin(syms)]
        for sym, close in zip(day["symbol"].astype(str), day["close"], strict=True):
            try:
                val = float(close)
            except (TypeError, ValueError):
                continue
            if np.isfinite(val) and val > 0:
                lookup[(sym, event_date)] = val
    return lookup


def update_dividend_factors(
    data_root: str | Path,
    trade_date: str | None = None,
    *,
    gbbq_path: str | Path = DEFAULT_GBBQ_PATH,
    write: bool = True,
) -> dict[str, Any]:
    """Append new ex-dividend events from TDX gbbq to dividend_factors."""
    data_root = Path(data_root)
    latest = _aggregate_latest_event_time("dividend_factors", data_root)
    all_events = _load_gbbq_dividend_cached(gbbq_path)
    if not len(all_events):
        raise ValueError("empty gbbq dividend event history")
    cutoff = pd.Timestamp(latest) if latest else pd.Timestamp("2016-01-01")
    all_events = all_events[all_events["time"] >= pd.Timestamp("2016-01-01")]
    end_ts = pd.Timestamp(trade_date) if trade_date else None
    new_events = all_events[all_events["time"] > cutoff].copy()
    if end_ts is not None:
        new_events = new_events[new_events["time"] <= end_ts]
        all_events = all_events[all_events["time"] <= end_ts]
    base = data_root / FIN_REL_DIRS["dividend_factors"]
    # New symbols with no official file still need their full event history.
    known = {p.stem.upper() for p in base.glob("*.parquet")} if base.is_dir() else set()
    new_symbols = set(new_events["Symbol"].astype(str)) - known
    parts: list[pd.DataFrame] = []
    if len(new_symbols):
        full_new = all_events[all_events["Symbol"].astype(str).isin(new_symbols)].copy()
        parts.append(full_new)
        all_events = pd.concat([all_events, full_new]).drop_duplicates()
    if len(new_events):
        parts.append(new_events)
    if not parts:
        return {
            "dataset": "dividend_factors",
            "latest_official": latest,
            "rows_added": 0,
            "source": "gbbq",
        }
    work = (
        pd.concat(parts, ignore_index=True)
        .drop_duplicates(
            subset=["Symbol", "time", "type", "stockBonus", "interest"],
            keep="last",
        )
        .reset_index(drop=True)
    )
    # Existing symbols need previous cumulative factor as the starting point.
    prior_factor: dict[str, float] = {}
    for sym in sorted(set(work["Symbol"].astype(str))):
        path = base / f"{sym}.parquet"
        if path.is_file():
            old = pd.read_parquet(path, columns=["time", "adj_factor"])
            if len(old):
                valid = old["adj_factor"].dropna()
                prior_factor[sym] = float(valid.iloc[-1]) if len(valid) else 1.0
        else:
            prior_factor[sym] = 1.0
    prev_lookup = _prev_close_lookup(work, data_root)
    factors = np.full(len(work), np.nan, dtype=np.float64)
    for sym, group in work.sort_values(["Symbol", "time", "type"]).groupby(
        "Symbol", sort=False
    ):
        cum = prior_factor.get(str(sym), 1.0)
        has_valid = True
        for idx in group.index:
            ts = pd.Timestamp(work.at[idx, "time"])
            etype = str(work.at[idx, "type"])
            date_key = ts.strftime("%Y%m%d")
            prev = prev_lookup.get((str(sym), date_key))
            if etype == "15":
                factors[idx] = cum
                continue
            if prev is not None and prev > 0:
                cash = float(work.at[idx, "interest"]) / 10.0
                bonus = float(work.at[idx, "stockBonus"]) / 10.0
                allot = float(work.at[idx, "allotment"]) / 10.0
                aprice = float(work.at[idx, "allotPrice"])
                ref = (prev - cash + aprice * allot) / (1.0 + bonus + allot)
                if ref > 0:
                    cum *= prev / ref
                    has_valid = True
            if has_valid:
                factors[idx] = cum
    work["adj_factor"] = factors
    out_cols = [
        "time",
        "type",
        "interest",
        "allotPrice",
        "stockBonus",
        "allotment",
        "Symbol",
        "adj_factor",
    ]
    work = work[out_cols]
    stats = merge_fin_rows(work, "dividend_factors", data_root, write=write)
    stats["dataset"] = "dividend_factors"
    stats["latest_official"] = latest
    stats["source"] = "tdx_gbbq"
    return stats


# ---------------------------------------------------------------------------
# etf_adjust_factors (incremental) & etf_kline
# ---------------------------------------------------------------------------
def _trading_dates(tushare_root: Path, start: str, end: str) -> list[str]:
    try:
        cal = load_trade_calendar(
            tushare_root, start_date=start, end_date=end
        )
        return sorted(cal["TradingDate"].astype(str).unique())
    except Exception:  # noqa: BLE001
        days = pd.bdate_range(pd.Timestamp(start), pd.Timestamp(end))
        return [d.strftime("%Y%m%d") for d in days]


def update_etf_adjust_factors(
    data_root: str | Path,
    trade_date: str,
    *,
    tdx_root: str | Path = DEFAULT_TDX_DIR,
    tushare_root: str | Path = DEFAULT_TUSHARE_DIR,
    gbbq_path: str | Path | None = None,
    online: bool = False,
    write: bool = True,
    workers: int = 8,
) -> dict[str, Any]:
    """Append daily ETF adjustment-factor rows while keeping official history."""
    data_root = Path(data_root)
    trade_date = str(trade_date).replace("-", "")[:8]
    tdx_path = Path(tdx_root)
    tushare_path = Path(tushare_root)
    gbbq = Path(gbbq_path) if gbbq_path else tdx_path / "T0002" / "hq_cache" / "gbbq"
    base = data_root / FIN_REL_DIRS["etf_adjust_factors"]
    existing_syms = (
        {p.stem.upper() for p in base.glob("*.parquet")} if base.is_dir() else set()
    )
    funds = _discover_funds(tdx_path, trade_date)
    fund_map = dict(funds)
    prev_dates = sorted(
        p.name[3:]
        for p in (data_root / ETF_KLINE_REL).glob("dt=*")
        if p.name[3:].isdigit() and p.name[3:] < trade_date
    )
    kline_syms: set[str] = set()
    if prev_dates:
        prev = pd.read_parquet(
            partition_path(data_root, ETF_KLINE_REL, prev_dates[-1]),
            columns=["symbol"],
        )
        kline_syms = set(prev["symbol"].astype(str))
    target = partition_path(data_root, ETF_KLINE_REL, trade_date)
    if not target.is_file():
        return {
            "dataset": "etf_adjust_factors",
            "skipped": "missing target etf_kline",
            "rows_added": 0,
        }
    bars = pd.read_parquet(target, columns=["symbol", "close"])
    current = bars.set_index("symbol")["close"].to_dict()
    symbols = sorted(existing_syms | kline_syms | current.keys())
    calendar = data_root / "2_base_sector/trading_calendar/trading_days.parquet"
    if calendar.is_file():
        cal = pd.read_parquet(calendar)
        opened = cal.loc[cal["IsTradingDay"].astype(int).eq(1), "TradingDate"]
        trade_dates = sorted(set(_norm_date_series(opened)))
    else:
        trade_dates = _trading_dates(tushare_path, "20160101", trade_date)
    if trade_date not in trade_dates:
        raise RuntimeError(f"missing trading calendar entry for {trade_date}")
    raw_events = _load_gbbq_etf_cached(gbbq, trade_date)
    em_map: dict[str, Any] = {}
    if online:
        em_map = load_em_fund_events_batch(
            symbols,
            refresh=True,
            workers=max(1, min(workers + 4, 16)),
            offline=False,
        )
    else:
        em_map = load_em_fund_events_batch(
            symbols,
            workers=1,
            offline=True,
        )
    events: dict[str, list[dict[str, Any]]] = {}
    for sym in symbols:
        events[sym] = merge_em_dividend_events(
            raw_events.get(sym, []), em_map.get(sym)
        )
    # map events to effective trading dates once, restricted to new dates per
    # symbol is done while iterating below.
    from bisect import bisect_left

    def _effective(event_date: str, floor_date: str) -> str | None:
        idx = bisect_left(trade_dates, event_date)
        if idx >= len(trade_dates):
            return None
        eff = trade_dates[idx]
        if eff > trade_date or eff <= floor_date:
            return None
        return eff

    # Load the actual preceding session only for cash events. Never let an
    # ex-date close or an old .day file replace the preceding session's bar.
    closes: dict[str, dict[str, float]] = {}

    def previous_close(symbol: str, ex_date: str) -> float:
        index = bisect_left(trade_dates, ex_date)
        if index:
            day = trade_dates[index - 1]
            if day not in closes:
                kp = partition_path(data_root, ETF_KLINE_REL, day)
                closes[day] = {}
                if kp.is_file():
                    frame = pd.read_parquet(kp, columns=["symbol", "close"])
                    closes[day] = frame.set_index("symbol")["close"].to_dict()
            price = closes[day].get(symbol, np.nan)
            if np.isfinite(price) and price > 0:
                return float(price)
            if symbol in fund_map:
                local = _read_day_file(fund_map[symbol])
                match = local.loc[local["date"].eq(day), "close"]
                if len(match) and match.iloc[-1] > 0:
                    return float(match.iloc[-1])
        raise ValueError(f"{symbol} {ex_date}: missing pre-dividend close")

    new_frames: list[pd.DataFrame] = []
    cols = dataset_columns("etf_adjust_factors")
    # A new listing can appear in the weekly ETF bars before the vendor
    # publishes its first adjustment file. Seed from its actual quote history.
    seed_bars = {}
    missing = (kline_syms | current.keys()) - existing_syms
    if missing:
        with duckdb.connect() as con:
            quotes = con.execute(
                """
                SELECT symbol, strftime(time, '%Y%m%d') AS date, close
                FROM read_parquet(?)
                WHERE symbol IN (SELECT unnest(?)) AND time <= ?
                ORDER BY symbol, time
                """,
                [
                    (data_root / ETF_KLINE_REL / "dt=*" / "data.parquet").as_posix(),
                    sorted(missing),
                    pd.Timestamp(trade_date),
                ],
            ).fetchdf()
        seed_bars = dict(iter(quotes.groupby("symbol")))
    # cache last official row per symbol
    for sym in symbols:
        path = base / f"{sym}.parquet"
        exists = path.is_file()
        if not exists:
            day_path = fund_map.get(sym)
            day_df = (
                _read_day_file(day_path)
                if day_path
                else pd.DataFrame(columns=["date", "close"])
            )
            if sym in seed_bars:
                history = seed_bars[sym][["date", "close"]]
                day_df = (
                    pd.concat([day_df, history], ignore_index=True)
                    .drop_duplicates("date", keep="last")
                    .sort_values("date")
                )
            if day_df.empty:
                continue
            frame = build_etf_factor_frame(
                sym,
                day_df,
                events.get(sym, []),
                end_date=trade_date,
                tushare_root=tushare_path,
            )
            if len(frame):
                new_frames.append(frame)
            continue
        old = pd.read_parquet(path, columns=["time", "type", "adj_factor"])
        if not len(old):
            continue
        old = old.sort_values("time")
        last_date = pd.Timestamp(old["time"].iloc[-1]).strftime("%Y%m%d")
        new_dates = [d for d in trade_dates if d > last_date and d <= trade_date]
        if not new_dates:
            continue
        valid = old["adj_factor"].dropna()
        factor = float(valid.iloc[-1]) if len(valid) else 1.0
        new_set = set(new_dates)
        per_date: dict[str, dict[str, Any]] = {}
        for ev in events.get(sym, []):
            effective = _effective(str(ev["date"]), last_date)
            if effective is None or effective not in new_set:
                continue
            rec = per_date.setdefault(
                effective,
                {
                    "has1": False,
                    "has11": False,
                    "interest": 0.0,
                    "stock_bonus": 0.0,
                },
            )
            if int(ev.get("category", 0)) == 1:
                rec["has1"] = True
                rec["interest"] = float(ev.get("interest", 0.0))
            else:
                rec["has11"] = True
                rec["stock_bonus"] = float(ev.get("stock_bonus", 0.0))
        rows: list[dict[str, Any]] = []
        for ds in new_dates:
            typ = "0"
            interest = 0.0
            stock_bonus = 0.0
            if ds in per_date:
                ev = per_date[ds]
                interest = float(ev["interest"])
                s_val = float(ev["stock_bonus"]) if ev["has11"] else 1.0
                if ev["has1"]:
                    typ = "1+11" if ev["has11"] else "1"
                    prev_close = previous_close(sym, ds)
                    adjusted = prev_close - s_val * (interest / 10.0)
                    if adjusted <= 0:
                        raise ValueError(f"{sym} {ds}: invalid ex-dividend price")
                    factor = factor * s_val * prev_close / adjusted
                else:
                    typ = "11"
                    factor *= s_val
                stock_bonus = float(ev["stock_bonus"])
            rows.append(
                {
                    "time": pd.Timestamp(ds),
                    "type": typ,
                    "interest": interest,
                    "allotPrice": 0.0,
                    "stockBonus": stock_bonus,
                    "allotment": 0.0,
                    "Symbol": sym,
                    "adj_factor": factor,
                }
            )
        if rows:
            new_frames.append(pd.DataFrame(rows, columns=cols))
    if not new_frames:
        return {
            "dataset": "etf_adjust_factors",
            "trade_date": trade_date,
            "rows_added": 0,
            "symbols_with_new": 0,
            "files_written": 0,
        }
    frame = pd.concat(new_frames, ignore_index=True)
    stats = merge_fin_rows(frame, "etf_adjust_factors", data_root, write=write)
    stats["dataset"] = "etf_adjust_factors"
    stats["trade_date"] = trade_date
    stats["source"] = "tdx_gbbq_em_cache"
    return stats


def _tdx_reader():
    tools_dir = Path(__file__).resolve().parents[2]
    if str(tools_dir) not in sys.path:
        sys.path.insert(0, str(tools_dir))
    import tdx_reader

    return tdx_reader


def _parse_tdx_etf_day(path: Path, target_date: str, suffix: str) -> list[dict[str, Any]]:
    try:
        raw = path.read_bytes()
    except OSError:
        return []
    if len(raw) < 32:
        return []
    arr = np.frombuffer(raw, dtype=ETF_DAY_DTYPE)
    if not len(arr):
        return []
    target = int(target_date)
    hits = arr[arr["date"] == target]
    rows: list[dict[str, Any]] = []
    vol_scale = 100.0 if suffix == "SZ" else 1.0
    for r in hits:
        vol = float(r["volume"])
        if suffix == "SH" and int(r["volume"]) == 4294967295:
            vol = np.nan
        rows.append(
            {
                "symbol": f"{path.stem[2:]}.{suffix}",
                "time": pd.Timestamp(str(target)),
                "open": float(r["open"]) / 1000.0,
                "high": float(r["high"]) / 1000.0,
                "low": float(r["low"]) / 1000.0,
                "close": float(r["close"]) / 1000.0,
                "volume": float(np.float32(vol * vol_scale)),
                "amount": float(_tdx_reader().quantdb_amount(r["amount"])),
            }
        )
    return rows


def update_etf_kline(
    data_root: str | Path,
    trade_date: str,
    *,
    tdx_root: str | Path = DEFAULT_TDX_DIR,
    online: bool = False,
    client: TushareApiClient | None = None,
    write: bool = True,
) -> dict[str, Any]:
    data_root = Path(data_root)
    trade_date = str(trade_date).replace("-", "")[:8]
    out_path = partition_path(data_root, ETF_KLINE_REL, trade_date)
    if out_path.is_file():
        existing = pd.read_parquet(out_path)
        return {
            "dataset": "etf_kline",
            "trade_date": trade_date,
            "rows": int(len(existing)),
            "skipped": "partition already exists",
        }
    # Official ETF universe: prior official etf_kline symbols + ETF adjustment
    # factor symbols; new listings are added from Tushare fund_basic when online.
    adjust_syms = {
        p.stem.upper()
        for p in (data_root / "3_financial_data" / "etf_adjust_factors").glob(
            "*.parquet"
        )
    }
    prev_dates = sorted(
        p.name[3:]
        for p in (data_root / ETF_KLINE_REL).glob("dt=*")
        if p.name[3:].isdigit() and p.name[3:] < trade_date
    )
    prev_syms: set[str] = set()
    if prev_dates:
        prev = pd.read_parquet(
            partition_path(data_root, ETF_KLINE_REL, prev_dates[-1]),
            columns=["symbol"],
        )
        prev_syms = set(prev["symbol"].astype(str))
    universe = prev_syms | adjust_syms
    client = client or TushareApiClient(offline=not online)
    try:
        basic = client.fund_basic(refresh=online)
        if len(basic):
            dates = _norm_date_series(basic["list_date"])
            listed = (
                basic["status"].eq("L")
                & dates.str.len().eq(8)
                & dates.le(trade_date)
                & basic["name"].str.contains("ETF", na=False)
            )
            # Include resumed funds even if the prior bar or adjustment file
            # is missing. Exclude funds that have not yet listed.
            registered = set(basic.loc[listed, "ts_code"].str.upper())
            universe.update(registered)
    except Exception as exc:  # noqa: BLE001
        log.warning("fund_basic unavailable, retaining prior ETF pool: %s", exc)
    local_rows: list[dict[str, Any]] = []
    tdx_path = Path(tdx_root)
    if tdx_path.is_dir():
        for mkt, suffix in (("sh", "SH"), ("sz", "SZ")):
            folder = tdx_path / "vipdoc" / mkt / "lday"
            if not folder.is_dir():
                continue
            for day_file in folder.glob("*.day"):
                code = day_file.stem[2:]
                if not code.startswith(ETF_PREFIXES):
                    continue
                sym = f"{code}.{suffix}"
                if universe and sym not in universe:
                    continue
                local_rows.extend(
                    _parse_tdx_etf_day(day_file, trade_date, suffix)
                )
    rows = list(local_rows)
    if online or getattr(client, "offline", False):
        try:
            raw = client.fund_daily(trade_date, refresh=online)
            if len(raw):
                raw = raw.copy()
                raw["ts_code"] = raw["ts_code"].astype(str).str.upper()
                raw = raw[
                    raw["ts_code"].str.startswith(ETF_PREFIXES)
                    & raw["ts_code"].isin(universe)
                    & _norm_date_series(raw["trade_date"]).eq(trade_date)
                ]
                if len(raw):
                    online_frame = pd.DataFrame(
                        {
                            "symbol": raw["ts_code"].astype(str),
                            "time": pd.Timestamp(trade_date),
                            "open": pd.to_numeric(raw["open"], errors="coerce"),
                            "high": pd.to_numeric(raw["high"], errors="coerce"),
                            "low": pd.to_numeric(raw["low"], errors="coerce"),
                            "close": pd.to_numeric(raw["close"], errors="coerce"),
                            "volume": (
                                pd.to_numeric(raw["vol"], errors="coerce") * 100.0
                            ).astype("float32").astype(float),
                            "amount": _tdx_reader().quantdb_amount(
                                pd.to_numeric(raw["amount"], errors="coerce")
                                * 1000.0
                            ),
                        }
                    )
                    online_frame = online_frame.dropna(
                        subset=["symbol", "open", "high", "low", "close", "volume", "amount"]
                    )
                    # online exact source replaces local rows; keep local rows
                    # for symbols not returned by Tushare.
                    online_syms = set(online_frame["symbol"].astype(str))
                    rows = [
                        r for r in local_rows if r["symbol"] not in online_syms
                    ] + online_frame.to_dict("records")
        except Exception as exc:  # noqa: BLE001
            log.log(logging.WARNING if online else logging.DEBUG, "fund_daily: %s", exc)
    if not rows:
        return {
            "dataset": "etf_kline",
            "trade_date": trade_date,
            "rows": 0,
            "skipped": "no local/online ETF bars for date",
        }
    frame = pd.DataFrame(rows, columns=ETF_KLINE_COLUMNS)
    frame = frame.drop_duplicates("symbol", keep="last").sort_values(
        "symbol"
    ).reset_index(drop=True)
    if len(frame) < len(prev_syms) * 0.9 or frame["volume"].isna().any():
        raise ValueError(
            f"{trade_date}: incomplete ETF bars ({len(frame)} vs {len(prev_syms)} "
            f"previous, {frame['volume'].isna().sum()} missing volumes)"
        )
    if write:
        atomic_write_parquet(frame, out_path)
    return {
        "dataset": "etf_kline",
        "trade_date": trade_date,
        "rows": int(len(frame)),
        "symbols": int(frame["symbol"].nunique()),
        "out": str(out_path),
    }


# ---------------------------------------------------------------------------
# external formula snapshots (factor_dictionary / etf_factors)
# ---------------------------------------------------------------------------
def update_factor_dictionary_partition(
    data_root: str | Path,
    end_date: str,
    *,
    workers: int = 8,
    cache_size: int = 16,
    force: bool = False,
    write: bool = True,
) -> dict[str, Any]:
    data_root = Path(data_root)
    end_date = str(end_date).replace("-", "")[:8]
    target = data_root / "6_ml_datasets" / "factor_dictionary" / f"dt={end_date}" / "data.parquet"
    if target.is_file() and not force:
        df = pd.read_parquet(target, columns=["symbol"])
        return {
            "dataset": "factor_dictionary",
            "end_date": end_date,
            "rows": int(len(df)),
            "skipped": "partition already exists",
            "output": str(target),
        }
    if not partition_path(data_root, "6_ml_datasets/l1_l2_factors", end_date).is_file():
        return {
            "dataset": "factor_dictionary",
            "end_date": end_date,
            "skipped": "waiting for same-day l1_l2_factors",
        }
    rep = build_factor_dictionary_snapshot(
        end_date,
        out_root=data_root / "6_ml_datasets",
        data_root=data_root,
        workers=workers,
        cache_size=cache_size,
        write=write,
    )
    return rep


def update_etf_factors_partition(
    data_root: str | Path,
    end_date: str,
    *,
    cache_size: int = 32,
    force: bool = False,
    write: bool = True,
) -> dict[str, Any]:
    data_root = Path(data_root)
    end_date = str(end_date).replace("-", "")[:8]
    target = data_root / "6_ml_datasets" / "etf_factors" / f"dt={end_date}" / "data.parquet"
    if target.is_file() and not force:
        df = pd.read_parquet(target, columns=["symbol"])
        return {
            "dataset": "etf_factors",
            "end_date": end_date,
            "rows": int(len(df)),
            "skipped": "partition already exists",
            "output": str(target),
        }
    kline_path = partition_path(data_root, ETF_KLINE_REL, end_date)
    if not kline_path.is_file():
        return {
            "dataset": "etf_factors",
            "end_date": end_date,
            "skipped": f"missing etf_kline partition {kline_path}",
        }
    rep = build_etf_factor_snapshot(
        end_date,
        out_root=data_root,
        data_root=data_root,
        panel_refresh=True,
        cache_size=cache_size,
        write=write,
    )
    rep["dataset"] = "etf_factors"
    return rep


# ---------------------------------------------------------------------------
# daily_unadjusted (upstream input, self-updated from local TDX day files)
# ---------------------------------------------------------------------------
def _stock_day_evidence(root: Path, day: str, is_stock) -> tuple[set, set]:
    """Require trades seen today. Use previous coverage if minute data lags."""
    daily = "1_kline_data/daily_unadjusted"
    previous = set()
    for date in reversed(list_partition_dates(root, daily)):
        if date >= day:
            continue
        path = partition_path(root, daily, date)
        if path.is_file():
            symbols = pd.read_parquet(path, columns=["symbol"]).symbol
            previous = {s for s in symbols if is_stock(s)}
            break
    minute = partition_path(root, "1_kline_data/min1_kline", day)
    if not minute.is_file():
        return set(), previous
    start = pd.Timestamp(day)
    with duckdb.connect() as con:
        rows = con.execute(
            """
            SELECT symbol, max(volume) FROM read_parquet(?)
            WHERE time >= ? AND time < ?
            GROUP BY symbol
            """,
            [str(minute), start, start + pd.Timedelta(days=1)],
        ).fetchall()
    active = set()
    for symbol, volume in rows:
        if not is_stock(symbol):
            continue
        if volume and volume > 0:
            active.add(symbol)
        elif volume == 0:
            # A suspension or pre-listing placeholder need not have a .day bar.
            previous.discard(symbol)
    return active, previous


def _stock_day_gap(stocks: set, active: set, previous: set) -> str | None:
    missing = active - stocks
    if missing:
        return f"missing {len(missing)} traded minute stocks: {sorted(missing)[:5]}"
    # Use the delivery check's 90% floor independently on each exchange.
    # Allow turnover in the listed universe, but don't let IPOs mask an outage.
    for suffix in (".SH", ".SZ", ".BJ"):
        prior = {s for s in previous if s.endswith(suffix)}
        retained = len(prior & stocks)
        if retained < len(prior) * 0.9:
            return f"incomplete {suffix} daily coverage: {retained}/{len(prior)}"
    return None


def update_daily_unadjusted(
    data_root: str | Path,
    trade_date: str,
    *,
    tdx_root: str | Path = DEFAULT_TDX_DIR,
    write: bool = True,
) -> dict[str, Any]:
    """Create target-date ``daily_unadjusted`` from local TDX ``.day`` files."""
    from backend.shared.stock_utils import StockCodeUtil

    data_root = Path(data_root)
    trade_date = str(trade_date).replace("-", "")[:8]
    out_dir = data_root / "1_kline_data" / "daily_unadjusted" / f"dt={trade_date}"
    out_path = out_dir / "data.parquet"
    reader = _tdx_reader()

    def is_stock(symbol):
        if not is_a_share(symbol):
            return False
        code, market = StockCodeUtil.split_suffix(symbol)
        return reader.is_stock_day_code(market.lower(), code)

    active, previous = _stock_day_evidence(data_root, trade_date, is_stock)
    expected = set()
    if out_path.is_file():
        old = pd.read_parquet(out_path, columns=["symbol"])
        stocks = old.symbol.map(is_stock)
        expected = set(old.loc[stocks, "symbol"])
        gap = _stock_day_gap(expected, active, previous)
        if not gap and len(old) == len(expected) and expected:
            return {
                "dataset": "daily_unadjusted",
                "trade_date": trade_date,
                "rows": int(len(old)),
                "skipped": "partition already exists",
            }
        if not (out_dir / ".tdxlocal").is_file():
            reason = gap or "invalid or duplicate symbols"
            raise ValueError(f"invalid unmarked stock partition: {out_path}: {reason}")

    target = int(trade_date)
    frames: list[pd.DataFrame] = []
    tdx_path = Path(tdx_root)
    for mkt, suffix in (("sh", "SH"), ("sz", "SZ"), ("bj", "BJ")):
        folder = tdx_path / "vipdoc" / mkt / "lday"
        if not folder.is_dir():
            continue
        for path in folder.glob("*.day"):
            stem = path.stem
            if len(stem) != 8 or stem[:2].lower() != mkt:
                continue
            code = stem[2:]
            if not reader.is_stock_day_code(mkt, code):
                continue
            day = reader.read_day_frame(path, after_date=target)
            if day.empty:
                continue
            hit = day[day["date"].astype(int) == target]
            if hit.empty:
                continue
            row = hit.iloc[-1]
            frames.append(
                pd.DataFrame(
                    [
                        {
                            "symbol": f"{code}.{suffix}",
                            "time": pd.Timestamp(trade_date),
                            "open": float(row["open"]),
                            "high": float(row["high"]),
                            "low": float(row["low"]),
                            "close": float(row["close"]),
                            "volume": float(row["volume"]),
                            "amount": float(reader.quantdb_amount(row["amount"])),
                        }
                    ]
                )
            )
    if not frames and expected:
        raise ValueError(f"{trade_date}: cannot rebuild mixed local stock bars")
    if not frames:
        return {
            "dataset": "daily_unadjusted",
            "trade_date": trade_date,
            "rows": 0,
            "skipped": "no local TDX day rows for date",
        }
    frame = pd.concat(frames, ignore_index=True)
    stocks = set(frame.symbol)
    gap = _stock_day_gap(stocks, active, previous)
    if gap:
        raise ValueError(f"{trade_date}: {gap}")
    if not expected.issubset(stocks):
        raise ValueError(f"{trade_date}: incomplete replacement stock bars")
    if frame.symbol.duplicated().any():
        raise ValueError(f"{trade_date}: duplicate local stocks")
    frame = frame[
        ["symbol", "time", "open", "high", "low", "close", "volume", "amount"]
    ].sort_values("symbol").reset_index(drop=True)
    if write:
        atomic_write_parquet(frame, out_path)
        (out_dir / ".tdxlocal").touch()
    return {
        "dataset": "daily_unadjusted",
        "trade_date": trade_date,
        "rows": int(len(frame)),
        "symbols": int(frame["symbol"].nunique()),
        "out": str(out_path),
    }


# ---------------------------------------------------------------------------
# orchestrator for the 15 non-daily datasets
# ---------------------------------------------------------------------------
def update_reference_datasets(
    data_root: str | Path,
    trade_date: str,
    *,
    datasets: Iterable[str] | None = None,
    tdx_root: str | Path = DEFAULT_TDX_DIR,
    tushare_root: str | Path = DEFAULT_TUSHARE_DIR,
    gpcw_dir: str | Path = DEFAULT_GPCW_DIR,
    online: bool = False,
    refresh: bool = False,
    write: bool = True,
    workers: int = 8,
    cache_size: int = 16,
    force_factor_snapshots: bool = False,
    refresh_etf_bars: bool = False,
    fetch_board_config: bool = False,
    gbbq_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run the self-update chain for low-frequency/external datasets."""
    data_root = Path(data_root)
    trade_date = str(trade_date).replace("-", "")[:8]
    requested = list(datasets or ALL_LOW_FREQ_DATASETS)
    requested_set = set(requested)
    client = TushareApiClient(offline=not online)
    report: dict[str, Any] = {
        "date": trade_date,
        "root": str(data_root),
        "online": online,
        "datasets": {},
    }

    def _safe(name: str, fn: Any) -> None:
        try:
            report["datasets"][name] = fn()
        except Exception as exc:  # noqa: BLE001
            log.exception("%s update failed", name)
            report["datasets"][name] = {
                "dataset": name,
                "error": f"{type(exc).__name__}: {exc}",
            }

    if "daily_unadjusted" in requested_set:
        _safe(
            "daily_unadjusted",
            lambda: update_daily_unadjusted(
                data_root, trade_date, tdx_root=tdx_root, write=write
            ),
        )
    if "trading_calendar" in requested_set:
        _safe(
            "trading_calendar",
            lambda: update_trading_calendar(
                data_root,
                tushare_root=tushare_root,
                online=online,
                client=client,
                write=write,
            ),
        )
    fin_sel = [d for d in FIN_DATASETS if d in requested_set]
    if fin_sel:
        _safe(
            "financial_panels",
            lambda: update_financial_datasets(
                data_root,
                trade_date=trade_date,
                datasets=fin_sel,
                gpcw_dir=gpcw_dir,
                tushare_root=tushare_root,
                source="auto",
                online=online,
                client=client,
                write=write,
            ),
        )
    if "instrument_detail" in requested_set:
        _safe(
            "instrument_detail",
            lambda: update_instrument_detail(
                data_root,
                trade_date,
                tdx_root=tdx_root,
                tushare_root=tushare_root,
                client=client,
                online=online,
                refresh=refresh,
                write=write,
            ),
        )
    if "sector_concept" in requested_set:
        _safe(
            "sector_concept",
            lambda: update_sector_concept(
                data_root,
                trade_date,
                tdx_root=tdx_root,
                fetch_board_config=fetch_board_config,
                tushare_root=tushare_root,
                client=client,
                online=online,
                refresh=refresh,
                write=write,
            ),
        )
    if "index_weights" in requested_set:
        _safe(
            "index_weights",
            lambda: update_index_weights(
                data_root,
                trade_date,
                client=client,
                online=online,
                refresh=refresh,
                write=write,
            ),
        )
    if "dividend_factors" in requested_set:
        _safe(
            "dividend_factors",
            lambda: update_dividend_factors(
                data_root,
                trade_date,
                gbbq_path=gbbq_path or Path(tdx_root) / "T0002/hq_cache/gbbq",
                write=write,
            ),
        )
    if "etf_kline" in requested_set:
        _safe(
            "etf_kline",
            lambda: update_etf_kline(
                data_root,
                trade_date,
                tdx_root=tdx_root,
                online=online or refresh_etf_bars,
                client=None if refresh_etf_bars and not online else client,
                write=write,
            ),
        )
    if "etf_adjust_factors" in requested_set:
        _safe(
            "etf_adjust_factors",
            lambda: update_etf_adjust_factors(
                data_root,
                trade_date,
                tdx_root=tdx_root,
                gbbq_path=gbbq_path,
                tushare_root=tushare_root,
                online=online,
                write=write,
                workers=workers,
            ),
        )
    if "factor_dictionary" in requested_set:
        _safe(
            "factor_dictionary",
            lambda: update_factor_dictionary_partition(
                data_root,
                trade_date,
                workers=workers,
                cache_size=cache_size,
                force=force_factor_snapshots,
                write=write,
            ),
        )
    if "etf_factors" in requested_set:
        for required in ("etf_kline", "etf_adjust_factors"):
            dep = report["datasets"].get(required, {})
            if dep.get("error") or dep.get("skipped") not in (
                None, "partition already exists",
            ):
                report["datasets"]["etf_factors"] = {
                    "dataset": "etf_factors",
                    "skipped": f"waiting for {required}",
                }
                return report
        _safe(
            "etf_factors",
            lambda: update_etf_factors_partition(
                data_root,
                trade_date,
                cache_size=max(cache_size * 2, 32),
                force=force_factor_snapshots,
                write=write,
            ),
        )
    return report


def reference_issues(datasets: dict) -> dict[str, str]:
    """Distinguish idempotent reruns from missing inputs and nested failures."""
    issues = {}
    for name, item in datasets.items():
        if name == "financial_panels" and "error" not in item:
            issues.update(reference_issues(item))
            continue
        reason = item.get("error") or item.get("source_errors")
        skipped = item.get("skipped")
        if skipped and skipped != "partition already exists":
            reason = reason or skipped
        if item.get("formula_errors"):
            reason = f"{item['formula_errors']} formula errors"
        archive = item.get("concept_archive", {})
        if archive and archive.get("status") not in {"exists", "archived", "ready"}:
            reason = archive["status"]
        industry = item.get("industry_archive", {})
        if industry and industry.get("status") not in {"exists", "archived", "ready"}:
            reason = reason or f"industry_archive: {industry.get('status', 'unknown')}"
        if reason:
            issues[name] = str(reason)
    return issues
