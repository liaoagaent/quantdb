"""Build the legacy A-share ``instrument_detail`` snapshot from local sources."""

from __future__ import annotations

import logging
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common import DEFAULT_DATA_DIR, atomic_write_parquet
from .fin_schema import cache_dir, load_legacy_schemas, normalize_symbol
from .tdx_local import (
    DEFAULT_TDX_DIR,
    dycode_map,
    load_industry_map,
    parse_infoharbor_blocks,
    parse_regions,
    parse_specgpext,
    region_info,
)
from .tushare_api import TushareApiClient

log = logging.getLogger(__name__)

DEFAULT_TUSHARE_DIR = Path(r"D:\tushare-data")
INSTRUMENT_REL_DIR = "2_base_sector/instrument_detail"


def _schema_columns() -> list[str]:
    key = "2_base_sector/instrument_detail"
    return list(load_legacy_schemas()[key]["columns"])


def _fmt2(value: Any) -> str:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return "0.00"
    if not np.isfinite(f):
        return "0.00"
    return f"{f:.2f}"


def _limit_prices(
    pre_close: float,
    symbol: str,
    is_st: bool,
) -> tuple[str, str]:
    """Compute limit-up / limit-down prices using A-share board rules."""
    if not np.isfinite(pre_close) or pre_close <= 0:
        return "0.00", "0.00"
    code6 = symbol.split(".")[0]
    if code6.startswith(("688", "689", "300", "301", "302")):
        ratio = Decimal("0.20")
    elif code6.startswith(("4", "8", "92")):
        ratio = Decimal("0.30")
    else:
        # Official snapshot uses 10% for main board even on ST names
        ratio = Decimal("0.10")
    base = Decimal(str(pre_close))
    up = (base * (Decimal("1") + ratio)).quantize(
        Decimal("0.01"), rounding=ROUND_HALF_UP
    )
    down = (base * (Decimal("1") - ratio)).quantize(
        Decimal("0.01"), rounding=ROUND_HALF_UP
    )
    if code6.startswith(("4", "8", "92")):
        # Beijing exchange limit prices truncate to cents
        up = (base * (Decimal("1") + ratio)).quantize(
            Decimal("0.01"), rounding=ROUND_FLOOR
        )
        down = (base * (Decimal("1") - ratio)).quantize(
            Decimal("0.01"), rounding=ROUND_CEILING
        )
    return f"{up:.2f}", f"{down:.2f}"


def _load_tushare_local_dataset(
    root: Path, name: str, file: str
) -> pd.DataFrame:
    path = root / name / file
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_parquet(path)


def _load_latest_margin_symbols(tushare_root: Path, trade_date: str) -> set[str]:
    files = sorted((tushare_root / "margin_detail").rglob("*.parquet"))
    if not files:
        return set()
    frames = []
    for path in files[-3:]:
        try:
            frames.append(
                pd.read_parquet(path, columns=["ts_code", "trade_date"])
            )
        except Exception:
            continue
    if not frames:
        return set()
    df = pd.concat(frames, ignore_index=True)
    df = df[df["trade_date"].astype(str) <= str(trade_date)]
    if not len(df):
        return set()
    latest = df["trade_date"].astype(str).max()
    return set(df.loc[df["trade_date"].astype(str) == latest, "ts_code"].astype(str))


def _load_latest_hsgt_symbols(tushare_root: Path, trade_date: str) -> set[str]:
    files = sorted((tushare_root / "stock_hsgt").rglob("*.parquet"))
    if not files:
        return set()
    frames = []
    for path in files[-2:]:
        try:
            frames.append(pd.read_parquet(path))
        except Exception:
            continue
    if not frames:
        return set()
    df = pd.concat(frames, ignore_index=True)
    df = df[df["trade_date"].astype(str) <= str(trade_date)]
    if not len(df):
        return set()
    latest = df["trade_date"].astype(str).max()
    df = df[
        (df["trade_date"].astype(str) == latest)
        & (df["type_name"].isin(["沪股通(港>沪)", "深股通(港>深)"]))
    ]
    return set(df["ts_code"].astype(str))


def _latest_local_trade_date(data_dir: Path) -> str:
    base = data_dir / "1_kline_data" / "daily_unadjusted"
    dates = sorted(
        folder.name[3:]
        for folder in base.glob("dt=*")
        if folder.name[3:].isdigit()
    )
    if not dates:
        raise RuntimeError(f"no daily_unadjusted partitions under {base}")
    return dates[-1]


def build_instrument_detail_frame(
    trade_date: str,
    *,
    tdx_root: str | Path = DEFAULT_TDX_DIR,
    tushare_root: str | Path = DEFAULT_TUSHARE_DIR,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    client: TushareApiClient | None = None,
    refresh: bool = False,
) -> pd.DataFrame:
    trade_date = str(trade_date).replace("-", "")[:8]
    tdx_root = Path(tdx_root)
    tushare_root = Path(tushare_root)
    client = client or TushareApiClient()
    bak = client.bak_daily(trade_date, refresh=refresh)
    if bak.empty:
        raise RuntimeError(f"Tushare bak_daily returned no rows for {trade_date}")
    basic = client.daily_basic(trade_date, refresh=refresh)
    bak["ts_code"] = bak["ts_code"].astype(str).str.upper()
    basic["ts_code"] = basic["ts_code"].astype(str).str.upper()
    df = bak.merge(basic, on="ts_code", how="left", suffixes=("", "_basic"))

    stock_basic = _load_tushare_local_dataset(
        tushare_root, "stock_basic", "stock_basic.parquet"
    )
    stock_company = _load_tushare_local_dataset(
        tushare_root, "stock_company", "stock_company.parquet"
    )
    sb_map = stock_basic.set_index("ts_code").to_dict("index") if len(stock_basic) else {}
    sc_map = stock_company.set_index("ts_code").to_dict("index") if len(stock_company) else {}
    industry_map = load_industry_map(tdx_root)
    spec_biz = parse_specgpext(tdx_root)
    regions = parse_regions(tdx_root)
    dy_map = dycode_map(tdx_root)
    blocks = parse_infoharbor_blocks(tdx_root)
    hs300: set[str] = set()
    for block in blocks.values():
        if block.get("name") == "沪深300":
            hs300 = block.get("members", set())
            break
    report_map: dict[str, str] = {}
    ann_path = cache_dir() / "announcements.parquet"
    if ann_path.is_file():
        ann = pd.read_parquet(ann_path)
        ann = ann[ann["m_timetag"].astype(str) <= trade_date]
        if len(ann):
            ann = ann.sort_values(["Symbol", "m_timetag"]).drop_duplicates(
                "Symbol", keep="last"
            )
            report_map = dict(
                zip(
                    ann["Symbol"].astype(str).str.upper(),
                    ann["m_anntime"].astype(str),
                )
            )
    hsgt = _load_latest_hsgt_symbols(tushare_root, trade_date)
    rzrq = _load_latest_margin_symbols(tushare_root, trade_date)
    try:
        cb_underlying = client.active_cb_underlyings(refresh=refresh)
    except Exception as exc:  # pragma: no cover
        log.warning("cb_basic fetch failed: %s", exc)
        cb_underlying = set()
    try:
        new_share = client.new_share(refresh=refresh)
        ipo_map = (
            new_share.set_index("ts_code")["price"].to_dict()
            if len(new_share)
            else {}
        )
        ipo_date_map = (
            new_share.set_index("ts_code")["ipo_date"].to_dict()
            if len(new_share)
            else {}
        )
    except Exception as exc:  # pragma: no cover
        log.warning("new_share fetch failed: %s", exc)
        ipo_map = {}
        ipo_date_map = {}

    columns = _schema_columns()
    defaults = {
        "Symbol": "",
        "Name": "",
        "HqDate": trade_date,
        "HSStockKind": "1",
        "J_zgb": 0,
        "BelongHS300": "0",
        "BelongHSGT": "0",
        "BelongRZRQ": "0",
        "BelongHasKQZ": "0",
        "IsSTGP": "0",
        "IsQuitGP": "0",
        "IsHKGP": "0",
        "rs_hycode_sim": "",
        "rs_hyname": "",
        "blockzscode": "",
        "tdx_dycode": "",
        "tdx_dyname": "",
        "MainBusiness": "",
        "J_start": "0",
        "Zsz": "0.00",
        "Ltsz": "0.00",
        "FreeLtgb": 0,
        "IPO_Price": "0.00",
        "ZTPrice": "0.00",
        "DTPrice": "0.00",
        "fHSL": "0.00",
        "fLianB": "0.00",
        "ZAF": "0.00",
        "BetaValue": "0.00",
        "DynaPE": "0.00",
        "StaticPE_TTM": "0.00",
        "DYRatio": "0.00",
        "PB_MRQ": "0.00",
        "EverZTCount": "0",
        "YearZTDay": "0",
        "Unit": "100",
        "MinPrice": "0.01",
        "XsFlag": "2",
        "VolBase": "0.00",
        "DelayMin": "0",
        "QHVolBaseRate": "0",
        "HKVolBaseRate": "0",
        "IsQH": "0",
        "IsQQ": "0",
        "IsT0Fund": "0",
        "IsZCZGP": "0",
        "IsKzz": "0",
        "Kzz_HSCode": "0",
        "underly_setcode": "0",
        "underly_code": "",
        "ActiveCapital": 0,
        "emp_num": 0,
        "RecentGGJYDate": "0",
        "RecentHGDate": "0",
        "RecentIncentDate": "0",
        "NoticeDate_Recent": "0",
        "RecentReleaseDate": "0",
        "RecentDZDate": "0",
        "ReportDate": "0",
        "ZTDate_Recent": "0",
        "DTDate_Recent": "0",
        "TopDate_Recent": "0",
        "StopJYDate_Recent": "0",
    }
    rows: list[dict[str, Any]] = []
    for rec in df.itertuples(index=False):
        symbol = normalize_symbol(rec.ts_code)
        code6 = symbol.split(".")[0]
        row = {c: defaults.get(c, "") for c in columns}
        row["Symbol"] = symbol
        row["Name"] = str(getattr(rec, "name", "") or "")
        row["HqDate"] = trade_date
        prefix3 = code6[:3]
        if prefix3 in {"600", "601", "603", "605", "000", "001", "002", "003"}:
            row["HSStockKind"] = "1"
        elif prefix3 in {"300", "301", "302"}:
            row["HSStockKind"] = "3"
        elif prefix3 in {"688", "689"}:
            row["HSStockKind"] = "4"
        else:
            row["HSStockKind"] = "2"

        ind = industry_map.get(symbol)
        if ind:
            row["rs_hycode_sim"] = ind["rs_hycode_sim"]
            row["rs_hyname"] = ind["rs_hyname"]
            row["blockzscode"] = ind["blockzscode"]

        area = str(getattr(rec, "area", "") or "").strip()
        if not area:
            sb = sb_map.get(symbol, {})
            area = str(sb.get("area", "") or "").strip()
        if not area:
            sc = sc_map.get(symbol, {})
            area = str(sc.get("province", "") or "").strip()
        reg_code, reg_name = region_info(area, regions)
        if reg_code:
            row["tdx_dycode"] = dy_map.get(reg_code, "")
            row["tdx_dyname"] = reg_name

        row["MainBusiness"] = spec_biz.get(symbol, "")
        sb = sb_map.get(symbol, {})
        list_date = str(sb.get("list_date", "") or "").strip()
        if not list_date or list_date.lower() == "nan":
            list_date = str(ipo_date_map.get(symbol, "") or "").strip()
        if not list_date or list_date.lower() == "nan":
            list_date = "0"
        row["J_start"] = list_date
        ipo_price = ipo_map.get(symbol)
        if ipo_price is not None and np.isfinite(float(ipo_price)):
            row["IPO_Price"] = f"{float(ipo_price):.2f}"
        sc = sc_map.get(symbol, {})
        employees = sc.get("employees")
        if pd.notna(employees):
            row["emp_num"] = int(float(employees))
        row["BelongHS300"] = "1" if symbol in hs300 else "0"
        row["BelongHSGT"] = "1" if symbol in hsgt else "0"
        row["BelongRZRQ"] = "1" if symbol in rzrq else "0"
        row["BelongHasKQZ"] = "1" if symbol in cb_underlying else "0"

        name = row["Name"]
        is_st = "ST" in name.upper()
        row["IsSTGP"] = "1" if is_st else "0"
        row["IsQuitGP"] = "1" if "退" in name else "0"
        row["IsHKGP"] = "0"
        row["IsKzz"] = "0"
        # registration-system board rule
        if code6.startswith(("688", "689", "301", "302", "920")):
            row["IsZCZGP"] = "1"
        elif code6.startswith("300"):
            row["IsZCZGP"] = "1" if list_date >= "20200824" else "0"
        elif code6.startswith(("600", "601", "603", "605", "001", "002", "003")):
            row["IsZCZGP"] = "1" if list_date >= "20230410" else "0"

        close = float(getattr(rec, "close", np.nan))
        total_share = float(getattr(rec, "total_share_basic", np.nan))
        float_share = float(getattr(rec, "float_share_basic", np.nan))
        free_share = float(getattr(rec, "free_share", np.nan))
        # merged suffixes: daily_basic columns came from right side
        if not np.isfinite(total_share):
            total_share = float(getattr(rec, "total_share", np.nan))
        if not np.isfinite(float_share):
            float_share = float(getattr(rec, "float_share", np.nan))
        if np.isfinite(total_share):
            row["J_zgb"] = int(round(total_share * 10000 / 100.0) * 100)
        if np.isfinite(float_share):
            row["ActiveCapital"] = int(round(float_share * 10000 / 100.0) * 100)
        if np.isfinite(free_share):
            row["FreeLtgb"] = int(round(free_share * 10000 / 100.0) * 100)
        if np.isfinite(total_share) and np.isfinite(close):
            row["Zsz"] = _fmt2(total_share * close / 10000.0)
        if np.isfinite(float_share) and np.isfinite(close):
            row["Ltsz"] = _fmt2(float_share * close / 10000.0)
        row["fHSL"] = _fmt2(getattr(rec, "turn_over", np.nan))
        row["fLianB"] = _fmt2(getattr(rec, "vol_ratio", np.nan))
        row["ZAF"] = _fmt2(getattr(rec, "pct_change", np.nan))
        row["DynaPE"] = _fmt2(getattr(rec, "pe", np.nan))
        row["StaticPE_TTM"] = _fmt2(getattr(rec, "pe_ttm", np.nan))
        row["PB_MRQ"] = _fmt2(getattr(rec, "pb", np.nan))
        row["DYRatio"] = _fmt2(getattr(rec, "dv_ratio", np.nan))
        if symbol in report_map:
            row["ReportDate"] = report_map[symbol]
        pre_close = float(getattr(rec, "pre_close", np.nan))
        zt, dt = _limit_prices(pre_close, symbol, is_st)
        row["ZTPrice"] = zt
        row["DTPrice"] = dt
        rows.append(row)
    out = pd.DataFrame(rows, columns=columns)
    # preserve official dtypes from schema where present
    schema = load_legacy_schemas()["2_base_sector/instrument_detail"]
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


def build_instrument_detail(
    out_root: str | Path,
    trade_date: str,
    *,
    tdx_root: str | Path = DEFAULT_TDX_DIR,
    tushare_root: str | Path = DEFAULT_TUSHARE_DIR,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    client: TushareApiClient | None = None,
    refresh: bool = False,
    write: bool = True,
) -> dict[str, Any]:
    frame = build_instrument_detail_frame(
        trade_date,
        tdx_root=tdx_root,
        tushare_root=tushare_root,
        data_dir=data_dir,
        client=client,
        refresh=refresh,
    )
    path = (
        Path(out_root) / INSTRUMENT_REL_DIR / "instrument_list.parquet"
    )
    if write:
        atomic_write_parquet(frame, path)
    return {
        "dataset": "instrument_detail",
        "trade_date": str(trade_date),
        "rows": int(len(frame)),
        "symbols": int(frame["Symbol"].nunique()),
        "out": str(path),
    }
