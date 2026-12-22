"""Build legacy ``sector_concept`` membership snapshot from TDX local files."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from .common import atomic_write_parquet
from .fin_schema import is_a_share, normalize_symbol
from .tdx_local import (
    DEFAULT_TDX_DIR,
    load_industry_map,
    parse_infoharbor_blocks,
    parse_regions,
    parse_specgpext,
    parse_tdxzs3,
    region_info,
)

log = logging.getLogger(__name__)
DEFAULT_TUSHARE_DIR = Path(r"D:\tushare-data")
SECTOR_REL_DIR = "2_base_sector/sector_concept"
SECTOR_COLUMNS = ["SectorCode", "SectorName", "SectorType", "Symbol"]


def _local_area_map(tushare_root: Path) -> dict[str, str]:
    areas: dict[str, str] = {}
    basic_path = tushare_root / "stock_basic" / "stock_basic.parquet"
    if basic_path.is_file():
        df = pd.read_parquet(basic_path, columns=["ts_code", "area"])
        for code, area in zip(df["ts_code"].astype(str), df["area"].fillna("")):
            if str(area).strip():
                areas[code.upper()] = str(area).strip()
    company_path = tushare_root / "stock_company" / "stock_company.parquet"
    if company_path.is_file():
        df = pd.read_parquet(company_path, columns=["ts_code", "province"])
        for code, province in zip(df["ts_code"].astype(str), df["province"].fillna("")):
            key = code.upper()
            if key not in areas and str(province).strip():
                areas[key] = str(province).strip()
    return areas


def build_sector_members(
    *,
    tdx_root: str | Path = DEFAULT_TDX_DIR,
    tushare_root: str | Path = DEFAULT_TUSHARE_DIR,
    area_map: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Return ``SectorCode, SectorName, SectorType, Symbol`` rows.

    Sources (all local TDX/Tushare cache, no per-stock HTTP):
    - 行业一/二级: ``tdxhy.cfg`` + ``tdxzs3.cfg`` + ``incon.dat``
    - 概念/风格: ``infoharbor_block.dat`` + ``tdxzs3.cfg`` names
    - 地区: Tushare ``stock_basic.area`` / ``stock_company.province`` + ``tdxzs.cfg``
    """
    tdx_path = Path(tdx_root)
    tushare_path = Path(tushare_root)
    areas = _local_area_map(tushare_path)
    if area_map:
        for symbol, area in area_map.items():
            if str(area).strip():
                areas[normalize_symbol(symbol)] = str(area).strip()
    regions = parse_regions(tdx_path)
    catalog = parse_tdxzs3(tdx_path)
    spec_universe = set(parse_specgpext(tdx_path))
    rows: list[dict[str, str]] = []

    industry_map = load_industry_map(tdx_path)
    for symbol, item in industry_map.items():
        if spec_universe and symbol not in spec_universe:
            continue
        if not is_a_share(symbol):
            continue
        code = str(item.get("blockzscode", "")).strip()
        name = str(item.get("rs_hyname", "")).strip()
        if not code or not name:
            continue
        level = "行业板块(一级)" if int(code) < 881200 else "行业板块(二级)"
        rows.append(
            {
                "SectorCode": f"{code}.SH",
                "SectorName": name,
                "SectorType": level,
                "Symbol": symbol,
            }
        )

    universe = spec_universe or (set(industry_map) | set(areas))
    for symbol in sorted(s for s in universe if is_a_share(s)):
        area = areas.get(symbol, "")
        code, name = region_info(area, regions)
        if not code:
            continue
        rows.append(
            {
                "SectorCode": f"{code}.SH",
                "SectorName": name,
                "SectorType": "地区板块",
                "Symbol": symbol,
            }
        )

    blocks = parse_infoharbor_blocks(tdx_path)
    for code, block in blocks.items():
        members = block.get("members") or set()
        if not members:
            continue
        meta = catalog.get(code)
        if meta is None:
            continue
        name = meta["name"]
        sector_type = "风格板块" if code in {"880081", "880082"} else "概念板块"
        for symbol in sorted(members):
            rows.append(
                {
                    "SectorCode": f"{code}.SH",
                    "SectorName": name,
                    "SectorType": sector_type,
                    "Symbol": symbol,
                }
            )
    out = pd.DataFrame(rows, columns=SECTOR_COLUMNS)
    out = out.drop_duplicates(SECTOR_COLUMNS)
    out = out.sort_values(["SectorCode", "Symbol"]).reset_index(drop=True)
    return out


def build_sector_concept(
    out_root: str | Path,
    *,
    tdx_root: str | Path = DEFAULT_TDX_DIR,
    tushare_root: str | Path = DEFAULT_TUSHARE_DIR,
    area_map: dict[str, str] | None = None,
    write: bool = True,
) -> dict[str, Any]:
    frame = build_sector_members(
        tdx_root=tdx_root, tushare_root=tushare_root, area_map=area_map
    )
    path = Path(out_root) / SECTOR_REL_DIR / "sector_members.parquet"
    if write:
        atomic_write_parquet(frame, path)
    return {
        "dataset": "sector_concept",
        "rows": int(len(frame)),
        "sectors": int(frame["SectorCode"].nunique()),
        "symbols": int(frame["Symbol"].nunique()),
        "types": frame["SectorType"].value_counts().to_dict(),
        "out": str(path),
    }
