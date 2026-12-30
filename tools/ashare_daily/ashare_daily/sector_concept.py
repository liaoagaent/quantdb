"""Build legacy ``sector_concept`` membership snapshot from TDX local files."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import pandas as pd

from .common import REPO_ROOT, atomic_write_parquet
from .fin_schema import is_a_share, normalize_symbol
from .tdx_local import (
    DEFAULT_TDX_DIR,
    _read_gbk,
    load_industry_map,
    parse_infoharbor_blocks,
    parse_regions,
    parse_specgpext,
    parse_tdxzs3,
    region_info,
)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.shared.stock_utils import StockCodeUtil  # noqa: E402

log = logging.getLogger(__name__)
DEFAULT_TUSHARE_DIR = Path(r"D:\tushare-data")
SECTOR_REL_DIR = "2_base_sector/sector_concept"
SECTOR_COLUMNS = ["SectorCode", "SectorName", "SectorType", "Symbol"]


def _source_stamps(tdx_root: Path, names):
    """Detect replacement during extraction, including preserved file times."""
    cache = tdx_root / "T0002/hq_cache"
    result = {}
    for name in names:
        try:
            data = (cache / name).read_bytes()
            stamp = (cache / name).stat().st_mtime_ns
        except OSError:
            return {}
        if not data:
            return {}
        result[name] = (stamp, hashlib.sha256(data).hexdigest())
    return result


def concept_stamp(tdx_root: Path):
    return _source_stamps(
        tdx_root, ("infoharbor_block.dat", "specgpext.txt", "tdxzs3.cfg", "spblock.dat")
    )


def _check_session(root, day, stamp):
    if not stamp:
        return None, "missing_source"
    calendar = root / "2_base_sector/trading_calendar/trading_days.parquet"
    if not calendar.is_file():
        return None, "missing_calendar"
    days = pd.read_parquet(calendar, columns=["TradingDate", "IsTradingDay"])
    sessions = days.loc[days.IsTradingDay.eq(1), "TradingDate"].astype(str)
    if day not in set(sessions) or not (sessions < day).any():
        return None, "unconfirmed_session"
    previous = sessions[sessions < day].max()
    zone = timezone(timedelta(hours=8))
    for name, (ns, _) in stamp.items():
        date = datetime.fromtimestamp(ns // 10**9, zone).strftime("%Y%m%d")
        if date != day and not (
            date == previous and name in {"tdxzs3.cfg", "spblock.dat", "tdxhy.cfg"}
        ):
            return None, "source_date_mismatch"
    return previous, None


def _listed(root, day):
    # The daily driver builds backward-adjusted bars after the sector step.
    listed = set()
    for kind in ("daily_unadjusted", "daily_backward"):
        daily = root / f"1_kline_data/{kind}/dt={day}/data.parquet"
        if daily.is_file():
            listed.update(pd.read_parquet(daily, columns=["symbol"]).symbol)
    return listed


def _check_concepts(root, tdx_root, day, rows, stamp):
    """Check catalog, constituent counts and yesterday labels against the calendar."""
    previous, reason = _check_session(root, day, stamp)
    if reason:
        return reason
    catalog = {
        code
        for code, item in parse_tdxzs3(tdx_root).items()
        if item["t2"] in {"4", "5"}
    }
    counts = rows.groupby("SectorCode").Symbol.nunique().to_dict()
    headers = set()
    supplement = set()
    yesterday = set()
    path = tdx_root / "T0002/hq_cache/infoharbor_block.dat"
    for line in _read_gbk(path).splitlines():
        if not line.startswith("#"):
            continue
        fields = line.split(",")
        if len(fields) < 5 or not fields[2]:
            continue
        if fields[2] not in catalog:
            if fields[0].startswith(("#GN_", "#FG_")):
                return "partial_catalog"
            continue
        code = fields[2]
        if code in headers or not fields[1].isdigit():
            return "invalid_header"
        headers.add(code)
        n = int(fields[1])
        actual = counts.get(f"{code}.SH", 0)
        if fields[0].startswith("#FG_昨日"):
            # TDX leaves the date blank for empty boards such as 昨日突涨.
            # They provide no evidence of the session. Require a dated peer.
            if not n and actual:
                return "partial_block"
            if n or fields[4]:
                yesterday.add(fields[4])
        if fields[4] > previous:
            return "future_members"
        if n and n != actual:
            return "partial_block"
        if code in {"880524", "880735"} and not n:
            if not actual:
                return "missing_special"
            supplement.add(code)
    if yesterday != {previous}:
        return "yesterday_mismatch"
    if headers != catalog or not {"880524", "880735", "880863"} <= headers:
        return "partial_catalog"
    universe = set(parse_specgpext(tdx_root))
    if not _listed(root, day).issubset(universe):
        return "partial_universe"
    special = _special_members(tdx_root, {"含可转债", "专精特新"}, universe)
    for code in supplement:
        name = {"880524": "含可转债", "880735": "专精特新"}[code]
        if set(rows.loc[rows.SectorCode.eq(f"{code}.SH"), "Symbol"]) != special.get(
            name
        ):
            return "partial_special"
    if stamp != concept_stamp(tdx_root):
        return "source_changed"
    return None


def archive_concepts(root, tdx_root, trade_date, frame, stamp, *, write):
    """Keep the unmixed daily TDX sample apart from the append-only reference."""
    day = str(trade_date or "").replace("-", "")
    if not re.fullmatch(r"[0-9]{8}", day):
        return {"status": "missing_session"}
    path = root / SECTOR_REL_DIR / "history" / f"dt={day}.parquet"
    if path.is_file():
        return {"status": "exists", "path": str(path)}
    rows = frame.loc[frame.SectorType.isin(["概念板块", "风格板块"])].reset_index(
        drop=True
    )
    reason = _check_concepts(root, tdx_root, day, rows, stamp)
    if reason:
        return {"status": reason}
    pairs = rows.loc[rows.SectorType.eq("概念板块"), ["SectorCode", "Symbol"]]
    digest = hashlib.sha256(
        pairs.to_csv(index=False, lineterminator="\n").encode()
    ).hexdigest()
    info = {"path": str(path), "concept_pairs": len(pairs), "sha256": digest}
    return _publish_once(path, rows, info, write)


def archive_industry_map(root, tdx_root, trade_date, *, write):
    """Freeze the TDX industry codes before the first L1 pass of the day."""
    day = str(trade_date or "").replace("-", "")
    if not re.fullmatch(r"[0-9]{8}", day):
        return {"status": "missing_session"}
    folder = root / "2_base_sector/instrument_detail"
    path = folder / "industry_history" / f"dt={day}.parquet"
    for existing in (path, folder / "history" / path.name):
        if existing.is_file():
            return {"status": "exists", "path": str(existing)}
    files = ("tdxhy.cfg", "specgpext.txt")
    stamp = _source_stamps(tdx_root, files)
    _, reason = _check_session(root, day, stamp)
    if reason:
        return {"status": reason}
    listed = _listed(root, day)
    if not listed:
        return {"status": "missing_universe"}
    universe = set(parse_specgpext(tdx_root))
    valid = {
        symbol: item["rs_hycode_sim"]
        for symbol, item in load_industry_map(tdx_root).items()
        if symbol in universe and re.fullmatch(r"X[0-9]{4}", item["rs_hycode_sim"])
    }
    if not listed.issubset(valid):
        return {"status": "partial_universe"}
    if stamp != _source_stamps(tdx_root, files):
        return {"status": "source_changed"}
    rows = (
        pd.Series(valid, name="rs_hycode_sim")
        .sort_index()
        .rename_axis("Symbol")
        .reset_index()
    )
    digest = hashlib.sha256(
        rows.to_csv(index=False, lineterminator="\n").encode()
    ).hexdigest()
    info = {"path": str(path), "symbols": len(rows), "sha256": digest}
    return _publish_once(path, rows, info, write)


def _publish_once(path, rows, info, write):
    if not write:
        return {"status": "ready", **info}
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        rows.to_parquet(partial, index=False)
        # Publish only after the parquet footer is complete. Never replace a
        # concurrently published or manually restored archive.
        if os.name == "nt":
            # On Windows rename fails on collision even on volumes without links.
            partial.rename(path)
        else:
            os.link(partial, path)
    except FileExistsError:
        return {"status": "exists", "path": str(path)}
    finally:
        partial.unlink(missing_ok=True)
    return {"status": "archived", **info}


def _special_members(root: Path, names: set[str], universe: set[str]):
    """Read named empty blocks only. spblock can also list delisted securities."""
    path = root / "T0002" / "hq_cache" / "spblock.dat"
    if not names or not universe or not path.is_file():
        return {}
    members: dict[str, set[str]] = {}
    exchanges = {"0": "SZ", "1": "SH", "2": "BJ"}
    current = None
    for line in _read_gbk(path).splitlines():
        line = line.strip()
        if line.startswith("#"):
            name = line.removeprefix("#").strip()
            current = members.setdefault(name, set()) if name in names else None
        elif current is not None:
            match = re.fullmatch(r"([012])([0-9]{6})", line)
            if match:
                market, code = match.groups()
                symbol = StockCodeUtil.normalize(exchanges[market] + code)
                if symbol in universe and is_a_share(symbol):
                    current.add(symbol)
    return members


def _local_area_map(tushare_root: Path) -> dict[str, str]:
    areas: dict[str, str] = {}
    basic_path = tushare_root / "stock_basic" / "stock_basic.parquet"
    if basic_path.is_file():
        df = pd.read_parquet(basic_path, columns=["ts_code", "area"])
        for code, area in zip(
            df["ts_code"].astype(str), df["area"].fillna(""), strict=True
        ):
            if str(area).strip():
                areas[code.upper()] = str(area).strip()
    company_path = tushare_root / "stock_company" / "stock_company.parquet"
    if company_path.is_file():
        df = pd.read_parquet(company_path, columns=["ts_code", "province"])
        for code, province in zip(
            df["ts_code"].astype(str), df["province"].fillna(""), strict=True
        ):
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
    - 概念/风格: ``infoharbor_block.dat`` + ``tdxzs3.cfg`` names, with empty
      special blocks from ``spblock.dat`` filtered by ``specgpext.txt``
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
    empty_names = {
        block["name"]
        for code, block in blocks.items()
        if not block["members"]
        and code in catalog
        and catalog[code]["name"] == block["name"]
    }
    special = _special_members(tdx_path, empty_names, spec_universe)
    for code, block in blocks.items():
        meta = catalog.get(code)
        if meta is None:
            continue
        name = meta["name"]
        members = block["members"]
        if not members and name == block["name"]:
            members = special.get(name, set())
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
