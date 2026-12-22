"""Parsers for local TDX desktop reference files (industry/boards/regions)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_TDX_DIR = Path(r"D:\softwore\tdx")

_AREA_TO_REGION_CODE = {
    "黑龙江": "880201",
    "新疆": "880202",
    "吉林": "880203",
    "甘肃": "880204",
    "辽宁": "880205",
    "青海": "880206",
    "北京": "880207",
    "陕西": "880208",
    "天津": "880209",
    "广西": "880210",
    "河北": "880211",
    "广东": "880212",
    "河南": "880213",
    "宁夏": "880214",
    "山东": "880215",
    "上海": "880216",
    "山西": "880217",
    "深圳": "880218",
    "湖北": "880219",
    "福建": "880220",
    "湖南": "880221",
    "江西": "880222",
    "四川": "880223",
    "安徽": "880224",
    "重庆": "880225",
    "江苏": "880226",
    "云南": "880227",
    "浙江": "880228",
    "贵州": "880229",
    "海南": "880230",
    "西藏": "880231",
    "内蒙": "880232",
}


def _read_gbk(path: Path) -> str:
    return path.read_bytes().decode("gb18030", errors="replace")


def _symbol_from_code(code: str) -> str:
    digits = re.sub(r"\D", "", str(code)).zfill(6)
    if digits.startswith(("60", "68")):
        suffix = "SH"
    elif digits.startswith(("00", "30")):
        suffix = "SZ"
    else:
        suffix = "BJ"
    return f"{digits}.{suffix}"


def parse_tdxzs3(root: str | Path = DEFAULT_TDX_DIR) -> dict[str, dict[str, Any]]:
    """Parse ``T0002/hq_cache/tdxzs3.cfg`` -> catalog by 6-digit board code."""
    path = Path(root) / "T0002" / "hq_cache" / "tdxzs3.cfg"
    out: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return out
    for line in _read_gbk(path).splitlines():
        parts = line.split("|")
        if len(parts) != 6:
            continue
        name, code, t2, t3, f4, extra = parts
        out[code] = {
            "name": name.strip(),
            "code": code.strip(),
            "t2": t2.strip(),
            "t3": t3.strip(),
            "f4": f4.strip(),
            "extra": extra.strip(),
        }
    return out


def parse_incon_x(root: str | Path = DEFAULT_TDX_DIR) -> dict[str, str]:
    """Parse ``incon.dat`` ``#TDXRSHY`` X-code -> industry name mapping."""
    path = Path(root) / "incon.dat"
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    section = ""
    for line in _read_gbk(path).splitlines():
        if line.startswith("#"):
            section = line.strip()
            continue
        if "TDX" not in section or "|" not in line:
            continue
        code, _, name = line.partition("|")
        if code.startswith("X"):
            out[code.strip()] = name.strip()
    return out


def parse_tdxhy(root: str | Path = DEFAULT_TDX_DIR) -> dict[str, str]:
    """Parse ``T0002/hq_cache/tdxhy.cfg`` -> Symbol -> X industry code."""
    path = Path(root) / "T0002" / "hq_cache" / "tdxhy.cfg"
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for line in _read_gbk(path).splitlines():
        parts = line.split("|")
        if len(parts) < 6 or not parts[1]:
            continue
        market = parts[0].strip()
        code = parts[1].strip()
        xcode = parts[5].strip()
        suffix = {"0": "SZ", "1": "SH", "2": "BJ"}.get(market)
        if not suffix:
            suffix = "SH" if code.startswith(("6", "9")) else "BJ" if code.startswith(("4", "8")) else "SZ"
        out[f"{code}.{suffix}"] = xcode
    return out


def parse_regions(root: str | Path = DEFAULT_TDX_DIR) -> dict[str, dict[str, str]]:
    """Parse region boards from ``tdxzs.cfg`` -> code -> name/dycode."""
    path = Path(root) / "T0002" / "hq_cache" / "tdxzs.cfg"
    out: dict[str, dict[str, str]] = {}
    if not path.is_file():
        return out
    for line in _read_gbk(path).splitlines():
        parts = line.split("|")
        if len(parts) < 6:
            continue
        name, code = parts[0].strip(), parts[1].strip()
        if not code.startswith("8802"):
            continue
        out[code] = {"name": name, "dycode": parts[-1].strip()}
    return out


def load_industry_map(
    root: str | Path = DEFAULT_TDX_DIR,
) -> dict[str, dict[str, str]]:
    """Return Symbol -> ``rs_hycode_sim/rs_hyname/blockzscode`` mapping."""
    tdx_root = Path(root)
    zs3 = parse_tdxzs3(tdx_root)
    by_extra = {v["extra"]: v for v in zs3.values() if v.get("extra")}
    xname = parse_incon_x(tdx_root)
    tdxhy = parse_tdxhy(tdx_root)
    out: dict[str, dict[str, str]] = {}
    for symbol, xcode in tdxhy.items():
        if not xcode:
            continue
        x5 = xcode[:5] if len(xcode) >= 5 else xcode
        rec = by_extra.get(x5, {})
        out[symbol] = {
            "rs_hycode_sim": x5,
            "rs_hyname": xname.get(x5, rec.get("name", "")),
            "blockzscode": rec.get("code", ""),
        }
    return out


def parse_infoharbor_blocks(
    root: str | Path = DEFAULT_TDX_DIR,
) -> dict[str, dict[str, Any]]:
    """Parse ``T0002/hq_cache/infoharbor_block.dat`` into board blocks.

    Headers look like ``#GN_3D打印,144,880569,20120831,20261130,,`` and member
    lines are ``0#000408,1#600000,...``.  Symbol suffix is inferred from the
    6-digit code (market prefix is not reliable for all blocks).
    """
    path = Path(root) / "T0002" / "hq_cache" / "infoharbor_block.dat"
    if not path.is_file():
        return {}
    blocks: dict[str, dict[str, Any]] = {}
    current: dict[str, Any] | None = None

    def flush() -> None:
        nonlocal current
        if current is None:
            return
        code = current["code"]
        key = code or f"{current['kind']}:{current['name']}"
        blocks[key] = current
        current = None

    for line in _read_gbk(path).splitlines():
        if line.startswith("#"):
            flush()
            parts = line.split(",")
            tag = parts[0]
            if "_" not in tag:
                continue
            kind, name = tag.split("_", 1)
            code = parts[2].strip() if len(parts) > 2 else ""
            current = {
                "kind": kind,
                "name": name.strip(),
                "code": code,
                "members": set(),
            }
            continue
        if current is None:
            continue
        for token in line.split(","):
            token = token.strip()
            if "#" not in token:
                continue
            _mk, code = token.split("#", 1)
            code = code.strip()
            if len(code) != 6 or not code.isdigit():
                continue
            current["members"].add(_symbol_from_code(code))
    flush()
    return blocks


def region_info(
    area: str | None,
    regions: dict[str, dict[str, str]] | None = None,
) -> tuple[str, str]:
    """Return ``(SectorCode6, board_name/dyname)`` for a province/area name."""
    if not area:
        return "", ""
    area = str(area).strip()
    code = _AREA_TO_REGION_CODE.get(area, "")
    if not code:
        return "", ""
    name = ""
    if regions and code in regions:
        name = regions[code]["name"]
    elif area == "黑龙江":
        name = "黑龙江"
    else:
        name = f"{area}板块"
    return code, name


def dycode_map(root: str | Path = DEFAULT_TDX_DIR) -> dict[str, str]:
    """Return region code6 -> ``tdx_dycode`` (e.g. 880218 -> 18)."""
    return {code: meta["dycode"] for code, meta in parse_regions(root).items()}


def parse_specgpext(root: str | Path = DEFAULT_TDX_DIR) -> dict[str, str]:
    """Parse ``specgpext.txt`` -> Symbol -> MainBusiness text (TDX)."""
    path = Path(root) / "T0002" / "hq_cache" / "specgpext.txt"
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for line in _read_gbk(path).splitlines():
        parts = line.split("|")
        if len(parts) < 3 or len(parts[1]) != 6 or not parts[1].isdigit():
            continue
        out[_symbol_from_code(parts[1])] = parts[2].strip()
    return out


def load_local_blocks_dataframe(
    root: str | Path = DEFAULT_TDX_DIR,
) -> pd.DataFrame:
    """Return TDX infoharbor block membership rows (code6, name, kind, Symbol)."""
    blocks = parse_infoharbor_blocks(root)
    rows: list[dict[str, str]] = []
    for code, block in blocks.items():
        for symbol in sorted(block["members"]):
            rows.append(
                {
                    "SectorCode": f"{code}.SH",
                    "SectorName": block["name"],
                    "block_kind": block["kind"],
                    "SectorCode6": code,
                    "Symbol": symbol,
                }
            )
    return pd.DataFrame(
        rows,
        columns=[
            "SectorCode",
            "SectorName",
            "block_kind",
            "SectorCode6",
            "Symbol",
        ],
    )
