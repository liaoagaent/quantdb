"""Reader for ashare-collector columnar binary files (.bin.gz).

File format (see tools/ashare_collector/src/main.rs):
  gzip stream containing:
    magic       : b"AQCOL001" (8 bytes)
    header_len  : uint32 LE
    header_json : UTF-8 JSON:
      {version, kind: "tck"|"img", date: YYYYMMDD, symbol, record_count,
       columns: [{name, dtype}, ...]}
    column blocks in declared order, little-endian raw values:
      scalar columns: one value per record
      array columns named like "bid_px[10]": record-major flattened values
        (record0 elements..., record1 elements...)

No eltdx native dependency is required. StockCodeUtil validates canonical symbols.
"""

from __future__ import annotations

import gzip
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

MAGIC = b"AQCOL001"
DTYPE_MAP = {
    "u1": np.dtype("<u1"),
    "u2": np.dtype("<u2"),
    "u4": np.dtype("<u4"),
    "u8": np.dtype("<u8"),
    "i1": np.dtype("<i1"),
    "i2": np.dtype("<i2"),
    "i4": np.dtype("<i4"),
    "i8": np.dtype("<i8"),
    "f4": np.dtype("<f4"),
    "f8": np.dtype("<f8"),
}

TCK_COLUMNS = [
    "rec_type",
    "time_ms",
    "price",
    "volume_shares",
    "channel",
    "seq",
    "order_type_or_side",
    "exec_type_or_side",
    "buy_order_id",
    "sell_order_id",
]
IMG_SCALAR_COLUMNS = [
    "time_ms",
    "pre_close",
    "open",
    "high",
    "low",
    "last",
    "limit_up",
    "limit_down",
    "weighted_bid_price",
    "weighted_ask_price",
    "total_amount",
    "total_trades",
    "total_volume_shares",
    "total_bid_volume_shares",
    "total_ask_volume_shares",
]
IMG_ARRAY_COLUMNS = [("bid_px", 10), ("ask_px", 10), ("bid_vol", 10), ("ask_vol", 10)]


IMG_V2_ARRAYS = [
    ("bid_shares", 10),
    ("ask_shares", 10),
    ("bid_shares_valid", 10),
    ("ask_shares_valid", 10),
    ("totals_valid", 4),
]


def _validate_header(path, header):
    kind = header.get("kind")
    version = header.get("version")
    if type(version) is not int or (kind, version) not in {
        ("img", 1),
        ("img", 2),
        ("tck", 1),
    }:
        raise ValueError(f"{path}: unsupported kind/version {kind}/{version}")
    n = header.get("record_count")
    if type(n) is not int or n < 0:
        raise ValueError(f"{path}: invalid record count")
    day = str(header.get("date"))
    if len(day) != 8 or datetime.strptime(day, "%Y%m%d").strftime("%Y%m%d") != day:
        raise ValueError(f"{path}: invalid date")
    symbol = header.get("symbol")
    if not symbol or not isinstance(symbol, str):
        raise ValueError(f"{path}: missing symbol")
    from backend.shared.stock_utils import StockCodeUtil

    if StockCodeUtil.normalize(symbol) != symbol:
        raise ValueError(f"{path}: expected canonical symbol")
    if path.parent.name in {"img", "tck"}:
        if kind != path.parent.name or path.name != f"{symbol}.bin.gz":
            raise ValueError(f"{path}: wrong kind or symbol")
        parent = path.parent.parent.name
        if parent.startswith("dt=") and parent != f"dt={day}":
            raise ValueError(f"{path}: wrong date")
    if kind == "tck":
        required = dict(
            zip(
                TCK_COLUMNS,
                ("u2", "u4", "f8", "u4", "u4", "u4", "u1", "u1", "u4", "u4"),
                strict=True,
            )
        )
    else:
        required = {"time_ms": "u4", "last": "f8"}
        for name, width in IMG_ARRAY_COLUMNS:
            required[f"{name}[{width}]"] = "f8" if name.endswith("_px") else "u8"
        if version == 2:
            for name in IMG_SCALAR_COLUMNS[1:]:
                required[name] = (
                    "u8" if name == "total_trades" or name.endswith("_shares") else "f8"
                )
            for name, width in IMG_V2_ARRAYS:
                required[f"{name}[{width}]"] = "u1" if name.endswith("_valid") else "u8"
            units = header.get("units", {})
            for side in ("bid", "ask"):
                if (
                    units.get(f"{side}_vol") != "lots"
                    or units.get(f"{side}_shares") != "shares"
                ):
                    raise ValueError(f"{path}: invalid quantity units")
    columns = {col["name"]: col["dtype"] for col in header["columns"]}
    if kind == "img" and version == 1:
        if any(key.split("[")[0] in dict(IMG_V2_ARRAYS) for key in columns):
            raise ValueError(f"{path}: v2 quantities in a v1 file")
    for name, dtype in required.items():
        if columns.get(name) != dtype:
            raise ValueError(f"{path}: missing or malformed column {name}")


def _parse_col_name(name: str) -> tuple[str, int]:
    if name.endswith("]") and "[" in name:
        base, size = name[:-1].rsplit("[", 1)
        return base, int(size)
    return name, 1


def read_colbin(path: str | Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Read a `.bin.gz` file -> (header dict, {column name: numpy array})."""
    path = Path(path)
    with gzip.open(path, "rb") as fh:
        magic = fh.read(8)
        if magic != MAGIC:
            raise ValueError(f"{path}: bad magic {magic!r}, expect {MAGIC!r}")
        raw_len = fh.read(4)
        if len(raw_len) != 4:
            raise ValueError(f"{path}: truncated header_len")
        header_len = int(np.frombuffer(raw_len, dtype="<u4")[0])
        header_bytes = fh.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(f"{path}: truncated header")
        header = json.loads(header_bytes.decode("utf-8"))
        _validate_header(path, header)
        n = header["record_count"]
        columns: dict[str, np.ndarray] = {}
        for col in header.get("columns", []):
            name = str(col["name"])
            dtype_code = str(col["dtype"])
            if dtype_code not in DTYPE_MAP:
                raise ValueError(f"{path}: unknown dtype {dtype_code!r} for {name}")
            dtype = DTYPE_MAP[dtype_code]
            base, width = _parse_col_name(name)
            if base in columns or not 1 <= width <= 10:
                raise ValueError(f"{path}: duplicated column or invalid width {name}")
            count = n * width
            need = count * dtype.itemsize
            buf = fh.read(need)
            if len(buf) != need:
                raise ValueError(
                    f"{path}: column {name} truncated: got {len(buf)} bytes, need {need}"
                )
            arr = np.frombuffer(buf, dtype=dtype, count=count)
            if width > 1:
                arr = arr.reshape(n, width)
            if base == "time_ms":
                clock = arr // 1000
                invalid = (
                    (clock >= 240000) | (clock // 100 % 100 >= 60) | (clock % 100 >= 60)
                )
                if invalid.any():
                    raise ValueError(f"{path}: invalid HHMMSSmmm")
            if base.endswith("_valid") and not np.isin(arr, [0, 1]).all():
                raise ValueError(f"{path}: invalid validity flag {base}")
            columns[base] = arr
        extra = fh.read(1)
        if extra:
            raise ValueError(f"{path}: trailing bytes after columns")
    return header, columns


def read_tck(path: str | Path) -> tuple[dict[str, Any], pd.DataFrame]:
    """Read a `.tck` event file -> (header, DataFrame)."""
    header, cols = read_colbin(path)
    if header["kind"] != "tck":
        raise ValueError(f"{path}: expected tck")
    df = pd.DataFrame({c: cols[c] for c in TCK_COLUMNS})
    return header, df


def _classify_preopen_blanks(header, cols):
    """SZ initial 05..08 tags can be present without a price before the auction."""
    source = header.get("source", {})
    if not source.get("issues"):
        return
    unset, issues = [], []
    for row in source["issues"]:
        idx = row["record_index"]
        if type(idx) is not int or not 0 <= idx < header["record_count"]:
            raise ValueError("Invalid img issue index")
        fields = row.get("invalid_fields", ())
        if (
            row["time_status"] == "explicit"
            and not row.get("non_contiguous")
            and 0 < cols["time_ms"][idx] < 91500000
            and cols["total_trades"][idx] == 0
            and cols["total_volume_shares"][idx] == 0
            and cols["total_amount"][idx] == 0
            and all(cols[c][idx] == 0 for c in ("open", "high", "low", "last"))
            and len(fields) == 4
            and {key for key, _ in fields} == {"05", "06", "07", "08"}
            and all(value == "" for _, value in fields)
        ):
            unset.append(row)
        else:
            issues.append(row)
    if unset:
        source["preopen_unset"] = unset
        source["issues"] = issues


def read_img_arrays(path: str | Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Read an `.img` snapshot file -> (header, columns dict including (N,10) arrays)."""
    header, cols = read_colbin(path)
    if header["kind"] != "img":
        raise ValueError(f"{path}: expected img")
    if header["version"] == 2:
        _classify_preopen_blanks(header, cols)
        for side in ("bid", "ask"):
            mask = cols[f"{side}_shares_valid"].astype(bool)
            lots = cols[f"{side}_vol"]
            if (cols[f"{side}_shares"][mask] // 100 != lots[mask]).any():
                raise ValueError(f"{path}: inconsistent {side} share/lot quantities")
    return header, cols


def read_img(path: str | Path) -> tuple[dict[str, Any], pd.DataFrame]:
    """Read an `.img` snapshot file -> (header, DataFrame with scalar + 10-level columns)."""
    header, cols = read_img_arrays(path)
    data: dict[str, Any] = {}
    for name in IMG_SCALAR_COLUMNS:
        if name in cols:
            data[name] = cols[name]
    for base, width in IMG_ARRAY_COLUMNS + IMG_V2_ARRAYS:
        if base in cols:
            arr = cols[base]
            if arr.ndim == 2:
                for i in range(width):
                    data[f"{base}_{i + 1}"] = arr[:, i]
    frame = pd.DataFrame(data)
    frame.attrs["header"] = header
    return header, frame


def read_manifest(dt_dir: str | Path) -> list[dict[str, Any]]:
    path = Path(dt_dir) / "manifest.jsonl"
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def summarize_tck(df: pd.DataFrame) -> dict[str, Any]:
    """Quick sanity stats for a tck DataFrame (rec_type=0 order/cancel event, 1 trade/cancel)."""
    if df.empty:
        return {"records": 0}
    rec_type = df["rec_type"].to_numpy()
    exec_type = df["exec_type_or_side"].to_numpy()
    is_trade = (rec_type == 1) & (exec_type != ord("C"))
    is_cancel = exec_type == ord("C")
    out: dict[str, Any] = {
        "records": int(len(df)),
        "order_events": int((rec_type == 0).sum()),
        "trade_records": int(is_trade.sum()),
        "cancel_records": int(is_cancel.sum()),
        "time_ms_min": int(df["time_ms"].min()),
        "time_ms_max": int(df["time_ms"].max()),
    }
    if is_trade.any():
        out["trade_volume_shares"] = int(df.loc[is_trade, "volume_shares"].sum())
        trade_amt = df.loc[is_trade, "price"].astype(float) * df.loc[
            is_trade, "volume_shares"
        ].astype(float)
        out["trade_amount_yuan"] = float(trade_amt.sum())
    return out


if __name__ == "__main__":
    import sys

    for arg in sys.argv[1:]:
        p = Path(arg)
        if p.name.endswith(".jsonl") or p.is_dir():
            print(json.dumps(read_manifest(p), ensure_ascii=False)[:2000])
            continue
        if "tck" in p.name or "/tck/" in p.as_posix():
            hdr, df = read_tck(p)
            print(
                p,
                hdr.get("date"),
                hdr.get("symbol"),
                json.dumps(summarize_tck(df), ensure_ascii=False),
            )
        else:
            hdr, df = read_img(p)
            print(p, hdr.get("date"), hdr.get("symbol"), len(df), list(df.columns[:5]))
