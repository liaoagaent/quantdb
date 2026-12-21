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

This module intentionally has no dependency on eltdx; it only uses numpy+pandas.
"""

from __future__ import annotations

import gzip
import json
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
        header = json.loads(fh.read(header_len).decode("utf-8"))
        n = int(header["record_count"])
        columns: dict[str, np.ndarray] = {}
        for col in header.get("columns", []):
            name = str(col["name"])
            dtype_code = str(col["dtype"])
            if dtype_code not in DTYPE_MAP:
                raise ValueError(f"{path}: unknown dtype {dtype_code!r} for {name}")
            dtype = DTYPE_MAP[dtype_code]
            base, width = _parse_col_name(name)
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
            columns[base] = arr
        extra = fh.read(1)
        if extra:
            raise ValueError(f"{path}: trailing bytes after columns")
    return header, columns


def read_tck(path: str | Path) -> tuple[dict[str, Any], pd.DataFrame]:
    """Read a `.tck` event file -> (header, DataFrame)."""
    header, cols = read_colbin(path)
    df = pd.DataFrame({c: cols[c] for c in TCK_COLUMNS if c in cols})
    return header, df


def read_img_arrays(path: str | Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Read an `.img` snapshot file -> (header, columns dict including (N,10) arrays)."""
    return read_colbin(path)


def read_img(path: str | Path) -> tuple[dict[str, Any], pd.DataFrame]:
    """Read an `.img` snapshot file -> (header, DataFrame with scalar + 10-level columns)."""
    header, cols = read_colbin(path)
    data: dict[str, Any] = {}
    for name in IMG_SCALAR_COLUMNS:
        if name in cols:
            data[name] = cols[name]
    for base, width in IMG_ARRAY_COLUMNS:
        if base in cols:
            arr = cols[base]
            if arr.ndim == 2:
                for i in range(width):
                    data[f"{base}_{i + 1}"] = arr[:, i]
    return header, pd.DataFrame(data)


def read_manifest(dt_dir: str | Path) -> list[dict[str, Any]]:
    path = Path(dt_dir) / "manifest.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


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
        trade_amt = (
            df.loc[is_trade, "price"].astype(float)
            * df.loc[is_trade, "volume_shares"].astype(float)
        )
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
            print(p, hdr.get("date"), hdr.get("symbol"), json.dumps(summarize_tck(df), ensure_ascii=False))
        else:
            hdr, df = read_img(p)
            print(p, hdr.get("date"), hdr.get("symbol"), len(df), list(df.columns[:5]))
