"""Small, versioned history of native TDX v2 clock observations for daily builds."""

from __future__ import annotations

import os
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

_DIRECTORY = "_tdx_clock_v1"
_INTEGERS = (
    "channel",
    "step",
    "phase",
    "delayed",
    "offset_ms",
    "offset_min",
    "offset_max",
    "wait_phase",
    "mark",
    "slot",
    "joint",
    "shift",
    "pulse60",
    "pulse30",
    "bracketed_count",
)
_MINUTES = {i: f"minute_{i:02d}" for i in range(60)}
_FLAGS = ("terminal_repeat", "terminal_gap", "repeat53", "repeat55", *_MINUTES)
_FIELDS = {"day", "symbol", "delay_ms", *_INTEGERS, *_FLAGS}


def _date(day: str) -> None:
    if (
        not isinstance(day, str)
        or len(day) != 8
        or not day.isascii()
        or not day.isdigit()
    ):
        raise ValueError("Expected a YYYYMMDD TDX clock date")
    datetime.strptime(day, "%Y%m%d")


def _validate(day: str, frame: pd.DataFrame) -> None:
    if (
        frame.empty
        or not frame.columns.is_unique
        or set(frame.columns) != _FIELDS
        or any(type(k) not in (str, int) for k in frame.columns)
    ):
        raise ValueError(f"{day}: invalid TDX observation schema")
    if (
        frame.drop(columns="delay_ms").isna().any().any()
        or not pd.api.types.is_string_dtype(frame.day)
        or not frame.day.eq(day).all()
        or not frame.symbol.is_unique
        or not pd.api.types.is_string_dtype(frame.symbol)
        or not frame.symbol.str.fullmatch(r"[0-9]{6}\.(SH|SZ)").all()
    ):
        raise ValueError(f"{day}: invalid TDX observation identities or missing data")
    if any(not pd.api.types.is_integer_dtype(frame[c]) for c in _INTEGERS) or any(
        not pd.api.types.is_bool_dtype(frame[c]) for c in _FLAGS
    ):
        raise ValueError(f"{day}: unexpected TDX clock field type")
    delay = frame.delay_ms.dropna()
    if not delay.empty and (
        frame.delay_ms.dtype.kind not in "iuf"
        or not np.isfinite(delay).all()
        or not delay.ge(0).all()
        or not delay.mod(1).eq(0).all()
    ):
        raise ValueError(f"{day}: invalid TDX terminal delay")

    sh = frame.symbol.str.endswith(".SH")
    if not (
        frame.channel.gt(0)
        & frame.step.eq(np.where(sh, 30, 60))
        & frame.delayed.isin([0, 1])
        & (sh | frame.delayed.eq(0))
        & frame.phase.between(0, frame.step - 1)
        & frame.wait_phase.between(0, frame.step - 1)
        & frame.offset_ms.between(frame.offset_min, frame.offset_max)
        & frame.offset_min.ge(0)
        & frame.offset_max.lt(3000)
        & frame.mark.between(-frame.step * 500, frame.step * 500 - 1)
        & frame.slot.between(33960, 34199)
        & frame.bracketed_count.ge(-1)
    ).all():
        raise ValueError(f"{day}: invalid TDX clock bounds")


def _metadata(day: str, rows: int) -> dict[bytes, bytes]:
    return {
        b"source": b"tdx_static.scan:tdx_v2",
        b"version": b"1",
        b"day": day.encode("ascii"),
        b"rows": str(rows).encode("ascii"),
    }


def save(raw_root: Path, day: str, frame: pd.DataFrame) -> Path:
    """Atomically publish a complete scan, leaving an older copy intact on failure."""
    _date(day)
    _validate(day, frame)
    folder = Path(raw_root) / _DIRECTORY
    if folder.is_symlink():
        raise ValueError("TDX clock history must use a local cache directory")
    path = folder / f"{day}.parquet"
    # Mixed integer and string labels would otherwise become strings on read.
    table = pa.Table.from_pandas(frame.rename(columns=_MINUTES), preserve_index=False)
    table = table.replace_schema_metadata(
        {**table.schema.metadata, **_metadata(day, len(frame))}
    )
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=folder, prefix=f".{day}.", suffix=".tmp", delete=False
    ) as tmp:
        pending = Path(tmp.name)
    try:
        pq.write_table(table, pending, compression="zstd", write_page_checksum=True)
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)
    return path


def _read(path: Path) -> pd.DataFrame:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Invalid TDX clock cache file: {path}")
    try:
        with pq.ParquetFile(path, page_checksum_verification=True) as source:
            meta = source.schema_arrow.metadata or {}
            required = _metadata(path.stem, source.metadata.num_rows)
            if any(meta.get(k) != v for k, v in required.items()):
                raise ValueError("TDX clock cache metadata mismatch")
            frame = source.read(use_threads=False).to_pandas(use_threads=False)
        frame = frame.rename(columns={name: k for k, name in _MINUTES.items()})
        _validate(path.stem, frame)
    except (OSError, TypeError, ValueError, KeyError, pa.ArrowException) as exc:
        raise ValueError(f"Invalid TDX clock history {path}: {exc}") from exc
    return frame


def load(raw_root: Path, day: str, *, limit: int = 5) -> list[pd.DataFrame]:
    """Read only the most recent earlier sessions, in chronological order."""
    _date(day)
    if type(limit) is not int or not 0 <= limit <= 5:
        raise ValueError("Expected TDX clock history limit in 0..5")
    if not limit:
        return []
    folder = Path(raw_root) / _DIRECTORY
    if folder.is_symlink():
        raise ValueError("TDX clock history must use a local cache directory")
    try:
        paths = sorted(p for p in folder.iterdir() if p.suffix.lower() == ".parquet")
    except FileNotFoundError:
        return []
    prior = []
    for path in paths:
        _date(path.stem)
        if path.suffix != ".parquet":
            raise ValueError(f"Unexpected TDX cache filename: {path.name}")
        if path.stem < day:
            prior.append(path)
    return [_read(path) for path in prior[-limit:]]
