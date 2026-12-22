"""Parse TDX professional financial data (``gpcw*.zip``) into QuantDB schemas.

The TDX desktop plugin (``D:\\softwore\\tdx\\PYPlugins\\user\\tqcenter.py``) exposes
the same ``Fn1..Fn658`` fields through ``GetProDataInStr`` but requires the TDX
client to be running.  For batch historical processing we read the downloaded
``vipdoc/cw/gpcwYYYYMMDD.zip`` archives directly with the ``eltdx`` offline
parser (same binary layout), then map Fn fields to the official column names.
"""

from __future__ import annotations

import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .fin_schema import (
    FIN_REL_DIRS,
    dataset_columns,
    is_a_share,
    load_tdx_mapping,
    symbol_from_digits,
    to_schema_dtypes,
)

log = logging.getLogger(__name__)

GPCW_RE = re.compile(r"^gpcw(\d{8})\.zip$")
MIN_GPCW_BYTES = 1024

DEFAULT_GPCW_DIR = Path(r"D:\softwore\tdx\vipdoc\cw")


def list_gpcw_files(
    gpcw_dir: str | Path = DEFAULT_GPCW_DIR,
    start_date: str | None = None,
    end_date: str | None = None,
) -> list[tuple[str, Path]]:
    """Return ``[(YYYYMMDD, zip_path)]`` sorted ascending, skipping empty stubs."""
    root = Path(gpcw_dir)
    start = _norm_date(start_date)
    end = _norm_date(end_date)
    out: list[tuple[str, Path]] = []
    for path in root.glob("gpcw*.zip"):
        match = GPCW_RE.match(path.name)
        if not match or path.stat().st_size < MIN_GPCW_BYTES:
            continue
        period = match.group(1)
        if start and period < start:
            continue
        if end and period > end:
            continue
        out.append((period, path))
    out.sort(key=lambda item: item[0])
    return out


def _norm_date(value: str | None) -> str | None:
    if not value:
        return None
    text = re.sub(r"\D", "", str(value))
    return text[:8] if len(text) >= 8 else text


def read_gpcw_records(zip_path: str | Path) -> list[Any]:
    """Read one ``gpcw*.zip`` archive via eltdx's offline parser."""
    try:
        from eltdx.offline.history_financial import read_history_financial
    except ImportError as exc:  # pragma: no cover - env guard
        raise RuntimeError(
            "需要安装 eltdx（或把 ../eltdx/src 加入 sys.path）才能解析 gpcw*.zip"
        ) from exc
    return read_history_financial(zip_path)


def load_period_matrix(
    zip_path: str | Path,
    symbols: set[str] | None = None,
) -> tuple[str, list[str], np.ndarray]:
    """Load one report period as ``(report_date, symbols, field_matrix)``.

    Matrix shape ``(n_symbols, 658)``; field index 0 corresponds to Fn1.
    Market inferred from the 6-digit code prefix because gpcw market bytes are
    not reliable (eltdx exposes ``market_id=0`` for all A-share rows).
    """
    records = read_gpcw_records(zip_path)
    fields_by_symbol: dict[str, tuple[float, ...]] = {}
    order: list[str] = []
    report_date = ""
    for rec in records:
        try:
            symbol = symbol_from_digits(rec.code)
        except ValueError:
            continue
        if not is_a_share(symbol):
            continue
        if symbols is not None and symbol not in symbols:
            continue
        report_date = str(rec.report_date)
        if symbol not in fields_by_symbol:
            order.append(symbol)
        fields_by_symbol[symbol] = rec.fields
    if not order:
        return report_date, [], np.empty((0, 658), dtype=np.float64)
    matrix = np.asarray([fields_by_symbol[s] for s in order], dtype=np.float64)
    return report_date, order, matrix


def map_period_to_dataset(
    period: str,
    symbols: list[str],
    matrix: np.ndarray,
    dataset: str,
    mapping_cfg: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Map a raw gpcw field matrix to one official dataset (without m_anntime)."""
    cfg = (mapping_cfg or load_tdx_mapping())["datasets"][dataset]
    col_map: dict[str, dict[str, Any]] = cfg["columns"]
    zero_fill = set(cfg.get("zero_fill", []))
    schema_cols = dataset_columns(dataset)
    numeric_cols = [
        c for c in schema_cols if c not in {"Symbol", "m_timetag", "m_anntime"}
    ]
    n_rows = len(symbols)
    data: dict[str, Any] = {
        "Symbol": np.asarray(symbols, dtype=object),
        "m_timetag": np.full(n_rows, period, dtype=object),
    }
    for col in numeric_cols:
        if col in col_map:
            spec = col_map[col]
            field = int(spec["field"])
            scale = float(spec.get("scale", 1.0))
            if field >= matrix.shape[1]:
                raise ValueError(
                    f"{dataset}.{col} field index {field} out of range "
                    f"({matrix.shape[1]})"
                )
            data[col] = matrix[:, field] * scale
        elif col in zero_fill:
            data[col] = np.zeros(n_rows, dtype=np.float64)
        else:
            raise KeyError(f"TDX mapping missing column: {dataset}.{col}")
    frame = pd.DataFrame(data)
    frame["m_anntime"] = ""
    return to_schema_dtypes(frame, dataset)


def load_announcements(
    announcements: pd.DataFrame | str | Path | None,
) -> pd.DataFrame | None:
    """Normalize an announcement-date table to ``Symbol,m_timetag,m_anntime``."""
    if announcements is None:
        return None
    if isinstance(announcements, (str, Path)):
        path = Path(announcements)
        if not path.exists():
            raise FileNotFoundError(f"announcement file not found: {path}")
        df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    else:
        df = announcements.copy()
    aliases = {
        "ts_code": "Symbol",
        "end_date": "m_timetag",
        "report_date": "m_timetag",
    }
    df = df.rename(columns={k: v for k, v in aliases.items() if k in df.columns})
    if "m_anntime" not in df.columns:
        for candidate in ("f_ann_date", "ann_date", "notice_date"):
            if candidate in df.columns:
                df = df.rename(columns={candidate: "m_anntime"})
                break
    for col in ("Symbol", "m_timetag", "m_anntime"):
        if col not in df.columns:
            raise KeyError(f"announcement table missing column: {col}")
    out = df[["Symbol", "m_timetag", "m_anntime"]].copy()
    out["Symbol"] = out["Symbol"].astype(str).str.upper()
    out["m_timetag"] = out["m_timetag"].map(_norm_date)
    out["m_anntime"] = out["m_anntime"].map(_norm_date)
    out = out.dropna(subset=["Symbol", "m_timetag", "m_anntime"])
    out = out[out["m_anntime"].astype(str) != ""]
    out = out.drop_duplicates(["Symbol", "m_timetag"], keep="last")
    return out


def _attach_announcements(
    df: pd.DataFrame,
    ann_df: pd.DataFrame | None,
) -> tuple[pd.DataFrame, int]:
    if ann_df is None or ann_df.empty:
        df = df.copy()
        df["m_anntime"] = df["m_timetag"]
        return df, int(len(df))
    merged = df.merge(
        ann_df[["Symbol", "m_timetag", "m_anntime"]],
        on=["Symbol", "m_timetag"],
        how="left",
        suffixes=("_old", ""),
    )
    if "m_anntime_old" in merged.columns:
        merged = merged.drop(columns=["m_anntime_old"])
    ann = merged["m_anntime"]
    missing = ann.isna() | (ann.astype(str).str.strip() == "")
    missing_count = int(missing.sum())
    if missing_count:
        merged.loc[missing, "m_anntime"] = merged.loc[missing, "m_timetag"]
    merged["m_anntime"] = merged["m_anntime"].astype(str)
    return merged, missing_count


def load_tdx_dataset(
    dataset: str,
    gpcw_dir: str | Path = DEFAULT_GPCW_DIR,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    symbols: Iterable[str] | None = None,
    announcements: pd.DataFrame | str | Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load all requested periods for one dataset into one long DataFrame."""
    mapping = load_tdx_mapping()
    sym_filter = {str(s).upper() for s in symbols} if symbols is not None else None
    ann_df = load_announcements(announcements)
    frames: list[pd.DataFrame] = []
    files = list_gpcw_files(gpcw_dir, start_date, end_date)
    for period, path in files:
        report_date, syms, matrix = load_period_matrix(path, sym_filter)
        if not syms:
            continue
        period = report_date or period
        frames.append(map_period_to_dataset(period, syms, matrix, dataset, mapping))
    if frames:
        df = pd.concat(frames, ignore_index=True)
    else:
        df = pd.DataFrame(columns=dataset_columns(dataset))
    df, missing_ann = _attach_announcements(df, ann_df)
    df = df.sort_values(["Symbol", "m_timetag"]).reset_index(drop=True)
    df = to_schema_dtypes(df, dataset)
    stats = {
        "dataset": dataset,
        "periods": len(files),
        "rows": int(len(df)),
        "symbols": int(df["Symbol"].nunique()) if len(df) else 0,
        "missing_announcement": missing_ann,
        "start": str(df["m_timetag"].min()) if len(df) else None,
        "end": str(df["m_timetag"].max()) if len(df) else None,
    }
    return df, stats


def write_frame_atomic(frame: pd.DataFrame, path: Path) -> None:
    """Write one parquet frame atomically (used from writer thread pools)."""
    table = pa.Table.from_pandas(frame, preserve_index=False)
    tmp = path.with_name(f".{path.name}.tmp")
    pq.write_table(table, tmp, compression="snappy")
    os.replace(tmp, path)


def write_by_symbol(
    df: pd.DataFrame,
    dataset: str,
    out_root: str | Path,
    *,
    rel_dir: str | None = None,
    workers: int = 8,
) -> int:
    """Write one parquet file per symbol under ``out_root/<rel_dir>``."""
    base = Path(out_root) / (rel_dir or FIN_REL_DIRS[dataset])
    base.mkdir(parents=True, exist_ok=True)
    tasks: list[tuple[pd.DataFrame, Path]] = []
    for symbol, group in df.groupby("Symbol", sort=True):
        # df is already conformed to schema dtypes in load_tdx_dataset; avoid
        # re-casting 5k tiny groups (dominant CPU cost on Windows).
        frame = group.sort_values("m_timetag").reset_index(drop=True)
        frame = frame[dataset_columns(dataset)]
        tasks.append((frame, base / f"{symbol}.parquet"))
    if workers <= 1:
        for frame, path in tasks:
            write_frame_atomic(frame, path)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(lambda item: write_frame_atomic(*item), tasks))
    return len(tasks)


def build_tdx_dataset(
    dataset: str,
    out_root: str | Path,
    gpcw_dir: str | Path = DEFAULT_GPCW_DIR,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    symbols: Iterable[str] | None = None,
    announcements: pd.DataFrame | str | Path | None = None,
    write: bool = True,
) -> dict[str, Any]:
    """Build one TDX-origin dataset, write per-symbol parquet, and return stats."""
    df, stats = load_tdx_dataset(
        dataset,
        gpcw_dir,
        start_date=start_date,
        end_date=end_date,
        symbols=symbols,
        announcements=announcements,
    )
    stats["out_files"] = write_by_symbol(df, dataset, out_root) if write else 0
    return stats


def iter_period_arrays(
    gpcw_dir: str | Path = DEFAULT_GPCW_DIR,
    start_date: str | None = None,
    end_date: str | None = None,
) -> Iterator[tuple[str, list[str], np.ndarray]]:
    for period, path in list_gpcw_files(gpcw_dir, start_date, end_date):
        report_date, syms, matrix = load_period_matrix(path)
        yield report_date or period, syms, matrix
