"""Common helpers for the standalone A-share daily pipeline."""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "quantdb"


def data_dir() -> Path:
    env = os.getenv("QM_QUANTDB_DATA_DIR", "").strip()
    if env:
        return Path(env)
    return DEFAULT_DATA_DIR


def partition_path(root: Path, rel: str, date_str: str, filename: str = "data.parquet") -> Path:
    date_str = str(date_str).replace("-", "")[:8]
    return root / rel / f"dt={date_str}" / filename


def list_partition_dates(root: Path, rel: str) -> list[str]:
    base = root / rel
    if not base.is_dir():
        return []
    out = []
    for p in base.iterdir():
        if p.is_dir() and p.name.startswith("dt=") and p.name[3:].isdigit():
            out.append(p.name[3:])
    return sorted(out)


def shadow_partition_path(output_dir, day):
    """Require an explicit non-production destination for alternative L2 builds."""
    if not output_dir:
        raise ValueError("An explicit shadow --output-dir is required")
    path = (Path(output_dir) / f"dt={day}" / "data.parquet").resolve()
    parts = [p.casefold() for p in path.parts]
    if any(
        a == "6_ml_datasets" and b == "l1_l2_factors"
        for a, b in zip(parts, parts[1:], strict=False)
    ):
        raise ValueError("Only a full TDX build can publish l1_l2_factors")
    return path


def atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def load_daily_range(
    root: Path,
    rel: str,
    end_date: str,
    lookback: int = 300,
    columns: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Load the last `lookback` dt=YYYYMMDD partitions with dt <= end_date."""
    dates = [d for d in list_partition_dates(root, rel) if d <= end_date]
    if not dates:
        return pd.DataFrame(columns=list(columns) if columns else None)
    chosen = dates[-lookback:]
    frames = []
    for d in chosen:
        p = partition_path(root, rel, d)
        if not p.is_file():
            continue
        frames.append(pd.read_parquet(p, columns=list(columns) if columns else None))
    if not frames:
        return pd.DataFrame(columns=list(columns) if columns else None)
    return pd.concat(frames, ignore_index=True)


def universe_symbols(root: Path, date_str: str) -> list[str]:
    """Official A-share universe from daily_forward latest partition <= date."""
    rel = "1_kline_data/daily_forward"
    dates = [d for d in list_partition_dates(root, rel) if d <= date_str]
    if not dates:
        return []
    for d in reversed(dates):
        p = partition_path(root, rel, d)
        if not p.is_file():
            continue
        syms = pd.read_parquet(p, columns=["symbol"])["symbol"].astype(str).tolist()
        return sorted(set(syms))
    return []
