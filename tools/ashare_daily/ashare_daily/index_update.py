"""Update 1_kline_data/index_daily for a target date using eltdx (TDX 7709)."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from .common import atomic_write_parquet, list_partition_dates, partition_path

log = logging.getLogger("ashare_daily.index_update")

INDEX_COLUMNS = ["symbol", "time", "open", "high", "low", "close", "volume", "amount", "Category"]


def _tdx_code(symbol: str) -> str:
    code, _, suffix = symbol.partition(".")
    mk = suffix.lower()
    if mk not in ("sh", "sz", "bj"):
        raise ValueError(f"unsupported index symbol {symbol}")
    return f"{mk}{code}"


def update_index_daily(root: Path, target_date: str) -> pd.DataFrame:
    target_date = str(target_date).replace("-", "")[:8]
    rel = "1_kline_data/index_daily"
    out_path = partition_path(root, rel, target_date)
    if out_path.is_file():
        df = pd.read_parquet(out_path)
        log.info("index_daily %s already exists rows=%d", target_date, len(df))
        return df
    # reference universe/categories from latest prior partition
    dates = [d for d in list_partition_dates(root, rel) if d < target_date]
    if not dates:
        raise FileNotFoundError(f"no prior index_daily partition under {root / rel}")
    ref = pd.read_parquet(partition_path(root, rel, dates[-1]))
    cats = dict(zip(ref["symbol"].astype(str), ref["Category"].astype(str), strict=True))
    symbols = [str(s) for s in ref["symbol"].tolist()]

    from eltdx import TdxClient

    target_ts = pd.Timestamp(target_date)
    rows = []
    failed = []
    with TdxClient(timeout=6) as client:
        for symbol in symbols:
            try:
                code = _tdx_code(symbol)
                # A weekly gap or a retry after a holiday can exceed three bars.
                count = max(3, (pd.Timestamp.today() - target_ts).days + 1)
                bars = client.bars.get(code, period="day", count=min(count, 800))
                match = None
                for b in bars.bars:
                    if pd.Timestamp(b.time.date()) == target_ts:
                        match = b
                        break
                if match is None:
                    failed.append((symbol, "no bar for date"))
                    continue
                volume = getattr(match, "volume_wire_value", None)
                if volume is None:
                    volume = getattr(match, "volume_raw", 0) / 100.0
                amount = getattr(match, "amount", None)
                if amount is None:
                    amount = getattr(match, "amount_raw", 0.0)
                rows.append({
                    "symbol": symbol,
                    "time": target_ts,
                    "open": float(match.open),
                    "high": float(match.high),
                    "low": float(match.low),
                    "close": float(match.close),
                    "volume": float(volume) * 100.0,
                    "amount": float(amount) / 10000.0,
                    "Category": cats.get(symbol, ""),
                })
            except Exception as exc:  # noqa: BLE001
                failed.append((symbol, f"{type(exc).__name__}: {exc}"))
    if failed:
        log.warning("index_daily %s: %d/%d failed: %s", target_date, len(failed), len(symbols), failed[:5])
    df = pd.DataFrame(rows).reindex(columns=INDEX_COLUMNS)
    if failed or df.empty or df["symbol"].duplicated().any():
        raise RuntimeError(
            f"index_daily {target_date}: incomplete {len(df)}/{len(symbols)}, "
            f"missing {failed[:5]}"
        )
    df = df.sort_values("symbol").reset_index(drop=True)
    atomic_write_parquet(df, out_path)
    return df


__all__ = ["update_index_daily"]
