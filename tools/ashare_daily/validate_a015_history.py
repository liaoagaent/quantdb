"""Read-only replay of WQ015 across a historical batch or rolling snapshots.

Batch membership is defined at the batch end and can exhibit survivorship bias.
Never use a batch replay as a point-in-time backtest or as a daily update.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ashare_daily import factor_dictionary as fd
from ashare_daily.factor_expr_np import _stable_pair_rolling

sys.path.insert(0, str(fd.REPO_ROOT))
from backend.shared.stock_utils import StockCodeUtil


def ranks(values):
    return pd.DataFrame(values).rank(axis=1, pct=True, method="average").to_numpy()


def calculate(high, volume, *, last_only=False):
    """Compute before reading any official outputs. Keep all rolling state."""
    x, y = ranks(high), ranks(volume)
    corr = _stable_pair_rolling(x, y, 3, "corr", min_periods=2, use_shifted=False)
    if last_only:
        corr = corr[-3:]
    outer = ranks(corr)
    return -pd.DataFrame(outer).rolling(3, min_periods=2).sum().to_numpy("f")


def _since(day, days):
    return (datetime.strptime(day, "%Y%m%d") - timedelta(days=days)).strftime("%Y%m%d")


def _files(root, rel, start, end):
    return [
        fd.partition_path(root, rel, day).as_posix()
        for day in fd.list_partition_dates(root, rel)
        if start <= day <= end and fd.partition_path(root, rel, day).is_file()
    ]


def _check_reference(files):
    if not files:
        raise ValueError("no official snapshots in this interval")
    for path in files:
        metadata = pq.read_schema(path).metadata or {}
        attrs = json.loads(metadata.get(b"PANDAS_ATTRS", b"{}"))
        if attrs.get("source") == "self_built_ashare_daily":
            raise ValueError(f"expected an independent reference: {path}")


def read_prices(con, root, start, end):
    """Read only the price and volume fields needed by this factor."""
    bw = _files(root, "1_kline_data/daily_backward", start, end)
    raw = _files(root, "1_kline_data/daily_unadjusted", start, end)
    tech = _files(root, fd.TECHNICAL_SOURCE, start, end)
    l2 = _files(root, "6_ml_datasets/l1_l2_factors", start, end)
    if not bw or not raw or not tech or not l2:
        raise ValueError("missing source partitions")
    # Preserve exact unadjusted price ties. Multiplying through two inverse
    # adjustments can move a price by one float64 step and split an equal rank.
    frame = con.execute(
        """
        SELECT b.dt, b.symbol,
               CASE WHEN t.close = u.close AND u.high IS NOT NULL THEN u.high
                    WHEN l.high IS NOT NULL THEN l.high
                    WHEN b.close > 0 AND t.close > 0 AND t.close != b.close
                         THEN b.high * (t.close / b.close)
                    ELSE b.high END AS high,
               coalesce(l.volume, b.volume) AS volume
        FROM read_parquet(?) b
        LEFT JOIN read_parquet(?) u USING (dt, symbol)
        LEFT JOIN read_parquet(?) t USING (dt, symbol)
        LEFT JOIN read_parquet(?) l USING (dt, symbol)
        """,
        [bw, raw, tech, l2],
    ).fetchdf()
    high = frame.pivot(index="dt", columns="symbol", values="high")
    vol = frame.pivot(index="dt", columns="symbol", values="volume")
    return high.index.to_numpy().astype(str), high.columns, high.values, vol.values


def replay(dates, symbols, high, vol, start, mode):
    if mode not in {"batch", "rolling", "expanded"}:
        raise ValueError(f"unknown replay mode: {mode}")
    first = dates.searchsorted(start)
    if first >= len(dates) or first < 4:
        raise ValueError("need an evaluation day and four previous sessions")
    result = np.full((len(dates) - first, len(symbols)), np.nan, dtype="f")
    domestic = np.array([StockCodeUtil.exchange(s) in {"SH", "SZ"} for s in symbols])
    endpoints = [len(dates) - 1] if mode == "batch" else range(first, len(dates))
    for i in endpoints:
        active_start = dates.searchsorted(_since(dates[i], fd.ACTIVE_DAYS))
        active = np.isfinite(high[active_start : i + 1]).any(axis=0)
        if mode == "batch":
            result[:, active] = calculate(high[:, active], vol[:, active])[first:]
            continue
        begin = dates.searchsorted(_since(dates[i], fd.HISTORY_DAYS))
        eligible = (active | domestic) if mode == "expanded" else active
        h = np.where(active, high[begin : i + 1], np.nan)
        v = np.where(eligible, vol[begin : i + 1], np.nan)
        result[i - first] = calculate(h, v, last_only=True)[-1]
    return pd.DataFrame(result, index=dates[first:].astype(int), columns=symbols)


def compare(pred, ref):
    if ref.empty or ref.duplicated(["dt", "symbol"]).any():
        raise ValueError("empty or duplicate reference rows")
    row = pred.index.get_indexer(ref.dt)
    col = pred.columns.get_indexer(ref.symbol)
    if (row < 0).any() or (col < 0).any() or set(pred.index) != set(ref.dt):
        raise ValueError("reference dates or symbols missing")
    actual = pred.values[row, col]
    expected = ref.feat_wq_a015.to_numpy()
    diff = np.abs(expected.astype(float) - actual)
    mismatch = np.isnan(actual) != np.isnan(expected)
    return (
        pd.DataFrame(
            {
                "dt": ref.dt,
                "rows": 1,
                "null_mismatch": mismatch,
                "unequal": mismatch | (diff > 0),
                "max_diff": diff,
            }
        )
        .groupby("dt")
        .agg(
            {"rows": "sum", "null_mismatch": "sum", "unequal": "sum", "max_diff": "max"}
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("start")
    parser.add_argument("end")
    parser.add_argument(
        "--mode", choices=["batch", "rolling", "expanded"], required=True
    )
    args = parser.parse_args()
    root = fd.data_dir()
    for day in (args.start, args.end):
        datetime.strptime(day, "%Y%m%d")
    if args.start > args.end:
        parser.error("start must not exceed end")
    files = _files(root, fd.SCHEMA_KEY, args.start, args.end)
    _check_reference(files)
    since = "20160104" if args.mode == "batch" else _since(args.start, fd.HISTORY_DAYS)
    with duckdb.connect(config={"threads": 4}) as con:
        prices = read_prices(con, root, since, args.end)
        pred = replay(*prices, args.start, args.mode)
        del prices
        ref = con.execute(
            "SELECT dt, symbol, feat_wq_a015 FROM read_parquet(?)", [files]
        ).fetchdf()
    stats = compare(pred, ref)
    bad = stats[stats.unequal > 0]
    print(
        f"days={len(stats)} rows={stats.rows.sum()} unequal={stats.unequal.sum()} "
        f"null_mismatch={stats.null_mismatch.sum()} failed_days={len(bad)}"
    )
    if len(bad):
        print(bad.head(12).to_string())
        raise SystemExit(1)


if __name__ == "__main__":
    main()
