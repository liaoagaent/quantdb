"""Unit tests for Wind/baidudesk raw L2 loaders."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ashare_daily import wind_io  # noqa: E402


def test_load_snapshot_preserves_exported_midday_quotes(tmp_path: Path):
    # The two quotes at noon differ. Rebuilding from the morning loses both.
    df = pd.DataFrame(
        [
            [1, 0, 20261218, 113000000, 101000],
            [1, 0, 20261218, 130000000, 104000],
            [1, 0, 20261218, 120000000, 102000],
            [1, 0, 20261218, 120000000, 103000],
        ],
        columns=wind_io.SNAP_COLS[:5],
    )
    folder = tmp_path / "600001.SH"
    folder.mkdir()
    df.to_csv(folder / "行情.csv", index=False, encoding="gbk")
    out = wind_io.load_snapshot(folder)
    assert out.seconds.tolist() == [41400, 43200, 43200, 46800]
    assert out.price.tolist() == [10.1, 10.2, 10.3, 10.4]


def test_enrich_snapshot_adds_midday_rows_and_trims_after_hours(tmp_path: Path) -> None:
    base = {
        "time": [41402000, 46802000, 150002000, 150023000, 150200000],
        "seconds": [41402.0, 46802.0, 54002.0, 54023.0, 54120.0],
        "ask_price1": [10.0] * 5,
        "bid_price1": [9.99] * 5,
        "volume": [0.0] * 5,
        "amount": [0.0] * 5,
        "price": [10.0] * 5,
    }
    df = pd.DataFrame(base)
    out = wind_io._enrich_snapshot(df, tmp_path / "600519.SH")
    # 4 original rows <= 15:01:30 + 180 SH midday rows
    assert len(out) == 184
    assert int((out["seconds"] == 41400.0).sum()) == 1
    assert int((out["seconds"] == 46770.0).sum()) == 1
    # rows after 15:01:30 are dropped
    assert not (out["seconds"] == 54120.0).any()
    assert (out["seconds"] == 54023.0).any()

    sz = wind_io._enrich_snapshot(df.copy(), tmp_path / "000001.SZ")
    # 4 original + 89 SZ midday rows
    assert len(sz) == 93
    assert int(sz["seconds"].between(41460.0, 46740.0).sum()) == 89


def test_load_order_maps_sz_types_and_keeps_u(tmp_path: Path) -> None:
    rows = [
        [1, 0, 20261218, 93000000, 1, 1, "0", "B", 100000, 100],
        [1, 0, 20261218, 93001000, 2, 2, "1", "S", 100000, 100],
        [1, 0, 20261218, 93002000, 3, 3, "U", "B", 100000, 100],
    ]
    df = pd.DataFrame(rows, columns=wind_io.ORDER_COLS)
    df.to_csv(tmp_path / "逐笔委托.csv", index=False, encoding="gbk")
    out = wind_io.load_order(tmp_path)
    assert out["order_type"].tolist() == ["A", "D", "U"]
    assert out["order_code"].tolist() == ["B", "S", "B"]


def test_load_deal_filters_cancel_rows_and_infers_auction_side(tmp_path: Path) -> None:
    rows = [
        # real trades
        [1, 0, 20261218, 93000000, 1, "0", "", "B", 100000, 100, 2, 1],
        [1, 0, 20261218, 93001000, 2, "0", "", "", 100000, 100, 2, 1],
        # SZ cancel row (成交代码=C, price=0)
        [1, 0, 20261218, 93002000, 3, "C", "", "", 0, 100, 3, 4],
    ]
    df = pd.DataFrame(rows, columns=wind_io.DEAL_COLS)
    df.to_csv(tmp_path / "逐笔成交.csv", index=False, encoding="gbk")
    out = wind_io.load_deal(tmp_path)
    assert len(out) == 2
    assert out["side"].tolist() == [0, 1]
    assert out["price"].tolist() == [10.0, 10.0]
