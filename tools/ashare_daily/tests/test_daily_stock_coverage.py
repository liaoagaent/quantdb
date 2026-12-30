"""Reject partial local daily bars before the rest of the lake consumes them."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

TOOLS = Path(__file__).resolve().parents[1]
for folder in (TOOLS, TOOLS.parent, TOOLS.parents[1]):
    sys.path.insert(0, str(folder))

from ashare_daily.common import partition_path  # noqa: E402
from ashare_daily.reference_update import update_daily_unadjusted  # noqa: E402
from backend.shared.stock_utils import StockCodeUtil  # noqa: E402
from tdx_reader import DAY_DTYPE  # noqa: E402

DAY = "20261228"
PREVIOUS = "20261225"
FUTURE = "20261229"
DAILY = "1_kline_data/daily_unadjusted"
MINUTE = "1_kline_data/min1_kline"
STOCKS = ["600001.SH", "000001.SZ", "920001.BJ"]


def _write(root, rel, day, frame):
    path = partition_path(root, rel, day)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    return path


def _tdx(root, symbols, day=DAY):
    bars = np.zeros(1, dtype=DAY_DTYPE)
    bars["date"] = int(day)
    bars["vol"] = 100
    for symbol in symbols:
        code, market = StockCodeUtil.split_suffix(symbol)
        folder = root / "vipdoc" / market.lower() / "lday"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{market.lower()}{code}.day").write_bytes(bars.tobytes())


def _run(root):
    return update_daily_unadjusted(root, DAY, tdx_root=root)


@pytest.mark.parametrize("missing", STOCKS)
def test_no_minute_file_cannot_hide_an_absent_exchange(tmp_path, missing):
    _write(tmp_path, DAILY, PREVIOUS, pd.DataFrame({"symbol": STOCKS}))
    _tdx(tmp_path, [s for s in STOCKS if s != missing])
    _tdx(tmp_path, [missing], FUTURE)
    with pytest.raises(ValueError, match="incomplete .* daily coverage"):
        _run(tmp_path)
    assert not partition_path(tmp_path, DAILY, DAY).exists()


def test_suspensions_new_listings_indices_and_future_rows(tmp_path):
    suspended = "000002.SZ"
    ipo = "688001.SH"
    indices = ["000001.SH", "399001.SZ", "899050.BJ"]
    _write(
        tmp_path,
        DAILY,
        PREVIOUS,
        pd.DataFrame({"symbol": STOCKS + [suspended] + indices}),
    )
    _write(tmp_path, DAILY, FUTURE, pd.DataFrame({"symbol": ["600002.SH"]}))
    actual = STOCKS + [ipo]
    minute = pd.DataFrame(
        {
            "symbol": actual + indices + [suspended, "688002.SH", "600002.SH"],
            "volume": [10] * (len(actual) + len(indices)) + [0, 0, 10],
            "time": pd.Timestamp(DAY),
        }
    )
    minute.loc[minute.symbol.eq("600002.SH"), "time"] = pd.Timestamp(FUTURE)
    _write(tmp_path, MINUTE, DAY, minute)
    _tdx(tmp_path, actual + indices)
    result = _run(tmp_path)
    assert set(pd.read_parquet(result["out"]).symbol) == set(actual)
    assert _run(tmp_path)["skipped"] == "partition already exists"


def test_late_minute_file_reopens_only_local_incomplete_partition(tmp_path):
    _tdx(tmp_path, STOCKS)
    _run(tmp_path)
    path = partition_path(tmp_path, DAILY, DAY)
    before = path.read_bytes()
    extra = "000002.SZ"
    minute = pd.DataFrame(
        {"symbol": STOCKS + [extra], "time": pd.Timestamp(DAY), "volume": 1}
    )
    _write(tmp_path, MINUTE, DAY, minute)
    with pytest.raises(ValueError, match="missing 1 traded minute stocks"):
        _run(tmp_path)
    assert path.read_bytes() == before
    _tdx(tmp_path, [extra])
    assert _run(tmp_path)["rows"] == 4
    assert set(pd.read_parquet(path).symbol) == set(STOCKS + [extra])


def test_incomplete_weekly_file_is_not_replaced(tmp_path):
    path = _write(tmp_path, DAILY, DAY, pd.DataFrame({"symbol": STOCKS[:-1]}))
    before = path.read_bytes()
    _write(tmp_path, DAILY, PREVIOUS, pd.DataFrame({"symbol": STOCKS}))
    _tdx(tmp_path, STOCKS)
    with pytest.raises(ValueError, match="unmarked.*BJ daily coverage"):
        _run(tmp_path)
    assert path.read_bytes() == before
    assert not path.with_name(".tdxlocal").exists()
