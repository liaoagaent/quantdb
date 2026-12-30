import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import collect_record_history as collect  # noqa: E402
from ashare_daily import record_boards as board  # noqa: E402


def test_eligible_after_365_calendar_days():
    birth = pd.Series(pd.to_datetime(["2025-12-22", "2025-12-23", "2025-12-24", None]))
    assert board._eligible(birth, "20261223").tolist() == [True, False, False, False]


def test_adjust_on_ex_date_without_future_peek_and_keep_ties():
    dates = np.array([20261217, 20261218, 20261221, 20261222])
    values = np.array([[12.0, 10.0], [11.0, 9.0], [11.0, 8.0], [23.0, 1.0]])
    events = [("20261221", (10.0, 0.0, 0.0, 0.0)), ("20261222", (0.0, 0.0, 0.0, 10.0))]
    actual = board._extremes(
        dates, values, events, "600000.SH", ["20261221", "20261218"]
    )
    assert actual == {"20261218": (False, True), "20261221": (True, True)}
    assert values[0, 0] == 12.0
    early = board._extremes(dates, values, events, "600000.SH", ["20261218"])
    assert early["20261218"] == actual["20261218"]


def test_ignore_pre_listing_prices_and_require_old_history():
    stock = "920001.BJ"
    x = pd.DataFrame(
        {
            "trade_date": ["20091231", "20100115", "20100116"],
            "high": [100, 10, 11],
            "low": [1, 3, 2],
            "ts_code": stock,
        }
    )
    d, v, gap = board._check_early(stock, "20100101", x)
    assert d.tolist() == [20100115, 20100116] and gap == 14
    assert v.tolist() == [[10.0, 3.0], [11.0, 2.0]]
    for bad in [
        x.iloc[0:1],
        pd.concat([x, x]),
        x.assign(ts_code="600000.SH"),
        x.assign(high=0),
        x.assign(low=float("nan")),
        x.assign(trade_date="20160104"),
    ]:
        with pytest.raises(ValueError, match="earlier"):
            board._check_early(stock, "20100101", bad)


def test_native_day_rejects_partial_record_and_filters_no_trade(tmp_path):
    folder = tmp_path / "vipdoc" / "sh" / "lday"
    folder.mkdir(parents=True)
    file = folder / "sh600000.day"
    bars = np.zeros(3, dtype=board._BAR)
    bars["date"] = [20261217, 20261218, 20261221]
    bars["volume"] = [0, 50, 25]
    bars["high"] = 1110
    bars["low"] = 905
    bars.tofile(file)
    dates, values = board._native(tmp_path, "600000.SH", "20261217", "20261218")
    assert dates.tolist() == [20261218]
    assert values.tolist() == [[11.1, 9.05]]
    file.write_bytes(file.read_bytes() + b"x")
    with pytest.raises(ValueError, match="Truncated"):
        board._native(tmp_path, "600000.SH", "20261217", "20261218")


def test_collect_public_bars_ignores_modern_bars_and_rejects_duplicates(monkeypatch):
    monkeypatch.setattr(collect.time, "sleep", lambda _: None)
    bars = [
        SimpleNamespace(time=pd.Timestamp(d), high=12, low=9)
        for d in ["20090105", "20081231"]
    ]
    client = SimpleNamespace(
        bars=SimpleNamespace(get=lambda *a, **kw: SimpleNamespace(bars=bars))
    )
    assert collect.history(client, "600000.SH") == [("600000.SH", "20081231", 12, 9)]
    bars.append(bars[-1])
    with pytest.raises(ValueError, match="Invalid"):
        collect.history(client, "600000.SH")
