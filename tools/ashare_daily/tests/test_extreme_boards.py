"""Synthetic prior-only tests for 880865 and 880866."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ashare_daily import extreme_boards as boards  # noqa: E402

_CALENDAR = "2_base_sector/trading_calendar/trading_days.parquet"
_HISTORY = "2_base_sector/instrument_detail/history"
_ACTIONS = "3_financial_data/dividend_factors"
_DATES = ["20241101", "20250304", "20250305", "20250306", "20250307"]
_D1, _D2 = "20250310", "20250311"


def _write(path, **columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns).to_parquet(path, index=False)


def _bars(root, day, symbols, high, low, volume=100):
    _write(
        root / f"1_kline_data/daily_unadjusted/dt={day}/data.parquet",
        symbol=symbols,
        high=high,
        low=low,
        volume=volume,
    )


@pytest.fixture
def source(tmp_path, monkeypatch):
    # A short calendar puts the 3-session and full-window boundaries in view.
    monkeypatch.setattr(boards, "_LOOKBACK", 5)
    _write(
        tmp_path / _CALENDAR,
        TradingDate=[*_DATES, "20250308", _D1, _D2],
        IsTradingDay=[1, 1, 1, 1, 1, 0, 1, 1],
    )
    (tmp_path / _ACTIONS).mkdir(parents=True)
    _write(tmp_path / _HISTORY / f"dt={_D2}.parquet", invalid=[1])
    return tmp_path


def test_prior_250_sessions_required(tmp_path):
    dates = pd.bdate_range(end="2025-03-10", periods=250).strftime("%Y%m%d")
    _write(tmp_path / _CALENDAR, TradingDate=dates, IsTradingDay=1)
    with pytest.raises(ValueError, match="250 prior sessions"):
        boards.ExtremeBoards(tmp_path, [_D1])


def test_instrument_age_prelisting_and_three_day_ties(source):
    # 000001 listed 60 calendar days ago. Its earlier quoted prices are placeholders.
    symbols = [f"00000{i}.SZ" for i in range(1, 8)] + ["920001.BJ"]
    _write(
        source / _HISTORY / "dt=20250307.parquet",
        Symbol=["sz000001", *symbols[1:]],
        J_start=[
            "20250106",
            "20250107",
            "0",
            "20250311",
            "20200101",
            "20200101",
            "20200101",
            "20200101",
        ],
        HqDate="20250307",
    )
    for i, day in enumerate(_DATES):
        # 000005 is halted. 000006 repeats both old extremes three sessions
        # ago. 000007 has its extremes four sessions ago, outside the range.
        _bars(
            source,
            day,
            symbols,
            [
                50 if i == 0 else 15,
                20,
                20,
                20,
                20,
                20 if i in (0, 2) else 15,
                20 if i == 1 else 15,
                20,
            ],
            [
                1 if i == 0 else 5,
                10,
                10,
                10,
                10,
                3 if i in (0, 2) else 5,
                3 if i == 1 else 5,
                10,
            ],
            [100, 100, 100, 100, 0 if i == 4 else 100, 100, 100, 100],
        )
    frame = boards.ExtremeBoards(source, [_D1]).estimate(_D1)
    assert list(frame) == ["SectorCode", "SectorName", "Symbol"]
    assert len(frame) == 4
    assert (
        frame.groupby("SectorName").SectorCode.first().to_dict()
        == boards.EXTREME_BOARDS
    )
    assert frame.groupby("SectorName").Symbol.agg(set).to_dict() == {
        "近期新高": {"000001.SZ", "000006.SZ"},
        "近期新低": {"000001.SZ", "000006.SZ"},
    }


def test_ex_date_order_rights_cash_and_cached_windows(source):
    symbols = ["600000.SH", "000001.SZ"]
    _write(
        source / _HISTORY / "dt=20250307.parquet",
        Symbol=symbols,
        J_start="20200101",
    )
    # 110 -> (110 - 1) / 2 -> (54.5 + 10) / 1.5 = 43.
    # The ex-rights day's 43.05 high is already on the new basis.
    highs = [110, 54.5, 43.05, 41, 40, 39]
    lows = [40, 22, 20, 25, 21, 22]
    for i, day in enumerate([*_DATES, _D1]):
        _bars(
            source,
            day,
            symbols,
            [highs[i], 70 if i == 1 else (40 if i == 5 else 65)],
            [lows[i], 50 if i == 1 else (35 if i == 5 else 55)],
        )
    _write(
        source / _ACTIONS / "600000.SH.parquet",
        time=pd.to_datetime(["20250305", "20250304", "20250307"]),
        type=["1", "1", "15"],
        interest=[0, 10, 1000],
        stockBonus=[0, 10, 0],
        allotment=[5, 0, 0],
        allotPrice=[20, 0, 0],
    )
    # Effective on the first *target* day, only available in the second window.
    second = source / _ACTIONS / "000001.SZ.parquet"
    _write(
        second,
        time=[pd.Timestamp(_D1)],
        type=1,
        interest=400,
        stockBonus=0,
        allotPrice=0,
        allotment=0,
    )
    engine = boards.ExtremeBoards(source, {_D2, _D1})
    first = engine.estimate(_D1)
    assert first.values.tolist() == [["880865.SH", "近期新高", "600000.SH"]]
    # The next window reuses overlapping bars and the unadjusted event cache.
    _write(second, invalid=[1])
    _write(
        source / "1_kline_data/daily_unadjusted/dt=20250305/data.parquet", invalid=[1]
    )
    later = engine.estimate(_D2)
    assert "000001.SZ" in set(later.loc[later.SectorCode.eq("880865.SH"), "Symbol"])
    pd.testing.assert_frame_equal(engine.estimate(_D1), first)


def test_missing_or_misdated_snapshot_and_unknown_days(source):
    with pytest.raises(ValueError, match="Unknown trading session"):
        boards.ExtremeBoards(source, ["20250308"])
    model = boards.ExtremeBoards(source, [_D1])
    with pytest.raises(ValueError, match="Unrequested"):
        model.estimate(_D2)
    with pytest.raises(ValueError, match="No dated instrument"):
        model.estimate(_D1)
    _write(
        source / _HISTORY / "dt=20250307.parquet",
        Symbol=["000001.SZ"],
        J_start="20200101",
        HqDate=_D1,
    )
    with pytest.raises(ValueError, match="HqDate"):
        boards.ExtremeBoards(source, [_D1]).estimate(_D1)


def test_future_bad_distribution_cannot_change_earlier_result(source):
    _write(
        source / _HISTORY / "dt=20250307.parquet",
        Symbol=["000001.SZ"],
        J_start="20200101",
    )
    for date in [*_DATES, _D1]:
        _bars(source, date, ["000001.SZ"], 12, 10)
    _write(
        source / _ACTIONS / "000001.SZ.parquet",
        time=[pd.Timestamp(_D1)],
        type="1",
        interest=0,
        stockBonus=-10,
        allotment=0,
        allotPrice=0,
    )
    model = boards.ExtremeBoards(source, [_D1, _D2])
    assert len(model.estimate(_D1)) == 2
    with pytest.raises(ValueError, match="Invalid distribution"):
        model.estimate(_D2)


def test_misdated_bar_is_rejected(source):
    _write(
        source / _HISTORY / "dt=20250307.parquet",
        Symbol=["000001.SZ"],
        J_start="20200101",
    )
    _write(
        source / "1_kline_data/daily_unadjusted/dt=20250307/data.parquet",
        symbol=["000001.SZ"],
        time=pd.Timestamp(_D1),
        high=10,
        low=9,
        volume=100,
    )
    with pytest.raises(ValueError, match="Daily bar date"):
        boards.ExtremeBoards(source, [_D1]).estimate(_D1)
