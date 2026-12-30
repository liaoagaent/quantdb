"""Causal listing and oversold board regressions."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ashare_daily import extreme_boards as extreme  # noqa: E402
from ashare_daily.listing_boards import LISTING_BOARDS, ListingBoards  # noqa: E402

_DAY = "20250310"  # Monday, after a Friday observation.
_DATES = ["20250303", "20250304", "20250305", "20250306", "20250307"]
_HISTORY = "2_base_sector/instrument_detail/history"
_ACTIONS = "3_financial_data/dividend_factors"


def _write(path, **columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns).to_parquet(path, index=False)


def _bars(root, day, symbols, *, volume=100, high=10, close=9):
    _write(
        root / f"1_kline_data/daily_unadjusted/dt={day}/data.parquet",
        symbol=symbols,
        high=high,
        low=1,
        close=close,
        volume=volume,
    )


@pytest.fixture
def source(tmp_path, monkeypatch):
    monkeypatch.setattr(extreme, "_LOOKBACK", 5)
    _write(
        tmp_path / "2_base_sector/trading_calendar/trading_days.parquet",
        TradingDate=[*_DATES, "20250308", _DAY],
        IsTradingDay=[1, 1, 1, 1, 1, 0, 1],
    )
    (tmp_path / _ACTIONS).mkdir(parents=True)
    # Neither a later instrument file nor a target-day bar can be read.
    _write(tmp_path / _HISTORY / f"dt={_DAY}.parquet", invalid=[1])
    return tmp_path


def test_calendar_anniversaries_and_weekend_clocks(source):
    symbols = [
        "688001.SH",
        "688002.SH",
        "688003.SH",
        "688004.SH",
        "920001.BJ",
        "920002.BJ",
        "000001.SZ",
        "000002.SZ",
        "000003.SZ",
        "000004.SZ",
    ]
    days_since_ipo = [364, 365, 367, 368, 730, 731, 9, 10, 94, 95]
    _write(
        source / _HISTORY / "dt=20250307.parquet",
        Symbol=["sh688001", *symbols[1:]],
        J_start=[
            (pd.Timestamp(_DAY) - pd.Timedelta(days=age)).strftime("%Y%m%d")
            for age in days_since_ipo
        ],
    )
    for day in _DATES:
        _bars(source, day, symbols, close=[5, 5, 5, 5, 5, 5, 9, 9, 9, 9])
    frame = ListingBoards(source, [_DAY]).estimate(_DAY)
    assert list(frame) == ["SectorCode", "SectorName", "Symbol"]
    assert not frame.duplicated(["SectorCode", "Symbol"]).any()
    assert frame.groupby("SectorName").SectorCode.first().to_dict() == LISTING_BOARDS
    assert frame.groupby("SectorName").Symbol.agg(set).to_dict() == {
        "次新股": {symbols[0], symbols[1], *symbols[6:]},
        "科创板次新": set(symbols[:3]),
        "两年新股": set(symbols[2:5]),
        "近端次新": {symbols[7], symbols[8]},
        "次新超跌": {symbols[0]},
    }


def test_only_new_positive_trades_fill_unknown_listing_dates(source):
    symbols = ["000001.SZ", "000002.SZ", "000003.SZ", "000004.SZ", "920001.BJ"]
    _write(
        source / _HISTORY / "dt=20250304.parquet",
        Symbol=symbols[:4],
        J_start=["0", "0", "0", _DAY],
    )
    for i, day in enumerate(_DATES):
        # A pre-snapshot trade followed by a halt must not look like an IPO.
        _bars(
            source,
            day,
            symbols,
            volume=[
                100 if i >= 2 else 0,
                100 if i != 1 else 0,
                0,
                100,
                100 if i == 4 else 0,
            ],
            high=[100 if i < 2 else 10, 10, 10, 10, 10],
        )
    frame = ListingBoards(source, [_DAY]).estimate(_DAY)
    assert frame.Symbol.tolist() == ["000001.SZ", "920001.BJ"]
    assert set(frame.SectorName) == {"次新股"}


def test_price_basis_tie_and_shared_raw_cache(source):
    symbols = ["000001.SZ", "000002.SZ", "000003.SZ"]
    _write(
        source / _HISTORY / "dt=20250307.parquet",
        Symbol=symbols,
        J_start="20241201",
    )
    for i, day in enumerate(_DATES):
        _bars(
            source,
            day,
            symbols,
            high=[20 if i == 0 else 10, 10, 10],
            close=[7, 6, 5.99],
        )
    # First name's old high becomes 10. Third name's future event is inapplicable.
    for symbol, day in [(symbols[0], _DATES[1]), (symbols[2], _DAY)]:
        _write(
            source / _ACTIONS / f"{symbol}.parquet",
            time=[pd.Timestamp(day)],
            type=1,
            stockBonus=10,
            interest=0,
            allotment=0,
            allotPrice=0,
        )
    market = extreme.ExtremeBoards(source, [_DAY])
    before = market.estimate(_DAY)
    _write(
        source / "1_kline_data/daily_unadjusted/dt=20250303/data.parquet", invalid=[1]
    )
    _write(source / _ACTIONS / "000001.SZ.parquet", invalid=[1])
    model = ListingBoards(source, [_DAY], extreme=market)
    result = model.estimate(_DAY)
    assert result.loc[result.SectorName.eq("次新超跌"), "Symbol"].tolist() == [
        symbols[2]
    ]
    pd.testing.assert_frame_equal(market.estimate(_DAY), before)


def test_reject_wrong_window_and_snapshot(source):
    market = extreme.ExtremeBoards(source, [_DAY])
    with pytest.raises(ValueError, match="roots"):
        ListingBoards(source / "other", [_DAY], extreme=market)
    with pytest.raises(ValueError, match="Missing session"):
        ListingBoards(source, [_DATES[-1]], extreme=market)
    with pytest.raises(ValueError, match="No dated instrument"):
        ListingBoards(source, [_DAY]).estimate(_DAY)
    _write(
        source / _HISTORY / "dt=20250307.parquet",
        Symbol=["000001.SZ"],
        HqDate=_DAY,
        J_start="20241201",
    )
    with pytest.raises(ValueError, match="HqDate"):
        ListingBoards(source, [_DAY]).estimate(_DAY)
