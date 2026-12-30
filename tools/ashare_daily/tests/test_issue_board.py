"""Regression coverage for issue-price sources and as-of adjustment."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ashare_daily import extreme_boards as extreme  # noqa: E402
from ashare_daily.issue_board import ISSUE_BOARD, IssueBoard  # noqa: E402
from ashare_daily.listing_boards import ListingBoards  # noqa: E402

_DAY = "20250310"
_DATES = ["20250303", "20250304", "20250305", "20250306", "20250307"]
_HISTORY = "2_base_sector/instrument_detail/history"
_ACTIONS = "3_financial_data/dividend_factors"
_QUOTES = "daily/year=2024/month=12/data.parquet"


def _write(path, **columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns).to_parquet(path, index=False)


def _snapshot(root, symbols, price, close, *, start="20241202", volume=100):
    _write(
        root / _HISTORY / "dt=20250304.parquet",
        Symbol=symbols,
        J_start=start,
        IPO_Price=price,
        HqDate="20250304",
    )
    for d in _DATES:
        _write(
            root / f"1_kline_data/daily_unadjusted/dt={d}/data.parquet",
            symbol=symbols,
            high=20,
            low=1,
            close=close,
            volume=volume,
        )


def _cash(root, symbol, date, value):
    _write(
        root / _ACTIONS / f"{symbol}.parquet",
        time=pd.to_datetime(date),
        type="1",
        interest=value,
        stockBonus=0,
        allotment=0,
        allotPrice=0,
    )


@pytest.fixture
def source(tmp_path, monkeypatch):
    monkeypatch.setattr(extreme, "_LOOKBACK", 5)
    root = tmp_path / "data"
    _write(
        root / "2_base_sector/trading_calendar/trading_days.parquet",
        TradingDate=[*_DATES, _DAY],
        IsTradingDay=1,
    )
    (root / _ACTIONS).mkdir(parents=True)
    _write(root / _HISTORY / f"dt={_DAY}.parquet", invalid=[1])
    return root, tmp_path / "ts"


def test_beijing_and_transfer_actions_use_different_bases(source):
    root, ts = source
    symbols = ["920001.BJ", "300001.SZ", "600001.SH", "600002.SH"]
    _snapshot(root, symbols, [12, 10, 0, 8], [10.5, 10.5, 8, 9])
    _write(
        ts / _QUOTES,
        trade_date=["20241202", "20241202", "20241202", "20241203"],
        ts_code=["sz300001", "600001.SH", "600002.SH", "300001.SZ"],
        pre_close=[12, 10, 15, 1],
    )
    for symbol in symbols[:2]:
        _cash(root, symbol, ["20240102", "20241204", _DAY], [20, 5, 100])
    listings = ListingBoards(root, [_DAY])
    model = IssueBoard(root, [_DAY], ts, listings=listings)
    result = model.estimate(_DAY)
    assert result.columns.tolist() == ["SectorCode", "SectorName", "Symbol"]
    assert result.Symbol.tolist() == ["300001.SZ", "600001.SH"]
    assert result.groupby("SectorName").SectorCode.first().to_dict() == ISSUE_BOARD
    assert model.missing_prices[_DAY] == ()


def test_round_once_then_apply_strict_cutoff_and_ten_year_horizon(source):
    root, ts = source
    symbols = ["000001.SZ", "000002.SZ", "000003.SZ", "000004.SZ", "000005.SZ"]
    _snapshot(
        root,
        symbols,
        [7, 10, 10, 10, 10],
        [6.79, 9.8, 9, 9, 9],
        start=["20241202", "20241202", "20150307", "20150306", _DAY],
        volume=[100, 100, 0, 100, 100],
    )
    # 6.926 rounds to 6.93. Its 98% boundary then exceeds the close of 6.79.
    _cash(root, "000001.SZ", ["20250102"], [0.74])
    result = IssueBoard(root, [_DAY], ts).estimate(_DAY)
    assert result.Symbol.tolist() == ["000001.SZ", "000003.SZ"]


def test_missing_prices_and_first_positive_trade_after_snapshot(source):
    root, ts = source
    symbols = ["000001.SZ", "000002.SZ", "920001.BJ"]
    _snapshot(root, symbols, [0, -2, 10], 9, start=["20241202", "20241202", "0"])
    for d in _DATES[:3]:
        _write(
            root / f"1_kline_data/daily_unadjusted/dt={d}/data.parquet",
            symbol=symbols,
            high=20,
            low=1,
            close=9,
            volume=[100, 100, 0],
        )
    _write(
        ts / _QUOTES,
        ts_code=symbols[:2],
        trade_date=["20241203", "20241202"],
        pre_close=[20, 0],
    )
    model = IssueBoard(root, [_DAY], ts)
    assert model.estimate(_DAY).Symbol.tolist() == ["920001.BJ"]
    assert model.missing_prices[_DAY] == ("000001.SZ", "000002.SZ")


def test_reject_duplicate_listing_quotes_after_normalization(source):
    root, ts = source
    _snapshot(root, ["000001.SZ"], 0, 9)
    _write(
        ts / _QUOTES,
        ts_code=["000001.SZ", "sz000001"],
        trade_date="20241202",
        pre_close=[10, 9],
    )
    with pytest.raises(ValueError, match="Duplicate listing quotes"):
        IssueBoard(root, [_DAY], ts).estimate(_DAY)
