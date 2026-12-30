"""Synthetic as-of checks for the TDX margin balance screen."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ashare_daily import margin_board as board  # noqa: E402

_DAY = "20250113"
_AS_OF = "20250109"
_FILE = "vipdoc/cw/gpsz000002.dat"


def _write(path, **columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns).to_parquet(path, index=False)


@pytest.fixture
def source(tmp_path, monkeypatch):
    monkeypatch.setattr(board, "_changes", lambda *_: [])
    symbols = ["000001.SZ", "000002.SZ", "600001.SH", "600002.SH", "920001.BJ"]
    _write(
        tmp_path / "2_base_sector/trading_calendar/trading_days.parquet",
        TradingDate=[_AS_OF, "20250110", "20250111", _DAY],
        IsTradingDay=[1, 1, 0, 1],
    )
    _write(
        tmp_path / "2_base_sector/instrument_detail/history/dt=20250108.parquet",
        Symbol=symbols,
        IsSTGP=["0", "0", "0", "1", "0"],
        BelongRZRQ="1",
        J_zgb=200000,
        ActiveCapital=100000,
    )
    _write(
        tmp_path / "2_base_sector/instrument_detail/history/dt=20250110.parquet",
        invalid=[1],
    )
    _write(
        tmp_path / "1_kline_data/daily_unadjusted/dt=20250109/data.parquet",
        symbol=symbols,
        close=10,
    )
    _write(
        tmp_path / "5_technical_derived/valuation/dt=20250109/data.parquet",
        symbol=symbols,
        circulating_capital=100000,
        total_capital=200000,
    )
    # 9.996% rounds to 10.00%. 9.994% misses, and ST/BJ names are excluded.
    _write(
        tmp_path / "2_base_sector/margin_trading/dt=20250109/data.parquet",
        symbol=[symbols[0], *symbols[2:]],
        finance_balance=[9.996, 9.994, 40, 50],
    )
    _write(
        tmp_path / "kpl_concept_cons/year=2025/month=01/data.parquet",
        trade_date=[_AS_OF],
        con_code="sz000001",
        con_name="普通股票",
    )
    (tmp_path / _FILE).parent.mkdir(parents=True)
    return tmp_path


def _model(root):
    return board.MarginBoard(root, [_DAY], tdx_root=root, tushare=root)


def test_two_session_lag_and_exact_date_supplement(source):
    rows = np.array(
        [
            (3, 20250108, 40, 0),
            (3, 20250109, 11, 0),
            (3, 20250110, 0, 0),
            (25, 20250109, 0, 0),
        ],
        dtype=board._GP,
    )
    rows.tofile(source / _FILE)
    model = _model(source)
    result = model.estimate(_DAY)
    assert result.columns.tolist() == ["SectorCode", "SectorName", "Symbol"]
    assert result.Symbol.tolist() == ["000001.SZ", "000002.SZ"]
    assert (
        result.groupby("SectorName").SectorCode.first().to_dict() == board.MARGIN_BOARD
    )
    assert model.missing_balances[_AS_OF] == ()


def test_never_fill_from_adjacent_session(source):
    np.array([(3, 20250110, 40, 0)], dtype=board._GP).tofile(source / _FILE)
    model = _model(source)
    assert model.estimate(_DAY).Symbol.tolist() == ["000001.SZ"]
    assert model.missing_balances[_AS_OF] == ("000002.SZ",)


def test_tie_at_one_hundred_after_rounding(source):
    symbols = [f"{i:06}.SZ" for i in range(1, 102)]
    _write(
        source / "2_base_sector/instrument_detail/history/dt=20250108.parquet",
        Symbol=symbols,
        IsSTGP="0",
        BelongRZRQ="1",
        J_zgb=200000,
        ActiveCapital=100000,
    )
    _write(
        source / "1_kline_data/daily_unadjusted/dt=20250109/data.parquet",
        symbol=symbols,
        close=10,
    )
    _write(
        source / "5_technical_derived/valuation/dt=20250109/data.parquet",
        symbol=symbols,
        circulating_capital=100000,
        total_capital=200000,
    )
    # The first two values both round to 10.06%, so code order breaks the tie.
    _write(
        source / "2_base_sector/margin_trading/dt=20250109/data.parquet",
        symbol=symbols,
        finance_balance=[10.058, 10.057, *([12] * 99)],
    )
    assert _model(source).estimate(_DAY).Symbol.tolist() == symbols[1:]


def test_malformed_stock_history_and_missing_lag(source):
    (source / _FILE).write_bytes(b"bad")
    with pytest.raises(ValueError, match="Incomplete TDX"):
        _model(source).estimate(_DAY)
    with pytest.raises(ValueError, match="two prior"):
        board.MarginBoard(source, ["20250110"], tdx_root=source, tushare=source)


def test_latest_positive_float_within_quarter():
    symbols = ["000001.SZ", "000002.SZ", "000003.SZ"]
    stocks = pd.DataFrame(
        {"J_zgb": [5000, 6000, 5000], "ActiveCapital": 2000}, index=symbols
    )
    valuation = pd.DataFrame(
        {"total_capital": 5000, "circulating_capital": 1000}, index=symbols
    )
    events = [
        ("20241231", symbols[0], SimpleNamespace(songgu_qianzongguben=1)),
        ("20250102", symbols[2], SimpleNamespace(songgu_qianzongguben=0.3)),
        ("20250109", symbols[2], SimpleNamespace(songgu_qianzongguben=0.4)),
        ("20250110", symbols[2], SimpleNamespace(songgu_qianzongguben=0.5)),
    ]
    result = board._float_as_of(_AS_OF, stocks, valuation, events)
    assert result.to_list() == [1000, 2000, 4000]
    assert valuation.circulating_capital.eq(1000).all()
