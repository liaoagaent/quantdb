"""Synthetic prior-session regression cases for momentum board estimates."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ashare_daily.momentum_boards import (  # noqa: E402
    MOMENTUM_BOARDS,
    MomentumBoards,
)

_DAY = "20250310"
_DATES = pd.bdate_range(end="20250307", periods=21).strftime("%Y%m%d").tolist()
_HISTORY = "2_base_sector/instrument_detail/history"
_BARS = "1_kline_data/daily_backward"
_RAW = "1_kline_data/daily_unadjusted"
_MONTH = "year=2025/month=03/data.parquet"
_SYMBOLS = [
    "920001.BJ",
    "600001.SH",
    "600002.SH",
    "600003.SH",
    "600004.SH",
    "600005.SH",
    "600006.SH",
    "600007.SH",
]


def _write(path, **columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns).to_parquet(path, index=False)


def _model(source):
    return MomentumBoards(source, [_DAY], tushare=source / "tushare")


@pytest.fixture
def source(tmp_path):
    _write(
        tmp_path / "2_base_sector/trading_calendar/trading_days.parquet",
        TradingDate=[*_DATES, "20250308", _DAY],
        IsTradingDay=[1] * 21 + [0, 1],
    )
    _write(
        tmp_path / _HISTORY / "dt=20250305.parquet",
        Symbol=["bj920001", *_SYMBOLS[1:]],
        HqDate="20250305",
        J_start=["20250106", "20250107", "0", *(["20230101"] * 5)],
        IsSTGP=["0"] * 3 + ["1"] + ["0"] * 4,
        ActiveCapital=[100] * 8,
    )
    _write(
        tmp_path / "tushare/kpl_concept_cons" / _MONTH,
        trade_date=["20250307", "20250307", _DAY],
        con_code=[_SYMBOLS[4], _SYMBOLS[5], _SYMBOLS[0]],
        con_name=["ST样本", "正常", "ST次日"],
    )
    _write(
        tmp_path / "tushare/top_list" / _MONTH,
        trade_date=["20250307"],
        ts_code=[_SYMBOLS[5]],
        name=["退市样本"],
    )
    for date, values in [
        (_DATES[0], [10] * 8),
        (_DATES[-4], [12] * 6 + [13, 12]),
        (_DATES[-3], [12] * 8),
        (_DATES[-2], [12] * 8),
        (_DATES[-1], [13] * 7 + [12.99]),
    ]:
        _write(
            tmp_path / _BARS / f"dt={date}/data.parquet",
            symbol=_SYMBOLS,
            time=pd.Timestamp(date),
            close=values,
            volume=[0] + [100] * 7,
        )
        if date in _DATES[-3:]:
            _write(
                tmp_path / _RAW / f"dt={date}/data.parquet",
                symbol=_SYMBOLS,
                high=values,
                low=values,
                close=values,
                volume=[0] + [100] * 7,
            )
    # Both later files are deliberately unreadable as market data.
    _write(tmp_path / _HISTORY / f"dt={_DAY}.parquet", bad=[1])
    _write(tmp_path / _BARS / f"dt={_DAY}/data.parquet", bad=[1])
    return tmp_path


def test_prior_clock_returns_and_risk_events(source):
    result = _model(source).estimate(_DAY)
    assert result.columns.tolist() == ["SectorCode", "SectorName", "Symbol"]
    assert list(result.itertuples(index=False, name=None)) == [
        ("880880.SH", "近期强势", "920001.BJ"),
    ]
    assert MOMENTUM_BOARDS["近期强势"] == "880880.SH"


def test_activity_ex_rights_and_scaled_thresholds(source):
    # The raw price halves. The correct ex-rights reference is 6, not 12.
    # First four ranges sum to 45%, 30%, 30%, 30% respectively.
    for day in _DATES[-3:]:
        close = pd.Series([6] * 8 if day != _DATES[-1] else [6.5] * 7 + [6.495])
        width = pd.Series([0.45, 0.30, 0.30, 0.30, 0.30, 0.10, 0, 0])
        _write(
            source / _RAW / f"dt={day}/data.parquet",
            symbol=_SYMBOLS,
            high=close + width,
            low=close - width,
            close=close,
            volume=[20, 10, 10, 10, 8, 20, 0, 0],
        )
    result = _model(source).estimate(_DAY)
    activity = result.loc[result.SectorName.eq("最近异动")]
    assert set(activity.SectorCode) == {"880884.SH"}
    # Includes the recently listed name and the snapshot ST, excludes unknown IPO.
    assert set(activity.Symbol) == {_SYMBOLS[0], _SYMBOLS[1], _SYMBOLS[3]}


def test_incomplete_raw_panel(source):
    _write(
        source / _RAW / f"dt={_DATES[-2]}/data.parquet",
        symbol=_SYMBOLS[1:],
        high=12,
        low=12,
        close=12,
        volume=10,
    )
    with pytest.raises(ValueError, match="stock sets disagree"):
        _model(source).estimate(_DAY)


def test_incomplete_or_misdated_price_history(source):
    path = source / _BARS / f"dt={_DATES[0]}/data.parquet"
    _write(path, symbol=_SYMBOLS[1:], close=10)
    with pytest.raises(ValueError, match="Missing adjusted price"):
        _model(source).estimate(_DAY)
    _write(path, symbol=_SYMBOLS, time=pd.Timestamp(_DAY), close=10)
    with pytest.raises(ValueError, match="date disagrees"):
        _model(source).estimate(_DAY)
    _write(path, symbol=_SYMBOLS, close=0)
    with pytest.raises(ValueError, match="Invalid adjusted close"):
        _model(source).estimate(_DAY)


def test_weak_group_uses_prior_prices_and_excludes_st_and_recent_listings(source):
    _write(
        source / _BARS / f"dt={_DATES[-1]}/data.parquet",
        symbol=_SYMBOLS,
        close=[8.0] * 7 + [8.01],
    )
    _write(
        source / _BARS / f"dt={_DATES[-4]}/data.parquet",
        symbol=_SYMBOLS,
        close=[10.0] * 6 + [8.0, 12.0],
    )
    trial = _model(source).weak(_DAY)
    assert trial.Symbol.tolist() == ["920001.BJ"]
    assert trial.SectorCode.tolist() == ["880881.SH"]


def test_unrequested_and_insufficient_history(source):
    with pytest.raises(ValueError, match="Unrequested"):
        _model(source).estimate(_DATES[-1])
    with pytest.raises(ValueError, match="21 prior"):
        MomentumBoards(source, [_DATES[-1]], tushare=source / "tushare")
    with pytest.raises(ValueError, match="Unknown trading"):
        MomentumBoards(source, ["20250308"], tushare=source / "tushare")
