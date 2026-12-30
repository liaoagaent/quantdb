"""Weekly membership, volume and point-in-time eligibility regressions."""

import struct
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ashare_daily import weekly_boards as weekly  # noqa: E402

_DATES = ["20250303", "20250304", "20250305", "20250306", "20250307"]
_MONDAY = "20250310"
_TUESDAY = "20250311"
_STOCKS = [
    "920001.BJ",
    "600001.SH",
    "600002.SH",
    "600003.SH",
    "600004.SH",
    "600005.SH",
]
_HISTORY = "2_base_sector/instrument_detail/history"
_RAW = "1_kline_data/daily_unadjusted"


def _write(path, **columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns).to_parquet(path, index=False)


def _week(root, **options):
    return weekly.WeeklyBoards(
        root, [_MONDAY, _TUESDAY], tdx_root=root / "tdx", **options
    )


@pytest.fixture
def source(tmp_path, monkeypatch):
    monkeypatch.setattr(weekly, "_COUNT", 2)
    _write(
        tmp_path / "2_base_sector/trading_calendar/trading_days.parquet",
        TradingDate=[*_DATES, "20250308", _MONDAY, _TUESDAY],
        IsTradingDay=[1] * 5 + [0, 1, 1],
    )
    _write(
        tmp_path / _HISTORY / "dt=20250303.parquet",
        Symbol=_STOCKS,
        HqDate="20250303",
        IsSTGP=["0"] * 5 + ["1"],
        ActiveCapital=[100, 100, 100, 100, 1000, 100],
        J_start=[
            (pd.Timestamp(_DATES[-1]) - pd.Timedelta(days=age)).strftime("%Y%m%d")
            for age in [100, 99, 150, 200, 210, 220]
        ],
    )
    for i, day in enumerate(_DATES):
        close = [10, 10, 10, 9 if i >= 2 else 10, 10, 10]
        _write(
            tmp_path / _RAW / f"dt={day}/data.parquet",
            symbol=_STOCKS,
            time=pd.Timestamp(day),
            close=close,
            high=close,
            low=close,
            volume=[100 if i == 0 else 0, 60, 15, 40, 100, 70],
        )
    path = tmp_path / "tdx/T0002/hq_cache/profile.dat"
    path.parent.mkdir(parents=True)
    path.write_bytes(
        struct.pack("<B7s9sI43x", 1, b"600003", b"OLD", 20250305)
        + struct.pack("<B7s9sI43x", 1, b"600002", b"OLD", 20250310)
    )
    # No session in this week can supply a bar or instrument snapshot.
    _write(tmp_path / _RAW / f"dt={_MONDAY}/data.parquet", invalid=[1])
    _write(tmp_path / _HISTORY / f"dt={_MONDAY}.parquet", invalid=[1])
    return tmp_path


def test_previous_week_eligibility_and_freeze(source):
    model = _week(source)
    result = model.estimate(_TUESDAY)
    assert list(result) == ["SectorCode", "SectorName", "Symbol"]
    assert set(result.SectorCode) == {"880837.SH"}
    assert set(result.SectorName) == {"活跃股"}
    assert result.Symbol.tolist() == ["600002.SH", "920001.BJ"]
    pd.testing.assert_frame_equal(result, model.estimate(_MONDAY))


def test_optional_names_use_previous_week_only(source):
    _write(
        source / "ts/kpl_concept_cons/year=2025/month=03/data.parquet",
        trade_date=["20250307", _MONDAY],
        con_code=["600002.SH", "920001.BJ"],
        con_name=["ST样本", "ST次周"],
    )
    result = _week(source, tushare=source / "ts").estimate(_TUESDAY)
    assert set(result.Symbol) == {"600004.SH", "920001.BJ"}


def test_missing_intermediate_bar_fails_closed(source):
    path = source / _RAW / f"dt={_DATES[1]}/data.parquet"
    _write(path, symbol=_STOCKS[1:], high=10, low=10, close=10, volume=10)
    with pytest.raises(ValueError, match="Incomplete volume history"):
        _week(source).estimate(_MONDAY)


def test_unknown_unrequested_or_short_history(source):
    with pytest.raises(ValueError, match="Unrequested"):
        _week(source).estimate(_DATES[-1])
    with pytest.raises(ValueError, match="Unknown trading"):
        weekly.WeeklyBoards(source, ["20250308"], tdx_root=source / "tdx")
    with pytest.raises(ValueError, match="five prior-week"):
        weekly.WeeklyBoards(source, [_DATES[-1]], tdx_root=source / "tdx")
