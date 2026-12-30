"""Prior-day boundaries and free-float release rules for the state board."""

import os
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ashare_daily import state_board as state  # noqa: E402

_DAYS = ["20250303", "20250304", "20250305", "20250306", "20250307"]
_TARGET = "20250310"
_CODES = ["600001.SH", "600002.SH", "600003.SH", "600004.SH", "600005.SH"]
_RAW = "1_kline_data/daily_unadjusted"
_LABELS = "tdx/T0002/signals/extern_sys.txt"


def _write(path, **columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns).to_parquet(path, index=False)


def _stamp(path, day):
    ts = pd.Timestamp(day, tz="Asia/Shanghai").timestamp()
    os.utime(path, (ts, ts))


def _board(root, **kwargs):
    return state.StateBoard(
        root, [_TARGET], tdx_root=root / "tdx", tushare=root / "ts", **kwargs
    )


@pytest.fixture
def source(tmp_path, monkeypatch):
    monkeypatch.setattr(state, "_SIZE", 2)
    monkeypatch.setattr(state, "_changes", lambda *args: [])
    _write(
        tmp_path / "2_base_sector/trading_calendar/trading_days.parquet",
        TradingDate=[*_DAYS, _TARGET],
        IsTradingDay=1,
    )
    _write(
        tmp_path / "2_base_sector/instrument_detail/history/dt=20250303.parquet",
        Symbol=_CODES,
        HqDate=_DAYS[0],
        J_start="20200101",
        J_zgb=500e6,
        FreeLtgb=10e6,
        ActiveCapital=[90e6, 91e6, 92e6, 93e6, 98e6],
        IsSTGP="0",
    )
    for stock in _CODES:
        _write(
            tmp_path / f"3_financial_data/balance/{stock}.parquet",
            m_timetag=["20240930", "20241231"],
            m_anntime=["20241031", _TARGET],
            total_equity=[2 if stock == _CODES[2] else 40, 1],
            tot_liab_shrhldr_eqy=100,
        )
    _write(
        tmp_path / "ts/top10_holders/top10_holders.parquet",
        ts_code=_CODES[1],
        ann_date=["20241031", "20241031", _TARGET],
        end_date=["20240930", "20240930", "20241231"],
        holder_name=["A", "B", "C"],
        hold_amount=[5e6, 3e6, 100e6],
        hold_ratio=[10, 8, 20],
        hold_float_ratio=[0, 1, 0],
    )
    path = tmp_path / _LABELS
    path.parent.mkdir(parents=True)
    path.write_text(
        "".join(f"1|60000{i}|10001|地方,国企改革|0\n" for i in range(1, 6))
        + "1|600006|10001|地方国企改革|0\n1|600007|10008|国企改革|0\n",
        encoding="gb18030",
    )
    _stamp(path, _DAYS[-1])
    profile = tmp_path / "tdx/T0002/hq_cache/profile.dat"
    profile.parent.mkdir(parents=True)
    profile.write_bytes(struct.pack("<B7s9sI43x", 1, b"600002", b"OLD", 20250310))
    # Stock 1 compounds to +4.04% but sums to exactly 4%. Stock 2
    # declines on net from its peak and qualifies on the unrounded sum.
    for i, day in enumerate(_DAYS):
        close = [
            [10, 10, 10.2, 10.404, 10.404][i],
            [10, 10, 11, 10.35, 10.35][i],
            10,
            10,
            10,
        ]
        _write(
            tmp_path / _RAW / f"dt={day}/data.parquet",
            symbol=_CODES,
            time=pd.Timestamp(day),
            close=close,
            high=close,
            low=close,
            volume=[1, 1, 1, 0 if i == 4 else 1, 1],
            amount=[0, 0, 500, 0 if i == 4 else 300, 500],
        )
        _write(
            tmp_path / f"1_kline_data/daily_backward/dt={day}/data.parquet",
            symbol=_CODES,
            close=close,
        )
    _write(tmp_path / _RAW / f"dt={_TARGET}/data.parquet", invalid=[1])
    return tmp_path


def test_sum_suspension_disclosure_and_labels(source):
    board = _board(source)
    result = board.estimate(_TARGET)
    assert board.label_date == _DAYS[-1]
    assert not board.retrospective_days
    assert state._state_labels(board.label_source) == set(_CODES)
    assert list(result) == ["SectorCode", "SectorName", "Symbol"]
    assert set(result.SectorCode) == {"880694.SH"}
    assert set(result.SectorName) == {"活跃小盘国企"}
    assert result.Symbol.tolist() == [_CODES[1], _CODES[3]]
    with pytest.raises(ValueError, match="Unrequested"):
        board.estimate(_DAYS[-1])


def test_future_labels_require_explicit_retrospective(source):
    _stamp(source / _LABELS, _TARGET)
    with pytest.raises(ValueError, match="later than"):
        _board(source)
    board = _board(source, allow_retrospective=True)
    assert board.retrospective_days == {_TARGET}
    assert board.label_date == _TARGET
    assert board.estimate(_TARGET).Symbol.tolist() == [_CODES[1], _CODES[3]]


def test_free_float_uses_matched_transitions_and_disclosed_locks(source):
    board = _board(source)
    code = _CODES[1]
    capital = board._shares(_DAYS[0], _DAYS[0]).copy()
    original = capital.copy()
    event = SimpleNamespace(hongli_panqianliutong=9100, songgu_qianzongguben=50000)
    state._apply_event(capital, code, event, board._holders, _DAYS[2])
    assert capital.at[code, "ActiveCapital"] == 500e6
    assert capital.at[code, "FreeLtgb"] == 414e6
    state._apply_event(capital, code, event, board._holders, _DAYS[2])
    assert capital.at[code, "FreeLtgb"] == 414e6
    event.songgu_qianzongguben = 9600
    state._apply_event(original, code, event, board._holders, _DAYS[2])
    assert original.at[code, "FreeLtgb"] == 15e6


def test_release_is_effective_on_its_own_day(source, monkeypatch):
    event = SimpleNamespace(hongli_panqianliutong=9300, songgu_qianzongguben=10300)
    monkeypatch.setattr(state, "_changes", lambda *args: [(_DAYS[3], _CODES[3], event)])
    board = _board(source)
    assert board._shares(_DAYS[0], _DAYS[2]).at[_CODES[3], "FreeLtgb"] == 10e6
    assert board._shares(_DAYS[0], _DAYS[3]).at[_CODES[3], "FreeLtgb"] == 20e6
    assert board.estimate(_TARGET).Symbol.tolist() == [_CODES[1], _CODES[4]]


def test_missing_bar_is_not_a_suspension(source):
    path = source / _RAW / f"dt={_DAYS[2]}/data.parquet"
    bars = pd.read_parquet(path)
    bars.iloc[:-1].to_parquet(path, index=False)
    with pytest.raises(ValueError, match="Incomplete activity"):
        _board(source).estimate(_TARGET)
