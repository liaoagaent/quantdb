"""Check the two nested limit windows and the effective-date risk proxy."""

import struct
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ashare_daily.recent_limit_boards import (  # noqa: E402
    RECENT_LIMIT_BOARDS,
    RecentLimitBoards,
)

_DAY = "20250108"
_DATES = [
    "20241225",
    "20241226",
    "20241227",
    "20241230",
    "20241231",
    "20250102",
    "20250103",
    "20250106",
    "20250107",
]
_PROFILE = "T0002/hq_cache/profile.dat"
_HISTORY = "2_base_sector/instrument_detail/history"
_SYMBOLS = [f"600{i:03d}.SH" for i in range(1, 11)]


def _write(path, frame):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(frame).to_parquet(path, index=False)


def _event(code, effective, old="旧简称"):
    return struct.pack(
        "<B7s9sI43x", 1, code.encode("ascii"), old.encode("gb18030"), int(effective)
    )


def _model(path):
    return RecentLimitBoards(path, [_DAY], tushare=path / "ts", tdx_root=path / "tdx")


@pytest.fixture
def source(tmp_path):
    _write(
        tmp_path / "2_base_sector/trading_calendar/trading_days.parquet",
        {
            "TradingDate": [*_DATES, "20250101", _DAY],
            "IsTradingDay": [1] * 9 + [0, 1],
        },
    )
    _write(
        tmp_path / _HISTORY / "dt=20241231.parquet",
        {"Symbol": _SYMBOLS, "HqDate": "20241231", "IsSTGP": ["0"] * 9 + ["1"]},
    )
    _write(tmp_path / _HISTORY / f"dt={_DAY}.parquet", {"invalid": [1]})
    _write(
        tmp_path / "ts/kpl_concept_cons/year=2025/month=01/data.parquet",
        {
            "trade_date": [_DATES[-1], _DAY],
            "con_code": [_SYMBOLS[6], _SYMBOLS[0]],
            "con_name": ["旧简称", "ST次日"],
        },
    )
    path = tmp_path / "tdx" / _PROFILE
    path.parent.mkdir(parents=True)
    path.write_bytes(
        _event("600007", _DATES[-1])
        + _event("600008", _DAY)
        + _event("600009", _DATES[-1])
    )
    # Code 1: two limits four sessions apart, latest on the oldest eligible day.
    # Code 2: five apart. Code 3: both too early. Code 4: a down-limit only.
    # Code 5: failed seal. Code 6: suspended with a stale event.
    events = [
        {1: "U", 2: "U"},
        {3: "U"},
        {5: "Z"},
        {3: "U"},
        {1: "U", 4: "D"},
        {2: "U", 7: "U", 8: "U", 9: "U", 10: "U"},
        {5: "Z", 7: "U", 8: "U", 9: "U", 10: "U"},
        {6: "U"},
        {5: "Z"},
    ]
    rows = []
    for i, day in enumerate(_DATES):
        rows.extend(
            (day, _SYMBOLS[number - 1], event) for number, event in events[i].items()
        )
        close = [10] * 10 if i != 8 else [10] * 6 + [9, 9, 11, 10]
        _write(
            tmp_path / f"1_kline_data/daily_unadjusted/dt={day}/data.parquet",
            {
                "symbol": _SYMBOLS,
                "time": pd.Timestamp(day),
                "volume": [100] * 5 + [0] + [100] * 4,
                "high": close,
                "low": close,
                "close": close,
            },
        )
    table = pd.DataFrame(rows, columns=["trade_date", "ts_code", "limit"])
    for month, frame in table.groupby(table.trade_date.str[:6]):
        directory = f"year={month[:4]}/month={month[4:]}"
        _write(tmp_path / "ts/limit_list_d" / directory / "data.parquet", frame)
    return tmp_path


def test_rolling_windows_suspension_and_renames(source):
    model = _model(source)
    result = model.estimate(_DAY)
    assert list(result) == ["SectorCode", "SectorName", "Symbol"]
    assert (
        result.groupby("SectorName").SectorCode.first().to_dict() == RECENT_LIMIT_BOARDS
    )
    assert result.groupby("SectorName").Symbol.agg(set).to_dict() == {
        "最近多板": {_SYMBOLS[0], _SYMBOLS[7], _SYMBOLS[8]},
        "最近情绪指数": {_SYMBOLS[i] for i in [0, 1, 3, 7, 8]},
    }
    assert not result.duplicated(["SectorCode", "Symbol"]).any()
    pd.testing.assert_frame_equal(result, model.estimate(_DAY))


def test_old_st_name_does_not_trigger_new_risk(source):
    (source / "tdx" / _PROFILE).write_bytes(_event("600007", _DATES[-1], "ST旧名"))
    result = _model(source).estimate(_DAY)
    assert set(result.loc[result.Symbol.eq("600007.SH"), "SectorName"]) == set(
        RECENT_LIMIT_BOARDS
    )


def test_reject_truncated_profile(source):
    (source / "tdx" / _PROFILE).write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="name history length"):
        _model(source)


def test_reject_unrequested_session_and_incomplete_daily_feed(source):
    model = _model(source)
    with pytest.raises(ValueError, match="Unrequested"):
        model.estimate(_DATES[-1])
    path = source / "ts/limit_list_d/year=2024/month=12/data.parquet"
    frame = pd.read_parquet(path)
    _write(path, frame[frame.trade_date.ne(_DATES[0])])
    with pytest.raises(ValueError, match="Empty"):
        model.estimate(_DAY)
