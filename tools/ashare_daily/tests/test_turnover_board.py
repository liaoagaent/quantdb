"""As-of tests for TDX high turnover membership and float transitions."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ashare_daily import turnover_board as board  # noqa: E402

_DAYS = ["20250305", "20250306", "20250307", "20250310"]
_HISTORY = "2_base_sector/instrument_detail/history"
_SYMBOLS = [
    "000001.SZ",
    "000002.SZ",
    "300001.SZ",
    "688001.SH",
    "920001.BJ",
    "920002.BJ",
    "600001.SH",
    "600002.SH",
    "600003.SH",
    "600004.SH",
]


def _write(path, **columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns).to_parquet(path, index=False)


def _event(date, before, after, category=5, market=0):
    return SimpleNamespace(
        category=category,
        datetime=int(date),
        code="000002",
        market=market,
        hongli_panqianliutong=before,
        songgu_qianzongguben=after,
    )


@pytest.fixture
def inputs(tmp_path):
    root = tmp_path / "root"
    ts = tmp_path / "ts"
    _write(
        root / "2_base_sector/trading_calendar/trading_days.parquet",
        TradingDate=_DAYS,
        IsTradingDay=1,
    )
    _write(
        root / _HISTORY / "dt=20250305.parquet",
        Symbol=_SYMBOLS,
        HqDate="20250305",
        J_start=["20200101"] * 6 + ["20250205", "20250206", "20200101", "0"],
        ActiveCapital=100000,
        IsSTGP="0",
    )
    _write(root / _HISTORY / "dt=20250310.parquet", invalid=[1])
    for date in _DAYS[1:3]:
        _write(
            root / f"1_kline_data/daily_unadjusted/dt={date}/data.parquet",
            symbol=_SYMBOLS,
            time=pd.Timestamp(date),
            volume=[
                15000,
                16000,
                20000,
                20010,
                30000,
                30010,
                15500,
                15500,
                99000,
                99000,
            ],
        )
    _write(
        ts / "kpl_concept_cons/year=2025/month=03/data.parquet",
        trade_date=_DAYS[1:3],
        con_code="sh600003",
        con_name="*ST测试",
    )
    return root, ts


def test_boundaries_and_risk_flags(inputs, monkeypatch):
    root, ts = inputs
    monkeypatch.setattr(board, "_records", lambda _: [])
    model = board.TurnoverBoard(root, [_DAYS[-1]], ts)
    result = model.estimate(_DAYS[-1])
    assert list(result) == ["SectorCode", "SectorName", "Symbol"]
    assert result.Symbol.tolist() == [
        "000002.SZ",
        "600001.SH",
        "688001.SH",
        "920002.BJ",
    ]
    assert (
        result.groupby("SectorName").SectorCode.first().to_dict()
        == board.TURNOVER_BOARD
    )
    with pytest.raises(ValueError, match="Unrequested"):
        model.estimate(_DAYS[-2])


def test_apply_only_linked_prior_transitions_and_reuse_history(inputs, monkeypatch):
    root, ts = inputs
    calls = []

    def records(path):
        calls.append(path)
        return [
            _event("20250310", 20, 10),  # Target-day event.
            _event("20250307", 10.5, 20),
            _event("20250306", 10, 99, market=1),  # Different market.
            _event("20250306", 10, 99, category=1),
            _event("20250306", 11, 99),  # Incorrect preceding float.
            _event("20250306", 10, 0),
            _event("20250306", 10.005, 10.5),  # Snapshot precision.
            _event("20250305", 10, 99),  # Already in the snapshot.
        ]

    monkeypatch.setattr(board, "_records", records)
    path = root / "gbbq"
    model = board.TurnoverBoard(root, _DAYS[-2:], ts, gbbq_path=path)
    # The second transition is applicable only to the later window. Evaluate
    # in reverse order to guard against mutating the cached initial capital.
    assert "000002.SZ" not in set(model.estimate("20250310").Symbol)
    assert "000002.SZ" in set(model.estimate("20250307").Symbol)
    assert calls == [path]


def test_missing_capital_history_and_misdated_snapshot(inputs):
    root, ts = inputs
    model = board.TurnoverBoard(root, _DAYS[-2:], ts, gbbq_path=root / "missing")
    with pytest.raises(FileNotFoundError, match="capital history"):
        model.estimate(_DAYS[-1])
    _write(
        root / _HISTORY / "dt=20250307.parquet",
        Symbol=["000001.SZ"],
        HqDate="20250310",
        J_start="20200101",
        IsSTGP="0",
        ActiveCapital=100000,
    )
    with pytest.raises(ValueError, match="HqDate"):
        board.TurnoverBoard(root, _DAYS[-2:], ts).estimate(_DAYS[-1])
