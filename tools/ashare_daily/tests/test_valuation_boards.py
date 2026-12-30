"""Synthetic as-of regressions for the TDX weekly and daily valuation boards."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ashare_daily import valuation_boards as boards  # noqa: E402

_DAYS = ["20250113", "20250114"]
_PRIOR = "20250110"
_STAMP = "20250106"
_HISTORY = "2_base_sector/instrument_detail/history"
_NAMES = ["000001.SZ", "000002.SZ", "600001.SH", "600002.SH", "920001.BJ"]
_IPO = "920002.BJ"


def _write(path, **columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns).to_parquet(path, index=False)


def _event(old, new, before=1):
    return SimpleNamespace(
        peigujia_qianzongguben=old,
        peigu_houzongguben=new,
        hongli_panqianliutong=before,
        songgu_qianzongguben=1,
    )


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(boards, "_SIZE", 1)
    monkeypatch.setattr(boards, "_changes", lambda *_: [])
    cal = pd.bdate_range("20250103", "20250114").strftime("%Y%m%d")
    _write(
        tmp_path / "2_base_sector/trading_calendar/trading_days.parquet",
        TradingDate=cal,
        IsTradingDay=1,
    )
    _write(
        tmp_path / _HISTORY / f"dt={_STAMP}.parquet",
        Symbol=_NAMES,
        HqDate=_STAMP,
        J_zgb=10000,
        IsSTGP=["0", "0", "0", "1", "0"],
        StaticPE_TTM=[10, 10, 18, 100, 16],
        PB_MRQ=[2, 3, 4, 99, 6],
    )
    _write(tmp_path / _HISTORY / "dt=20250114.parquet", invalid=[1])
    for day, prices in [
        ("20250103", [10, 10, 10, 10, 10]),
        (_STAMP, [10, 10, 10, 10, 20]),
        (_PRIOR, [10, 10, 10, 10, 10]),
        (_DAYS[0], [15, 15, 5, 10, 20]),
    ]:
        _write(
            tmp_path / f"1_kline_data/daily_unadjusted/dt={day}/data.parquet",
            symbol=[*_NAMES, _IPO],
            time=pd.Timestamp(day),
            close=[*prices, 10],
        )
    _write(
        tmp_path / "5_technical_derived/valuation/dt=20250103/data.parquet",
        symbol=_NAMES,
        pe_ttm=[10.001, 9.999, 18, 100, 200],
    )
    _write(
        tmp_path / f"5_technical_derived/valuation/dt={_STAMP}/data.parquet",
        symbol=_NAMES,
        pb=[2, 3, 4, 99, 6],
    )
    _write(
        tmp_path / "kpl_concept_cons/year=2025/month=01/data.parquet",
        trade_date=[_PRIOR, _DAYS[0]],
        con_code="sz000001",
        con_name="普通股票",
    )
    return {
        "root": tmp_path,
        "days": _DAYS,
        "tdx_root": tmp_path,
        "tushare": tmp_path,
        "announcements": tmp_path / "announcements.parquet",
    }


def _members(model, day):
    frame = model.estimate(day)
    assert list(frame) == ["SectorCode", "SectorName", "Symbol"]
    assert not frame.duplicated(["SectorCode", "Symbol"]).any()
    assert (
        frame.groupby("SectorName").SectorCode.first().to_dict()
        == boards.VALUATION_BOARDS
    )
    return frame.set_index("SectorName").Symbol.to_dict()


def test_previous_session_pe_and_weekly_pb(inputs):
    # A sub-cent distinction resolves the low P/E tie. The distant 200
    # multiple must not override the quoted 16. Snapshot ST is excluded.
    model = boards.ValuationBoards(**inputs)
    first = _members(model, _DAYS[0])
    assert first == {
        "高市盈率": "600001.SH",
        "低市盈率": "000002.SZ",
        "高市净率": "600001.SH",
        "低市净率": "000001.SZ",
    }
    later = _members(model, _DAYS[1])
    assert later == {**first, "高市盈率": "920001.BJ", "低市盈率": "600001.SH"}


def test_share_changes_match_total_capital_and_cutoff(inputs, monkeypatch):
    changes = [
        ("20250107", "600001.SH", _event(2, 0.1)),  # incompatible starting capital
        ("20250110", "920001.BJ", _event(1, 2)),
        ("20250113", "920001.BJ", _event(2, 0.25)),
    ]
    monkeypatch.setattr(boards, "_changes", lambda *_: changes)
    model = boards.ValuationBoards(**inputs)
    later = _members(model, _DAYS[1])
    earlier = _members(model, _DAYS[0])
    assert later["低市盈率"] == "920001.BJ"
    assert earlier["高市盈率"] == "920001.BJ"
    assert earlier["低市盈率"] == "000002.SZ"
    assert earlier["高市净率"] == later["高市净率"] == "920001.BJ"


def test_ipo_requires_disclosure_and_waits_for_the_next_pb_week(inputs, monkeypatch):
    event = ("20250107", _IPO, _event(0, 1, before=0))
    monkeypatch.setattr(boards, "_changes", lambda *_: [event])
    archive = inputs["tdx_root"] / "vipdoc/cw/gpcw20241231.zip"
    archive.parent.mkdir(parents=True)
    archive.touch()
    _write(
        inputs["announcements"],
        Symbol=["bj920002"],
        m_timetag="20241231",
        m_anntime="20250113",
    )
    matrix = np.ones((1, 658))
    matrix[0, 95] = 1000
    monkeypatch.setattr(
        boards, "load_period_matrix", lambda *_: ("20241231", [_IPO], matrix)
    )
    model = boards.ValuationBoards(**inputs)
    assert _members(model, _DAYS[1])["高市盈率"] == _IPO
    assert _members(model, _DAYS[0])["高市盈率"] != _IPO
    assert model.missing_reports[(_PRIOR, "pe_ttm")] == (_IPO,)
    assert model.missing_reports[(_PRIOR, "pb")] == ()
    assert _members(model, _DAYS[1])["高市净率"] != _IPO


def test_missing_snapshot_and_unknown_session(inputs):
    with pytest.raises(ValueError, match="Unknown trading session"):
        boards.ValuationBoards(**{**inputs, "days": ["20250112"]})
    model = boards.ValuationBoards(**inputs)
    with pytest.raises(ValueError, match="Unrequested"):
        model.estimate("20250115")
    with pytest.raises(ValueError, match="No dated instrument"):
        model._snapshot("20250103")
