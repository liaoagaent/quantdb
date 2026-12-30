"""Synthetic as-of inputs for the four TDX style board candidates."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ashare_daily.style_boards import STYLE_BOARDS, StyleBoards  # noqa: E402

_HISTORY = "2_base_sector/instrument_detail/history"
_KPL = "kpl_concept_cons/year=2025/month=01/data.parquet"
_TOP = "top_list/year=2025/month=01/data.parquet"


def write(path, **columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns).to_parquet(path, index=False)


@pytest.fixture
def source(tmp_path):
    root = tmp_path / "data"
    ts = tmp_path / "tushare"
    write(
        root / "2_base_sector/trading_calendar/trading_days.parquet",
        TradingDate=["20250102", "20250103", "20250104", "20250106"],
        IsTradingDay=[1, 1, 0, 1],
    )
    # Two ST exclusions and one Beijing name leave exactly 1,200 eligible.
    symbols = [f"{i:06}.SZ" for i in range(1, 1203)] + ["920001.BJ"]
    write(
        root / _HISTORY / "dt=20250102.parquet",
        Symbol=symbols,
        J_zgb=[*range(1, 1203), 1],
        ActiveCapital=[*range(1, 1202), 100, 1],
        IsSTGP=["0", "1", "1"] + ["0"] * 1200,
        PB_MRQ=["0.97", "0.98", "0.99"] + ["1.10"] * 1199 + ["0.97"],
    )
    # Neither a later snapshot nor the live file is a valid source.
    write(root / _HISTORY / "dt=20250106.parquet", invalid=[1])
    write(root / "2_base_sector/instrument_detail/instrument_list.parquet", invalid=[1])
    for day in ["20250102", "20250103"]:
        write(
            root / f"1_kline_data/daily_unadjusted/dt={day}/data.parquet",
            symbol=symbols,
            close=10.0,
        )
    write(
        root / "5_technical_derived/valuation/dt=20250103/data.parquet",
        symbol=symbols,
        total_capital=1.0,
    )
    write(
        ts / _KPL,
        trade_date=["20250103", "20250103", "20250106"],
        con_code=["sz000001", "000003.SZ", "000003.SZ"],
        con_name=["*ST甲", "丙", "ST丙"],
    )
    return StyleBoards(root, ts)


def test_prior_only_membership_and_h_disclosure(source):
    # The newest row lacks H shares. Earlier explicit H shares plus the
    # disclosed non-tradable portion move this stock into the smallest 400.
    write(
        source.root / "3_financial_data/capital/001202.SZ.parquet",
        m_timetag=["20241231", "20231231", "20250101", "20241230", "20250109"],
        m_anntime=["20250102", "20240401", "20250102", "20250106", "20250101"],
        circulating_h_shares=[50, 0, None, 0, 0],
        total_capital=1202,
        restrict_circulating_capital=0,
        circulating_capital=100,
    )
    result = source.estimate("20250106")
    assert result.columns.tolist() == ["SectorCode", "SectorName", "Symbol"]
    assert not result.duplicated(["SectorCode", "Symbol"]).any()
    assert result.groupby("SectorName").SectorCode.first().to_dict() == STYLE_BOARDS
    groups = result.groupby("SectorName").Symbol.agg(set)
    assert groups["微盘股"] == {f"{i:06}.SZ" for i in range(3, 402)} | {"001202.SZ"}
    assert groups["微小盘股"] == {f"{i:06}.SZ" for i in range(402, 1002)}
    assert groups["大盘股"] == {f"{i:06}.SZ" for i in range(1002, 1202)}
    # The P/B screen includes ST and Beijing stocks. The upper bound is strict.
    assert groups["破净资产"] == {"000001.SZ", "920001.BJ"}


@pytest.mark.parametrize("h,expected", [(None, 0), (0, 0), (55, 55)])
def test_no_residual_without_explicit_h_or_complete_capital(source, h, expected):
    write(
        source.root / "3_financial_data/capital/001202.SZ.parquet",
        m_timetag=["20241231"],
        m_anntime=["20250101"],
        circulating_h_shares=[h],
        total_capital=1202,
        restrict_circulating_capital=None if h else 0,
        circulating_capital=100,
    )
    assert source._foreign("001202.SZ", "20250102") == expected


@pytest.mark.parametrize(
    "equity,selected", [(10.24, True), (10.19, False), (11.0, False)]
)
def test_book_refinement_must_explain_rounded_snapshot(source, equity, selected):
    # With close 10 and total capital 1, the first two net book values
    # reproduce 0.98 but fall on opposite sides of the unrounded cutoff.
    write(
        source.root / "3_financial_data/balance/000002.SZ.parquet",
        m_timetag=["20241231", "20250101"],
        m_anntime=["20250102", "20250103"],
        tot_shrhldr_eqy_excl_min_int=[equity + 0.01, 10.25],
        other_equity_instruments=[0.01, 0.01],
    )
    members = source.estimate("20250106")
    under = members.loc[members.SectorCode.eq("880846.SH"), "Symbol"]
    assert ("000002.SZ" in set(under)) is selected


def test_calendar_and_missing_history_do_not_fall_forward(source):
    for day, error in [
        ("2025-01-06", "YYYYMMDD"),
        ("20250102", "No previous"),
        ("20250104", "Unknown trading"),
    ]:
        with pytest.raises(ValueError, match=error):
            source.estimate(day)
    (source.root / _HISTORY / "dt=20250102.parquet").unlink()
    with pytest.raises(ValueError, match="No dated instrument"):
        source.estimate("20250106")


def test_missing_previous_quote_does_not_use_an_older_bar(source):
    (source.root / "1_kline_data/daily_unadjusted/dt=20250103/data.parquet").unlink()
    with pytest.raises(FileNotFoundError, match="20250103"):
        source.estimate("20250106")


def test_top_list_can_add_but_not_clear_prior_risk_flags(source):
    _, stocks = source._snapshot("20250103")
    before = source._stock_flags("20250103", stocks)
    write(
        source.tushare / _TOP,
        trade_date=["20250103"] * 4 + ["20250106"],
        ts_code=["000001.SZ", "000002.SZ", "sz000003", "000003.SZ", "000004.SZ"],
        name=["甲", "乙", "*ST丙", "*ST丙", "ST丁"],
    )
    after = source._stock_flags("20250103", stocks)
    assert set(before.index[before]) == {"000001.SZ", "000002.SZ"}
    assert set(after.index[after]) == {"000001.SZ", "000002.SZ", "000003.SZ"}


def test_present_top_list_requires_usable_prior_names(source):
    path = source.tushare / _TOP
    write(
        path,
        trade_date=["20250103"] * 3,
        ts_code=["200001.SZ", "123100.SZ", "000003.SZ"],
        name=["ST甲B", "乙转债", "丙"],
    )
    assert len(source.estimate("20250106")) == 1202
    write(path, trade_date=["20250103"], ts_code=["200001.SZ"], name=["ST甲B"])
    with pytest.raises(ValueError, match="No matching ST"):
        source.estimate("20250106")
    write(path, trade_date=["20250106"], ts_code=["000001.SZ"], name=["甲"])
    with pytest.raises(ValueError, match="top_list.*20250103"):
        source.estimate("20250106")
    write(path, trade_date=["20250103"], ts_code=["000001.SZ"], name=[" "])
    with pytest.raises(ValueError, match="Invalid ST names.*top_list"):
        source.estimate("20250106")


def test_snapshot_cannot_be_dated_after_its_partition(source):
    path = source.root / _HISTORY / "dt=20250102.parquet"
    stocks = pd.read_parquet(path)
    stocks["HqDate"] = "20250106"
    stocks.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="HqDate"):
        source.estimate("20250106")


def test_st_feed_absent_malformed_or_conflicting(source):
    path = source.tushare / _KPL
    path.unlink()
    with pytest.raises(FileNotFoundError, match="kpl_concept_cons"):
        source.estimate("20250106")
    write(path, trade_date=["20250106"], con_code=["000001.SZ"], con_name=["甲"])
    with pytest.raises(ValueError, match="20250103"):
        source.estimate("20250106")
    write(path, trade_date=["20250103"], con_code=["000001.SZ"])
    with pytest.raises(ValueError, match="con_name"):
        source.estimate("20250106")
    write(path, trade_date=["20250103"], con_code=["bad"], con_name=["甲"])
    with pytest.raises(ValueError, match="Invalid A-share"):
        source.estimate("20250106")
    write(path, trade_date=["20250103"], con_code=["000001.SZ"], con_name=[123])
    with pytest.raises(ValueError, match="Invalid ST names"):
        source.estimate("20250106")
    write(
        path,
        trade_date=["20250103"] * 2,
        con_code=["000001.SZ", "sz000001"],
        con_name=["甲", "ST甲"],
    )
    with pytest.raises(ValueError, match="Conflicting ST"):
        source.estimate("20250106")
