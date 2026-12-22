"""Unit tests for the financial source adapters and cross-source comparison."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ashare_daily import eastmoney_fin, fin_compare, fin_schema  # noqa: E402
from ashare_daily import tdx_fin, tushare_fin  # noqa: E402

GPCW_DIR = Path(r"D:\softwore\tdx\vipdoc\cw")
TUSHARE_DIR = Path(r"D:\tushare-data")


def test_symbol_helpers_cover_three_exchanges() -> None:
    assert fin_schema.symbol_from_digits("600000") == "600000.SH"
    assert fin_schema.symbol_from_digits("688001") == "688001.SH"
    assert fin_schema.symbol_from_digits("000001") == "000001.SZ"
    assert fin_schema.symbol_from_digits("300750") == "300750.SZ"
    assert fin_schema.symbol_from_digits("920000") == "920000.BJ"
    assert fin_schema.normalize_symbol("sh600000") == "600000.SH"
    assert fin_schema.is_a_share("600519.SH")
    assert not fin_schema.is_a_share("900901.SH")


def test_tdx_mapping_covers_all_schema_columns() -> None:
    mapping = fin_schema.load_tdx_mapping()
    for dataset in fin_schema.FIN_DATASETS:
        cfg = mapping["datasets"][dataset]
        mapped = set(cfg["columns"])
        zero = set(cfg.get("zero_fill", []))
        numeric = set(fin_schema.numeric_columns(dataset))
        assert numeric <= (mapped | zero), f"unmapped columns in {dataset}"
        for spec in cfg["columns"].values():
            assert 0 <= int(spec["field"]) < 658
            assert float(spec["scale"]) > 0


def test_conform_frame_column_order_and_dtypes() -> None:
    raw = pd.DataFrame(
        {
            "Symbol": ["000001.SZ"],
            "m_timetag": ["20260930"],
            "m_anntime": ["20261024"],
            **{c: [1.0] for c in fin_schema.numeric_columns("capital")},
        }
    )
    out = fin_schema.to_schema_dtypes(raw, "capital")
    assert list(out.columns) == fin_schema.dataset_columns("capital")
    assert str(out["total_capital"].dtype) == "Int64"


@pytest.mark.skipif(
    not (GPCW_DIR / "gpcw20260930.zip").is_file(),
    reason="local TDX gpcw data not available",
)
def test_tdx_period_mapping_matches_official_samples() -> None:
    period, syms, matrix = tdx_fin.load_period_matrix(
        GPCW_DIR / "gpcw20260930.zip"
    )
    assert period == "20260930"
    # suffix inference must cover all three exchanges
    assert any(s.endswith(".SH") for s in syms)
    assert any(s.endswith(".SZ") for s in syms)
    assert any(s.endswith(".BJ") for s in syms)

    balance = tdx_fin.map_period_to_dataset(period, syms, matrix, "balance")
    row = balance[balance["Symbol"] == "000001.SZ"].iloc[0]
    assert row["cash_equivalents"] == pytest.approx(415960989696.0, rel=1e-9)
    assert row["tot_assets"] == pytest.approx(5952353861632.0, rel=1e-9)

    income = tdx_fin.map_period_to_dataset(period, syms, matrix, "income")
    row = income[income["Symbol"] == "000001.SZ"].iloc[0]
    assert row["revenue"] == pytest.approx(32483000320.0, rel=1e-7)

    per_share = tdx_fin.map_period_to_dataset(period, syms, matrix, "per_share")
    row = per_share[per_share["Symbol"] == "000001.SZ"].iloc[0]
    assert row["investing_cf_ttm"] == pytest.approx(-59288000000.0, rel=1e-4)

    holder = tdx_fin.map_period_to_dataset(period, syms, matrix, "holder_num")
    row = holder[holder["Symbol"] == "000001.SZ"].iloc[0]
    assert int(row["holder_num"]) == 406492


def test_tushare_income_single_quarter_conversion() -> None:
    raw = pd.DataFrame(
        {
            "ts_code": ["000001.SZ"] * 3,
            "ann_date": ["20260425", "20260815", "20261024"],
            "f_ann_date": ["20260425", "20260815", "20261024"],
            "end_date": ["20260331", "20260630", "20260930"],
            "report_type": ["1"] * 3,
            "revenue": [100.0, 230.0, 400.0],
            "operate_profit": [10.0, 25.0, 50.0],
            "n_income_attr_p": [8.0, 20.0, 45.0],
            "basic_eps": [0.1, 0.25, 0.5],
            "total_revenue": [110.0, 250.0, 430.0],
            "rd_exp": [2.0, 5.0, 9.0],
            "update_flag": [1, 1, 1],
        }
    )
    out = tushare_fin.normalize_tushare_statement("income", raw)
    # Q1 stays 100, Q2 becomes 130 (230-100), Q3 becomes 170 (400-230)
    assert out["revenue"].tolist() == pytest.approx([100.0, 130.0, 170.0])
    assert out["s_fa_eps_basic_q"].tolist() == pytest.approx([0.1, 0.15, 0.25])
    # research_expenses is cumulative in official QuantDB
    assert out["research_expenses"].tolist() == pytest.approx([2.0, 5.0, 9.0])
    assert str(out["m_timetag"].iloc[0]) == "20260331"


def test_eastmoney_single_quarter_conversion() -> None:
    raw = pd.DataFrame(
        {
            "Symbol": ["000001.SZ"] * 3,
            "m_timetag": ["20260331", "20260630", "20260930"],
            "m_anntime": ["20260425", "20260815", "20261024"],
            "OPERATE_INCOME": [100.0, 230.0, 400.0],
            "OPERATE_PROFIT": [10.0, 25.0, 50.0],
            "TOTAL_COMPRE_INCOME": [12.0, 28.0, 55.0],
            "UPDATE_DATE": ["2026-04-25", "2026-08-15", "2026-10-24"],
        }
    )
    sq = eastmoney_fin._to_single_quarter_em(
        raw, value_cols=["OPERATE_INCOME", "OPERATE_PROFIT"]
    )
    assert sq["OPERATE_INCOME"].tolist() == pytest.approx([100.0, 130.0, 170.0])
    assert sq["OPERATE_PROFIT"].tolist() == pytest.approx([10.0, 15.0, 25.0])
    # column not passed in value_cols remains untouched (cumulative)
    assert sq["TOTAL_COMPRE_INCOME"].tolist() == pytest.approx([12.0, 28.0, 55.0])


def test_compare_frames_reports_fidelity_and_coverage() -> None:
    ref = pd.DataFrame(
        {
            "Symbol": ["000001.SZ", "000001.SZ", "600000.SH"],
            "m_timetag": ["20260331", "20260630", "20260331"],
            "m_anntime": ["20260425", "20260815", "20260430"],
            "revenue": [100.0, 200.0, 300.0],
            "other": [1.0, 2.0, 3.0],
        }
    )
    src = ref.iloc[:2].copy()
    src.loc[src.index[1], "revenue"] = 999.0
    res = fin_compare.compare_frames(
        src, ref, "income", columns=["revenue", "other"]
    )
    assert res["matched_rows"] == 2
    assert res["missing_in_src"] == 1
    rev = res["columns"]["revenue"]
    assert rev["both_nonnull"] == 2
    assert rev["mismatch"] == 1
    assert rev["match_ratio"] == pytest.approx(0.5)
    assert rev["coverage"] == pytest.approx(2 / 3, rel=1e-4)


def test_merge_capital_prefers_tdx_on_report_dates() -> None:
    tdx = pd.DataFrame(
        {
            "Symbol": ["000001.SZ"],
            "m_timetag": ["20260630"],
            "m_anntime": ["20260815"],
            "total_capital": [19405918208],
            "circulating_capital": [19405684736],
            "restrict_circulating_capital": [233207],
            "circulating_b_shares": [0],
            "circulating_h_shares": [0],
            "free_float_shares": [8160565760],
        }
    )
    em = pd.DataFrame(
        {
            "Symbol": ["000001.SZ", "000001.SZ"],
            "m_timetag": ["20260630", "20260918"],
            "m_anntime": ["20260815", "20260917"],
            "total_capital": [1, 2],
            "circulating_capital": [1, 2],
            "restrict_circulating_capital": [0, 0],
            "circulating_b_shares": [0, 0],
            "circulating_h_shares": [0, 0],
            "free_float_shares": [1, 2],
        }
    )
    out = eastmoney_fin.merge_capital_sources(tdx, em)
    assert len(out) == 2
    row = out[out["m_timetag"] == "20260630"].iloc[0]
    assert int(row["total_capital"]) == 19405918208
    assert "20260918" in set(out["m_timetag"])


@pytest.mark.skipif(
    not (TUSHARE_DIR / "trade_cal" / "trade_cal.parquet").is_file(),
    reason="local Tushare cache not available",
)
def test_tushare_trade_calendar_shape() -> None:
    cal = tushare_fin.load_trade_calendar(TUSHARE_DIR)
    assert len(cal) == 2672
    assert cal["TradingDate"].iloc[0] == "20160104"
    assert cal["TradingDate"].iloc[-1] == "20261231"
    assert (cal["IsTradingDay"] == 1).all()
