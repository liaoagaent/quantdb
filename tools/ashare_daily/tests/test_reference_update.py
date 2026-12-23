"""Unit tests for low-frequency / external dataset self-update helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

TOOL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOL_DIR))

from ashare_daily import reference_update as ru  # noqa: E402
from ashare_daily.fin_schema import FIN_REL_DIRS  # noqa: E402


def test_merge_fin_rows_preserves_official_and_appends(tmp_path: Path) -> None:
    ds = "balance"
    base = tmp_path / FIN_REL_DIRS[ds]
    base.mkdir(parents=True)
    official = pd.DataFrame(
        {
            "Symbol": ["000001.SZ", "000001.SZ"],
            "m_timetag": ["20260630", "20260930"],
            "m_anntime": ["20260820", "20261024"],
            "cash_equivalents": [1.0, 2.0],
        }
    )
    from ashare_daily.fin_schema import to_schema_dtypes

    official = to_schema_dtypes(official, ds)
    ru.write_frame_atomic(official, base / "000001.SZ.parquet")
    new = pd.DataFrame(
        {
            "Symbol": ["000001.SZ", "000002.SZ"],
            "m_timetag": ["20260930", "20260930"],
            "m_anntime": ["20261024", "20261025"],
            "cash_equivalents": [999.0, 5.5],
        }
    )
    stats = ru.merge_fin_rows(new, ds, tmp_path, write=True)
    assert stats["rows_added"] == 1
    assert stats["symbols_with_new"] == 1
    merged = pd.read_parquet(base / "000001.SZ.parquet")
    assert merged["m_timetag"].tolist() == ["20260630", "20260930"]
    assert merged["cash_equivalents"].tolist() == [1.0, 2.0]
    new_file = pd.read_parquet(base / "000002.SZ.parquet")
    assert new_file["cash_equivalents"].tolist() == [5.5]
    # idempotent
    stats2 = ru.merge_fin_rows(new, ds, tmp_path, write=True)
    assert stats2["rows_added"] == 0


def test_merge_event_rows_preserves_official_duplicates(tmp_path: Path) -> None:
    ds = "dividend_factors"
    base = tmp_path / FIN_REL_DIRS[ds]
    base.mkdir(parents=True)
    official = pd.DataFrame(
        {
            "time": pd.to_datetime(["2026-09-24", "2026-09-24"]),
            "type": ["1", "1"],
            "interest": [2.49, 2.49],
            "allotPrice": [0.0, 0.0],
            "stockBonus": [0.0, -2.5],
            "allotment": [0.0, 0.0],
            "Symbol": ["000001.SZ", "000001.SZ"],
            "adj_factor": [1.65, np.nan],
        }
    )
    ru.write_frame_atomic(official, base / "000001.SZ.parquet")
    new = pd.DataFrame(
        {
            "time": pd.to_datetime(["2026-12-21"]),
            "type": ["1"],
            "interest": [1.0],
            "allotPrice": [0.0],
            "stockBonus": [0.0],
            "allotment": [0.0],
            "Symbol": ["000001.SZ"],
            "adj_factor": [1.67],
        }
    )
    stats = ru.merge_fin_rows(new, ds, tmp_path, write=True)
    assert stats["rows_added"] == 1
    merged = pd.read_parquet(base / "000001.SZ.parquet")
    assert len(merged) == 3
    assert (merged["time"].astype(str).str[:10] == "2026-09-24").sum() == 2


def test_trading_calendar_only_appends_future_dates(tmp_path: Path) -> None:
    path = (
        tmp_path
        / "2_base_sector"
        / "trading_calendar"
        / "trading_days.parquet"
    )
    path.parent.mkdir(parents=True)
    old = pd.DataFrame(
        {"TradingDate": ["20261230", "20261231"], "IsTradingDay": [1, 1]}
    )
    old.to_parquet(path, index=False)
    tushare_root = tmp_path / "ts"
    (tushare_root / "trade_cal").mkdir(parents=True)
    cal = pd.DataFrame(
        {
            "exchange": ["SSE"] * 4,
            "cal_date": ["20200102", "20261231", "20270104", "20270105"],
            "is_open": [1, 1, 1, 0],
        }
    )
    cal.to_parquet(tushare_root / "trade_cal" / "trade_cal.parquet", index=False)
    stats = ru.update_trading_calendar(
        tmp_path, tushare_root=tushare_root, online=False, write=True
    )
    assert stats["rows_before"] == 2
    assert stats["rows_added"] == 1
    out = pd.read_parquet(path)
    assert out["TradingDate"].tolist() == ["20261230", "20261231", "20270104"]


def test_daily_unadjusted_from_local_tdx_day(tmp_path: Path) -> None:
    sys.path.insert(0, str(TOOL_DIR.parent))
    from tdx_reader import DAY_DTYPE

    rec = np.zeros(1, dtype=DAY_DTYPE)
    rec["date"] = 20261222
    rec["o"] = 1000
    rec["h"] = 1100
    rec["l"] = 990
    rec["c"] = 1050
    rec["amt"] = 1000000.0
    rec["vol"] = 100000
    tdx = tmp_path / "tdx"
    folder = tdx / "vipdoc" / "sz" / "lday"
    folder.mkdir(parents=True)
    (folder / "sz000001.day").write_bytes(rec.tobytes())
    data_root = tmp_path / "quantdb"
    stats = ru.update_daily_unadjusted(
        data_root, "20261222", tdx_root=tdx, write=True
    )
    assert stats["rows"] == 1
    out = pd.read_parquet(
        data_root / "1_kline_data" / "daily_unadjusted" / "dt=20261222" / "data.parquet"
    )
    row = out.iloc[0]
    assert row["symbol"] == "000001.SZ"
    assert abs(float(row["close"]) - 10.5) < 1e-9
    assert abs(float(row["volume"]) - 100000.0) < 1e-9
    assert abs(float(row["amount"]) - 100.0) < 1e-9


def test_etf_day_conversion_and_etf_kline_update(tmp_path: Path) -> None:
    dtype = ru.ETF_DAY_DTYPE
    rec = np.zeros(1, dtype=dtype)
    rec["date"] = 20261221
    rec["open"] = 982
    rec["high"] = 990
    rec["low"] = 974
    rec["close"] = 987
    rec["amount"] = 1859116.4
    rec["volume"] = 18948
    tdx = tmp_path / "tdx"
    folder = tdx / "vipdoc" / "sz" / "lday"
    folder.mkdir(parents=True)
    (folder / "sz158000.day").write_bytes(rec.tobytes())
    data_root = tmp_path / "quantdb"
    prev = data_root / "4_bond_etf" / "etf_kline" / "dt=20261218"
    prev.mkdir(parents=True)
    pd.DataFrame({"symbol": ["158000.SZ"]}).to_parquet(prev / "data.parquet", index=False)
    adj = data_root / "3_financial_data" / "etf_adjust_factors"
    adj.mkdir(parents=True)
    (adj / "158000.SZ.parquet").write_bytes(b"")
    stats = ru.update_etf_kline(
        data_root, "20261221", tdx_root=tdx, online=False, write=True
    )
    assert stats["rows"] == 1
    out = pd.read_parquet(
        data_root / "4_bond_etf" / "etf_kline" / "dt=20261221" / "data.parquet"
    )
    row = out.iloc[0]
    assert abs(float(row["open"]) - 0.982) < 1e-9
    assert abs(float(row["close"]) - 0.987) < 1e-9
    assert abs(float(row["volume"]) - 1894800.0) < 1e-9
    assert abs(float(row["amount"]) - 185.91) < 1e-9
