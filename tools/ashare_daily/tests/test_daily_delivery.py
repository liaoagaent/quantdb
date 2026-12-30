"""Isolation, point-in-time input and false-success checks for daily updates."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

TOOL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOL_DIR))
sys.path.insert(0, str(TOOL_DIR.parent))

import build_daily  # noqa: E402
import run_daily  # noqa: E402
from ashare_daily import derive, etf_adjust, reference_update as ru  # noqa: E402
from ashare_daily.common import partition_path  # noqa: E402
from ashare_daily.fin_schema import FIN_REL_DIRS, to_schema_dtypes  # noqa: E402
from check_daily import check  # noqa: E402
from tdx_reader import DAY_DTYPE, is_stock_day_code, quantdb_amount  # noqa: E402


def _write(path, frame):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


def test_stock_universe_and_amount():
    assert not is_stock_day_code("sh", "000001")
    assert is_stock_day_code("sz", "000001")
    assert is_stock_day_code("sh", "688001")
    assert is_stock_day_code("bj", "920001")
    assert quantdb_amount(968212352.0) == 96821.23


def test_existing_mixed_bars_repaired_only_for_a_complete_local_copy(tmp_path):
    day = "20261228"
    path = partition_path(tmp_path, "1_kline_data/daily_unadjusted", day)
    old = pd.DataFrame({"symbol": ["000001.SZ", "000001.SH"]})
    _write(path, old)
    with pytest.raises(ValueError, match="unmarked"):
        ru.update_daily_unadjusted(tmp_path, day, tdx_root=tmp_path)
    (path.parent / ".tdxlocal").touch()
    with pytest.raises(ValueError, match="cannot rebuild"):
        ru.update_daily_unadjusted(tmp_path, day, tdx_root=tmp_path)
    assert pd.read_parquet(path).equals(old)
    bars = np.zeros(1, dtype=DAY_DTYPE)
    bars["date"] = int(day)
    for market in ("sh", "sz"):
        folder = tmp_path / "vipdoc" / market / "lday"
        folder.mkdir(parents=True)
        (folder / f"{market}000001.day").write_bytes(bars.tobytes())
    ru.update_daily_unadjusted(tmp_path, day, tdx_root=tmp_path)
    assert pd.read_parquet(path).symbol.tolist() == ["000001.SZ"]


def test_inactive_and_unpublished_holders_do_not_block_later_filings(
    tmp_path, monkeypatch
):
    syms = ["000001.SZ", "000002.SZ", "000003.SZ"]
    day = "20261228"
    _write(
        partition_path(tmp_path, "1_kline_data/daily_unadjusted", day),
        pd.DataFrame({"symbol": syms[:2]}),
    )
    rows = pd.DataFrame(
        {
            "Symbol": syms,
            "m_timetag": "20260930",
            "m_anntime": "20261031",
            "holder_num": [0, 30, 12],
        }
    )
    monkeypatch.setattr(ru, "list_gpcw_files", lambda *a, **k: [("20260930", None)])
    monkeypatch.setattr(ru, "load_tdx_dataset", lambda *a, **k: (rows.copy(), {}))
    r = ru.update_financial_datasets(
        tmp_path, datasets=["holder_num"], trade_date=day, source="tdx"
    )["holder_num"]
    assert r["outside_universe"] == 1
    assert r["invalid_holder_rows"] == 1
    assert r["symbols_sample"] == ["000002.SZ"]
    rows.loc[0, "holder_num"] = 15
    r = ru.update_financial_datasets(
        tmp_path, datasets=["holder_num"], trade_date=day, source="tdx"
    )["holder_num"]
    assert r["symbols_sample"] == ["000001.SZ"]


def test_cached_etf_bars_include_resumed_funds_but_no_future_listings(tmp_path):
    class CachedFeed:
        offline = True

        def fund_basic(self, *, refresh):
            assert not refresh
            return pd.DataFrame(
                {
                    "ts_code": ["159653.SZ", "510300.SH", "158077.SZ", "150001.SZ"],
                    "name": ["AETF", "BETF", "CETF", "其他基金"],
                    "status": "L",
                    "list_date": ["20200101", "20180101", "20261229", "20260201"],
                }
            )

        def fund_daily(self, trade_date, *, refresh):
            assert not refresh
            return pd.DataFrame(
                {
                    "ts_code": self.fund_basic(refresh=False).ts_code,
                    "trade_date": trade_date,
                    "open": 1.0,
                    "high": 1.0,
                    "low": 1.0,
                    "close": 1.0,
                    "vol": 313057.69,
                    "amount": 12345.6,
                }
            )

    _write(
        partition_path(tmp_path, ru.ETF_KLINE_REL, "20261225"),
        pd.DataFrame({"symbol": ["510300.SH"]}),
    )
    result = ru.update_etf_kline(
        tmp_path, "20261228", tdx_root=tmp_path, client=CachedFeed()
    )
    frame = pd.read_parquet(result["out"])
    assert list(frame.symbol) == ["159653.SZ", "510300.SH"]
    assert frame.volume.eq(31305768.0).all()


def test_stale_concept_data_never_replaces_baseline(tmp_path, monkeypatch):
    path = tmp_path / ru.SECTOR_REL_DIR / "sector_members.parquet"
    old = pd.DataFrame(
        {
            "SectorCode": ["A"],
            "SectorName": ["板块"],
            "SectorType": ["概念板块"],
            "Symbol": ["000001.SZ"],
        }
    )
    _write(path, old)
    monkeypatch.setattr(
        ru, "build_sector_members", lambda **kw: old.assign(SectorCode="B")
    )
    result = ru.update_sector_concept(tmp_path, "20261228", tdx_root=tmp_path)
    assert result["concept_archive"]["status"] == "missing_source"
    assert not result["changed"] and pd.read_parquet(path).equals(old)


def test_ipo_in_adjusted_and_no_indices(tmp_path, monkeypatch):
    frame = pd.DataFrame(
        {
            "symbol": ["000001.SZ", "000001.SH", "600036.SH"],
            "time": pd.Timestamp("20261228"),
        }
    )
    for name in ["open", "high", "low", "close", "volume", "amount"]:
        frame[name] = 2.0
    _write(
        partition_path(tmp_path, "1_kline_data/daily_forward", "20261225"), frame[:1]
    )
    _write(partition_path(tmp_path, "1_kline_data/daily_unadjusted", "20261228"), frame)
    monkeypatch.setattr(ru, "_load_gbbq_dividend_cached", lambda *_: pd.DataFrame())
    fwd, bwd = derive.ensure_adjusted_daily(tmp_path, "20261228")
    assert list(fwd.symbol) == list(bwd.symbol) == ["000001.SZ", "600036.SH"]


def test_protect_existing_partition_and_provenance(tmp_path):
    path = partition_path(tmp_path, "6_ml_datasets/l1_factors", "20261225")
    _write(path, pd.DataFrame({"symbol": ["000001.SZ"]}))
    original = path.read_bytes()
    rep = build_daily.build_daily("20261225", root=tmp_path, datasets=["l1"])
    assert rep["datasets"]["l1_factors"]["skipped"]
    assert path.read_bytes() == original


def test_quarterly_late_filings_are_point_in_time(tmp_path, monkeypatch):
    ds = "balance"
    old = to_schema_dtypes(
        pd.DataFrame(
            {
                "Symbol": ["000001.SZ"],
                "m_timetag": ["20260930"],
                "m_anntime": ["20261009"],
            }
        ),
        ds,
    )
    _write(tmp_path / FIN_REL_DIRS[ds] / "000001.SZ.parquet", old)
    rows = pd.DataFrame(
        {
            "Symbol": ["000001.SZ", "000002.SZ", "000003.SZ", "000004.SZ"],
            "m_timetag": ["20260930"] * 4,
            "m_anntime": ["20261009", "20261017", "20261101", "20260930"],
            "cash_equivalents": [1, 2, 3, 4],
        }
    )
    monkeypatch.setattr(ru, "list_gpcw_files", lambda *a, **k: [("20260930", None)])
    monkeypatch.setattr(ru, "load_tdx_dataset", lambda *a, **k: (rows.copy(), {}))

    def run(day):
        result = ru.update_financial_datasets(
            tmp_path, datasets=[ds], trade_date=day, source="tdx"
        )
        return result[ds]["rows_added"]

    assert run("20261017") == 1
    assert run("20261017") == 0
    assert run("20261101") == 1
    assert not (tmp_path / FIN_REL_DIRS[ds] / "000004.SZ.parquet").exists()


def test_etf_event_price_units_and_no_future_date(tmp_path):
    bars = np.zeros(3, dtype=DAY_DTYPE)
    bars["date"] = [20261225, 20261228, 20261229]
    bars["c"] = [2000, 1900, 1850]
    file = tmp_path / "sh510300.day"
    file.write_bytes(bars.tobytes())
    frame = etf_adjust.build_etf_factor_frame(
        "510300.SH",
        etf_adjust._read_day_file(file),
        [{"date": "20261228", "category": 1, "interest": 1.0}],
        end_date="20261228",
        tushare_root=tmp_path,
    )
    assert len(frame) == 2
    assert frame.interest.iloc[-1] == 1.0
    assert frame.adj_factor.iloc[-1] == pytest.approx(2.0 / 1.9)


def test_etf_increment_uses_prior_close_and_seeds_new_listing(tmp_path, monkeypatch):
    sym = "510300.SH"
    ipo = "158077.SZ"
    base = tmp_path / FIN_REL_DIRS["etf_adjust_factors"]
    _write(
        base / f"{sym}.parquet",
        pd.DataFrame(
            {
                "Symbol": [sym],
                "time": [pd.Timestamp("20261225")],
                "type": ["0"],
                "adj_factor": [1.25],
            }
        ),
    )
    days = ["20261225", "20261228", "20261229"]
    _write(
        tmp_path / "2_base_sector/trading_calendar/trading_days.parquet",
        pd.DataFrame({"TradingDate": days, "IsTradingDay": [1] * 3}),
    )
    for day, close in zip(days, [3.0, 2.0, 1.7], strict=True):
        quotes = pd.DataFrame({"symbol": [sym], "close": [close]})
        if day == days[-1]:
            quotes.loc[1] = [ipo, 1.05]
        quotes["time"] = pd.Timestamp(day)
        _write(partition_path(tmp_path, ru.ETF_KLINE_REL, day), quotes)
    monkeypatch.setattr(
        ru,
        "_load_gbbq_etf_cached",
        lambda *_: {sym: [{"date": "20261229", "category": 1, "interest": 1.0}]},
    )
    monkeypatch.setattr(ru, "load_em_fund_events_batch", lambda *a, **kw: {})
    r = ru.update_etf_adjust_factors(tmp_path, days[-1], tdx_root=tmp_path)
    assert r["rows_added"] == 3
    data = pd.read_parquet(base / f"{sym}.parquet")
    assert data.adj_factor.iloc[-1] == pytest.approx(1.25 * 2 / 1.9)
    assert data.interest.iloc[-1] == 1.0
    assert pd.read_parquet(base / f"{ipo}.parquet").adj_factor.tolist() == [1]
    assert (
        ru.update_etf_adjust_factors(tmp_path, days[-1], tdx_root=tmp_path)[
            "rows_added"
        ]
        == 0
    )


def test_unavailable_inputs_reported_separately(tmp_path):
    rep = check("20261229", tmp_path, skip_l2=True)
    assert len(rep["datasets"]) == 26
    assert rep["counts"]["deferred"] == rep["counts"]["waiting_l2"] == 1
    assert rep["counts"]["pending"] == 1
    assert not rep["ok"]
    assert "raw_img_files" not in rep
    assert "skipped" in ru.update_factor_dictionary_partition(tmp_path, "20261229")
    with pytest.raises(ValueError, match="run report"):
        check("20261229", tmp_path, report={"date": "20261228"})


def test_nested_errors_and_missing_inputs_do_not_succeed():
    issues = run_daily.run_issues(
        {
            "reference_pre": {
                "datasets": {
                    "financial_panels": {"balance": {"error": "bad file"}},
                    "index_weights": {"skipped": ["000300.SH"]},
                    "etf_kline": {"skipped": "partition already exists"},
                    "sector_concept": {
                        "concept_archive": {"status": "source_date_mismatch"}
                    },
                }
            },
            "reference_post": {"datasets": {"etf_factors": {"formula_errors": 1}}},
            "margin_trading": {"available": False},
        }
    )
    assert set(issues) == {
        "index_weights",
        "balance",
        "sector_concept",
        "etf_factors",
        "margin_trading",
    }
