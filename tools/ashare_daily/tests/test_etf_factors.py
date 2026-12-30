"""ETF daily snapshot boundaries, numerical regressions and strict validation."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

TOOL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOL_DIR))
sys.path.insert(0, str(TOOL_DIR.parents[1]))

from ashare_daily import etf_factors as etf  # noqa: E402
from validate_etf_factors import validate  # noqa: E402


def test_long_decay_preserves_ties_before_time_rank():
    # Two different windows have equal weighted totals. A one-ULP difference
    # here would change the final rank by one sixth.
    ranks = [13, 1, 14, 11, 8, 7, 15, 6, 7, 17, 13, 9, 18, 12, 3, 15, 15, 15, 14, 9, 11]
    x = np.array(ranks, dtype=float)[:, None] / 19
    ev = etf._ETFFactorEvaluator({"x": x}, factor_dictionary=True, full_history=True)
    y = ev.evaluate("decay_linear(x,19.4169)")
    assert y[-2, 0] == y[-1, 0] == 0.6249307479224376
    assert ev.evaluate("ts_rank(decay_linear(x,19.4169),2.54415)")[-1, 0] == 0.5


def test_long_decay_uses_only_valid_weights():
    x = np.arange(1, 20, dtype=float)[:, None]
    x[:9] = np.nan
    value = etf._long_linear_decay(x, 19)[-1, 0]
    assert value == sum(i**2 for i in range(10, 20)) / sum(range(10, 20))
    x[9] = np.nan
    assert np.isnan(etf._long_linear_decay(x, 19)[-1, 0])


def test_constant_correlation_and_incomplete_pairs_are_distinct():
    x = np.array([[2, 1], [2, 3], [2, 4], [2, 5]], dtype="f")
    y = np.array([[1, np.nan], [2, np.nan], [3, 6], [4, 8]], dtype="f")
    ev = etf._ETFFactorEvaluator({"x": x, "y": y}, full_history=True)
    np.testing.assert_equal(ev.evaluate("corr(x,y,4)")[-1], [0, np.nan])
    assert ev.evaluate("delta(x,1)").dtype == np.float32
    np.testing.assert_equal(ev.evaluate("power(x,2)"), np.square(x))


def test_first_listing_and_prior_twenty_sessions(tmp_path):
    n = 40
    c = np.broadcast_to(np.arange(1, n + 1, dtype=float)[:, None], (n, 4)).copy()
    c[:-20, 1] = np.nan
    c[:-21, 2] = np.nan
    c[:-1, 3] = np.nan
    a = c * 1.00123
    p = tmp_path / "panel.npz"
    np.savez(
        p,
        dates=pd.date_range("2016-01-04", periods=n, freq="45D")
        .strftime("%Y%m%d")
        .to_numpy(str),
        symbols=np.array(["510050.SH", "510300.SH", "510500.SH", "510880.SH"]),
        target_symbols=np.array(["510050.SH", "510300.SH", "510500.SH", "510880.SH"]),
        W_close=c,
        W_open=c,
        W_high=c + 0.1,
        W_low=c - 0.1,
        W_amount=a,
        W_volume=c * np.array([1, 2, 3, 4]),
        W_adj=np.ones_like(c),
        **{
            f"B_{k}_{col}": c[:, 0] for k in etf.BENCHMARKS for col in ("open", "close")
        },
    )
    with np.errstate(all="ignore"):
        vd, dates, _, _ = etf.load_etf_variables(p)
        assert len(dates) == n
        native = etf._formula_engine_inputs(vd, p)
        out = etf._direct_columns(vd, dates, native=native)
    assert native["adv10"].dtype == np.float64
    assert native["adv10"][-1, 0] == a[-10:, 0].astype("f").astype(float).mean()
    assert np.isnan(out["pos_high_days_20"][1])
    assert out["pos_high_days_20"][2] == 11
    assert np.isnan(out["tech_rsi_6"]).all()
    assert out["feat_log_vol"][-1] == 1.0


def test_explicit_source_and_cache_isolation(tmp_path):
    other = tmp_path / "other"
    assert etf._default_adj_root(other) == other / "3_financial_data/etf_adjust_factors"
    assert etf.DEFAULT_LOOKBACK == 0
    key = etf._panel_cache_path("20261225", 0, tmp_path, tmp_path)
    assert key != etf._panel_cache_path("20261225", 0, other, tmp_path)
    assert key != etf._panel_cache_path("20261225", 0, tmp_path, other)


def test_adjustment_requires_current_data_for_existing_symbols(tmp_path):
    dates = pd.DatetimeIndex(["2026-12-24", "2026-12-25"])
    cols = pd.Index(["510050.SH", "510300.SH", "510500.SH"])
    adj = pd.DataFrame(
        {"Symbol": cols, "time": dates[[0, 1, 1]], "adj_factor": [1.1, 1.2, 1.0]}
    )
    adj.to_parquet(tmp_path / "adj.parquet", index=False)
    with etf.duckdb.connect() as con:
        with pytest.raises(ValueError, match="510050.SH"):
            etf._load_adj_matrix(con, tmp_path, dates, cols, set(cols))
        arr = etf._load_adj_matrix(con, tmp_path, dates, cols, set(cols[1:]))
        np.testing.assert_equal(arr[-1], [1.1, 1.2, 1.0])


def test_failed_formula_cannot_publish(tmp_path, monkeypatch):
    monkeypatch.setattr(etf, "load_etf_panel", lambda *a, **kw: tmp_path)
    monkeypatch.setattr(
        etf,
        "compute_etf_frame",
        lambda *a, **kw: (pd.DataFrame({"symbol": ["510050.SH"]}), {"x": "error"}, 278),
    )
    with pytest.raises(ValueError, match="incomplete ETF snapshot"):
        etf.build_etf_factor_snapshot("20261225", out_root=tmp_path)
    assert not list(tmp_path.rglob("*.parquet"))


def test_validator_counts_null_mismatches_and_sub_tolerance_differences(tmp_path):
    src, ref = tmp_path / "a.parquet", tmp_path / "b.parquet"
    data = pd.DataFrame({"symbol": ["510050.SH", "510300.SH"], "f": [1.0, np.nan]})
    data.to_parquet(ref)
    data.iloc[::-1].to_parquet(src)
    assert validate(src, ref)["strict_equal"]
    data["f"] = [1 + 1e-12, 0]
    data.to_parquet(src)
    result = validate(src, ref)
    assert not result["strict_equal"]
    assert result["feature_strict_equal"] == 0
    assert result["different_columns_on_overlap"] == {"f": 2}
    assert result["columns_stats"]["f"]["exact"] == 1
    assert result["columns_stats"]["f"]["nan_mismatch"] == 1
    data.iloc[:1].to_parquet(src)
    assert not validate(src, ref)["same_symbol_keys"]
    pd.concat([data, data]).to_parquet(src)
    with pytest.raises(ValueError, match="symbol keys"):
        validate(src, ref)
