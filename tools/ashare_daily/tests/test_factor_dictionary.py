"""Regression checks for the standalone V5 daily snapshot pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

TOOL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOL_DIR))
sys.path.insert(0, str(TOOL_DIR.parents[1]))

from ashare_daily import factor_dictionary as fd  # noqa: E402
from ashare_daily.legacy_income import _announced_values, announced_profit  # noqa: E402
from audit_factor_dictionary import audit, compare_column  # noqa: E402
from validate_factor_dictionary import validate  # noqa: E402


def test_legacy_earnings_preserve_tied_announcements_and_cutoff():
    reports = pd.DataFrame(
        {
            "symbol": ["000001.SZ"] * 6,
            "period": [
                "20241231",
                "20250331",
                "20250630",
                "20250930",
                "20251231",
                "20260331",
            ],
            "ann": [
                "20250301",
                "20250430",
                "20250801",
                "20251001",
                "20251001",
                "20260430",
            ],
            "profit": [1, 2, 3, 4, 5, 99],
        }
    )
    values = announced_profit(
        reports.iloc[::-1],
        np.array(["20250930", "20251001", "20260401"]),
        np.array(["000001.SZ", "000002.SZ"]),
    )
    np.testing.assert_equal(values[:, 0], [np.nan, 14, 14])
    assert np.isnan(values[:, 1]).all()


def test_legacy_announcement_order_before_and_after_rolling():
    # More than 16 rows exercise the unstable partition used for concurrent
    # announcements. The last capital report and the rolling sum use different
    # tie orders. A stable sort would yield 10 and 34 on the sixth day.
    reports = pd.DataFrame(
        {
            "symbol": "000001.SZ",
            "period": np.arange(18),
            "ann": list("abcdefffffgghhhhii"),
            "profit": np.arange(1, 19),
        }
    )
    dates = np.array(list("efi"))
    symbols = np.array(["000001.SZ"])
    capital = _announced_values(reports, dates, symbols, ("profit",))
    np.testing.assert_equal(capital[:, 0, 0], [5, 8, 18])
    earnings = announced_profit(reports, dates, symbols)
    np.testing.assert_equal(earnings[:, 0], [14, 25, 66])


def test_a003_volume_eligibility_preserves_open_pool_and_history(monkeypatch):
    monkeypatch.setattr(fd, "_G_RANK_DAYS", fd.ACTIVE_DAYS, raising=False)
    close = np.full((46, 3), np.nan)
    close[0, 0] = close[1, 1] = close[-1, 2] = 1.0
    volume = np.arange(138.0).reshape(46, 3)
    original = {"c": close, "o": close, "v": volume, "volume": volume}
    active = np.ones((1, 3), dtype=bool)
    ev = fd.FactorEvaluatorNP(original, universe_mask=active)
    monkeypatch.setattr(fd, "_G_EVAL", ev, raising=False)
    monkeypatch.setattr(fd, "_G_VARS", original, raising=False)
    monkeypatch.setattr(fd, "_G_CACHE_SIZE", 2, raising=False)

    def capture(evaluator, ast):
        np.testing.assert_equal(evaluator.universe_mask, active)
        np.testing.assert_equal(evaluator.vars["o"], close)
        assert np.isnan(evaluator.vars["v"][:, 0]).all()
        np.testing.assert_equal(evaluator.vars["volume"][:, 1:], volume[:, 1:])
        return volume

    monkeypatch.setattr(fd.FactorEvaluatorNP, "evaluate", capture)
    assert fd._worker_eval("feat_wq_a003")[2] is None
    assert np.isfinite(original["v"]).all()


def test_surge_masks_inactive_volume_before_if_but_keeps_z_axis(monkeypatch):
    volume = np.arange(60.0).reshape(20, 3)
    original = {"v": volume, "volume": volume}
    active = np.array([[False, True, True]])
    ev = fd.FactorEvaluatorNP(original, universe_mask=active)
    monkeypatch.setattr(fd, "_G_EVAL", ev, raising=False)
    monkeypatch.setattr(fd, "_G_VARS", original, raising=False)
    monkeypatch.setattr(fd, "_G_CACHE_SIZE", 2, raising=False)

    def capture(evaluator, ast):
        assert evaluator.universe_mask is None
        assert np.isnan(evaluator.vars["v"][:, 0]).all()
        np.testing.assert_equal(evaluator.vars["v"][:, 1:], volume[:, 1:])
        return volume

    monkeypatch.setattr(fd.FactorEvaluatorNP, "evaluate", capture)
    assert fd._worker_eval("feat_surge_volatility")[2] is None
    assert np.isfinite(original["v"]).all()


def test_dictionary_volume_smoothing_and_benchmark_variance():
    formulas = fd.COLUMN_FORMULA_OVERRIDES
    x = np.arange(1.0, 251.0)[:, None]
    ev = fd.FactorEvaluatorNP({"volume": x}, factor_dictionary=True)
    actual = ev.evaluate(formulas["JQ110_VOL_005"])
    assert actual[-1, 0] == x[-5:].mean() / (x.mean() + 1)
    assert "STD(bench_ret, 20) * STD(bench_ret, 20)" in formulas["f13_0534"]
    assert "MEAN(A, 20)" in formulas["Alpha101_039"]


def test_rank_open_scales_once_and_leaves_other_prices_alone():
    opening = pd.Series([17.757651989305042, 12.0, np.nan], index=["a", "b", "c"])
    close = pd.Series([17.833446845356956, 12.1, 17.0], index=opening.index)
    raw = pd.DataFrame({"open": 16.4, "close": 16.47}, index=opening.index)
    actual = fd._rank_open(opening, close, raw, ["a", "c"])
    np.testing.assert_equal(actual, [16.4 * (close.a / 16.47), 12.0, np.nan])
    assert actual[0] != opening.a


def test_dictionary_mass_does_not_shift_nonzero_denominators():
    low = np.zeros((40, 1))
    ev = fd.FactorEvaluatorNP({"low": low, "high": low + 0.125}, factor_dictionary=True)
    assert ev.evaluate("MASS(high, low, 9, 25)")[-1, 0] == 25.0


def test_audit_distinguishes_float_drift_and_one_sided_nulls():
    calc = pd.DataFrame({"x": [0.0, 1e-7, 1e-5, 0.005, np.nan, 1.0, np.nan]})
    ref = pd.DataFrame({"x": [0.0, 0.0, 0.0, 0.0, 2.0, np.nan, np.nan]})
    row = compare_column("20261207", "x", calc, ref, "formula")
    assert row["n"] == 4
    assert row["different"] == 3
    assert row["ge1e5"] == 2
    assert row["ge005"] == 1
    assert row["computed_na"] == row["official_na"] == row["both_na"] == 1
    assert row["max_abs"] == 0.005
    calc.loc[0, "x"] = np.inf
    with pytest.raises(ValueError, match="Infinite"):
        compare_column("20261207", "x", calc, ref, "formula")


def test_alpha191_159_zero_denominator_is_missing(monkeypatch):
    prev = np.full((30, 2), 10.0)
    low = prev - 1
    low[-6:, 0] = 10.0
    variables = {"l": low, "dc": prev, "c": prev + 1}
    ev = fd.FactorEvaluatorNP(variables, factor_dictionary=True)
    monkeypatch.setattr(fd, "_G_EVAL", ev, raising=False)
    monkeypatch.setattr(fd, "_G_LAST_IDX", 29, raising=False)
    monkeypatch.setattr(fd, "_G_T", 30, raising=False)
    monkeypatch.setattr(fd, "_G_VARS", variables, raising=False)
    monkeypatch.setattr(fd, "_G_CACHE_SIZE", 4, raising=False)
    _, values, error = fd._worker_eval("Alpha191_159")
    assert error is None
    assert np.isnan(values[0])
    assert np.isfinite(values[1])


def test_gtja_040_no_flat_or_down_volume_is_missing(monkeypatch):
    close = np.full((30, 3), np.nan)
    close[-3:] = [[np.nan, 30, 20], [20, 20, 20], [21, 21, 19]]
    volume = np.where(np.isfinite(close), 100.0, np.nan)
    volume[-1] = 150.0
    variables = {"c": close, "v": volume, "close": close, "volume": volume}
    ev = fd.FactorEvaluatorNP(variables, factor_dictionary=True)
    monkeypatch.setattr(fd, "_G_EVAL", ev, raising=False)
    monkeypatch.setattr(fd, "_G_LAST_IDX", 29, raising=False)
    monkeypatch.setattr(fd, "_G_T", 30, raising=False)
    monkeypatch.setattr(fd, "_G_VARS", variables, raising=False)
    monkeypatch.setattr(fd, "_G_CACHE_SIZE", 4, raising=False)
    _, values, error = fd._worker_eval("gtja_040")
    assert error is None
    np.testing.assert_allclose(values, [np.nan, 150.0, 0.0], equal_nan=True)


def test_calendar_selection_includes_boundary_and_first_day_listing():
    end = pd.Timestamp("2026-12-16")
    panel = {
        "dates": np.array(
            [
                (end - pd.Timedelta(days=i)).strftime("%Y%m%d")
                for i in (1301, 1300, 90, 0)
            ]
        ),
        "W_close": np.diag(np.arange(1.0, 5.0)),
    }
    panel["W_close"][panel["W_close"] == 0] = np.nan
    start, keep, close = fd._panel_selection(panel)
    assert start == 1
    assert keep.tolist() == [False, True, True, True]
    assert close.shape == (3, 3)
    assert fd._panel_selection(panel, 90)[1].tolist() == [False, False, True, True]


def test_ranked_correlation_and_mean_reproduce_pandas_state():
    rng = np.random.default_rng(35)
    v = rng.integers(1, 10000, size=(163, 32)).astype(float)
    c = rng.integers(100, 120, size=v.shape) / 10
    ev = fd.FactorEvaluatorNP(
        {"v": v, "c": c}, factor_dictionary=True, full_history=True
    )
    x = np.sign(pd.DataFrame(v).diff())
    corr = x.rolling(60, min_periods=31).corr(x.shift(1), ddof=1)
    expected = corr.rank(axis=1, pct=True)
    actual = ev.evaluate("R(CORR(SIGN(DELTA(v,1)),REF(SIGN(DELTA(v,1)),1),60))")
    np.testing.assert_array_equal(actual[59:], expected.to_numpy()[59:])
    np.testing.assert_array_equal(
        ev.evaluate("MEAN(c,20)"), pd.DataFrame(c).rolling(20, min_periods=11).mean()
    )


def test_dictionary_schema_does_not_require_latest_l2_partition():
    assert len(fd.base_columns()) == 231
    assert len(fd.extra_formula_columns()) == 340
    assert not set(fd.base_columns()).intersection(fd.extra_formula_columns())


def test_adjusted_ohlc_preserves_steps_missing_quotes_and_unanchored_tail():
    symbol = "000001.SZ"
    prices = {
        key: pd.DataFrame({symbol: np.array([10.0, 20.0, np.nan, 30.0, 40.0]) * scale})
        for key, scale in (("close", 1), ("high", 2), ("open", 1), ("low", 0.5))
    }
    anchor = np.nextafter(19.0, 20.0)
    history = pd.DataFrame({symbol: [8, anchor, 25, 0, np.nan]})
    fd._align_adjusted_prices(prices, history)
    expected = np.array([8, anchor, np.nan, 30, 40])
    np.testing.assert_array_equal(prices["close"][symbol], expected)
    for key, scale in (("high", 2), ("open", 1), ("low", 0.5)):
        np.testing.assert_allclose(prices[key][symbol], expected * scale)


def test_technical_cache_key_tracks_independent_partitions(tmp_path):
    dates = ["20261218", "20261221"]
    old, new = [
        fd.partition_path(tmp_path, fd.TECHNICAL_SOURCE, date) for date in dates
    ]
    for path in (old, new):
        path.parent.mkdir(parents=True)
        path.touch()
    _, both = fd._technical_history(tmp_path, dates)
    new.with_name("provenance.json").write_text(
        '{"source":"self_built_ashare_daily"}', encoding="utf-8"
    )
    paths, key = fd._technical_history(tmp_path, dates)
    assert paths == [old.as_posix()]
    assert key != both
    assert fd._technical_history(tmp_path, dates[:1]) == (paths, key)
    assert fd._technical_history(tmp_path, dates[1:])[0] == []


def test_suspension_correlation_uses_unpaired_rolling_std():
    rng = np.random.default_rng(19)
    volume = rng.integers(10000, 200000000, size=(14, 600)).astype(float)
    volume[-4:] = 0
    vwap = rng.random(volume.shape)
    vwap[-4:] = np.nan
    ev = fd.FactorEvaluatorNP(
        {"v": volume, "vwap": vwap}, factor_dictionary=True, full_history=True
    )
    std = pd.DataFrame(volume).rolling(4, min_periods=3).std().iloc[-1]
    actual = ev.evaluate("CORR(vwap,v,4)")[-1]
    np.testing.assert_array_equal(actual, np.where(std == 0, 0.0, np.nan))


def test_rank_formulas_keep_history_and_separate_eligibility(monkeypatch):
    rng = np.random.default_rng(17)
    v = rng.random((100, 4))
    v[-80:, :3] = np.nan
    symbols = ["600001.SH", "000001.SZ", "920100.BJ", "920101.BJ"]
    variables = {"v": v, "h": v, "l": v, "c": v, "vwap": v}
    dates = pd.bdate_range(end="2026-12-18", periods=100).strftime("%Y%m%d")
    monkeypatch.setattr(
        fd, "load_base_variables", lambda *a, **kw: (variables, dates, symbols)
    )
    seen = []

    def capture(ev, ast):
        assert ev.full_history
        prices = np.isfinite(ev.vars["h"][0]) & ev.universe_mask[0]
        volumes = np.isfinite(ev.vars["v"][0]) & ev.universe_mask[0]
        seen.append((prices.tolist(), volumes.tolist()))
        return v

    monkeypatch.setattr(fd.FactorEvaluatorNP, "evaluate", capture)
    for key in (
        "_G_EVAL",
        "_G_VARS",
        "_G_SYMBOLS",
        "_G_LAST_IDX",
        "_G_T",
        "_G_CACHE_SIZE",
        "_G_RANK_DAYS",
    ):
        monkeypatch.setattr(fd, key, None, raising=False)
    fd._worker_init("unused", 8, fd.HISTORY_DAYS)
    names = (
        "Alpha191_179",
        "feat_wq_a015",
        "feat_wq_a044",
        "feat_wq_a029",
        "feat_wq_a045",
    )
    for name in names:
        assert fd._worker_eval(name)[2] is None
    active = [True, True, True, True]
    assert seen == [(active, active)] * len(names)
    seen.clear()
    fd._worker_init("unused", 8, fd.HISTORY_DAYS, legacy_active_mask=True)
    for name in names:
        assert fd._worker_eval(name)[2] is None
    quoted = [False, False, False, True]
    historical_volumes = [True, True, False, True]
    assert seen == [(quoted, historical_volumes)] * 3 + [(quoted, quoted)] * 2
    assert np.isfinite(v[0]).all()


def test_legacy_mask_requires_full_axis():
    with pytest.raises(ValueError, match="full historical universe"):
        fd.evaluate_extra_columns(
            "unused", universe_days=fd.ACTIVE_DAYS, legacy_active_mask=True
        )


def test_scale_inactive_columns_do_not_change_rounding():
    rng = np.random.default_rng(42)
    values = rng.random((20, 103))
    active = np.arange(values.shape[1]) % 3 != 0
    ev = fd.FactorEvaluatorNP(
        {"c": values}, factor_dictionary=True, universe_mask=active[None, :]
    )
    result = ev.evaluate("SCALE(c)")
    compact = np.ascontiguousarray(values[:, active])
    expected = compact / compact.sum(axis=1, keepdims=True)
    np.testing.assert_array_equal(result[:, active], expected)
    assert np.isnan(result[:, ~active]).all()


def _sources(root: Path, date: str):
    for rel in fd.PANEL_SOURCES:
        path = fd.partition_path(root, rel, date)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    base = dict.fromkeys(fd.base_columns(), [1.0])
    base.update(symbol=["000001.SZ"], date=[pd.Timestamp(date)])
    pd.DataFrame(base).to_parquet(path, index=False)


def test_audit_uses_snapshot_precision_and_rejects_self_built(tmp_path, monkeypatch):
    date = "20261207"
    _sources(tmp_path, date)
    panel = tmp_path / "inputs.npz"
    np.savez(
        panel,
        dates=[date],
        **{"B_000905.SH_open": [1], "B_000905.SH_close": [2]},
    )
    target = fd.partition_path(tmp_path, fd.SCHEMA_KEY, date)
    target.parent.mkdir(parents=True)
    fields = dict.fromkeys(fd._fd_columns(), [1.0])
    fields.update(symbol=["000001.SZ"], date=[pd.Timestamp(date)])
    ref = pd.DataFrame(fields)
    ref.to_parquet(target, index=False)
    results = dict.fromkeys(fd.extra_formula_columns(), np.array([1.0 + 1e-9]))
    monkeypatch.setattr(
        fd,
        "evaluate_extra_columns",
        lambda *a, **kw: (results, {}, ["000001.SZ"]),
    )
    records = audit(date, panel, 90, 1, tmp_path)
    assert len(records) == 569
    assert all(row["different"] == 0 for row in records)
    ref.attrs["source"] = "self_built_ashare_daily"
    ref.to_parquet(target, index=False)
    with pytest.raises(ValueError, match="Invalid reference"):
        audit(date, panel, 90, 1, tmp_path)


def test_missing_history_cannot_use_cache(tmp_path, monkeypatch):
    date = "20261221"
    monkeypatch.setenv("QM_FIN_CACHE_DIR", str(tmp_path / "cache"))
    _sources(tmp_path, date)
    old = fd.partition_path(tmp_path, "1_kline_data/daily_unadjusted", "20261218")
    old.parent.mkdir(parents=True)
    old.touch()
    cache = fd._panel_cache_path(date, 900, tmp_path)
    assert cache != fd._panel_cache_path(date, 900, tmp_path / "other")
    cache.parent.mkdir(parents=True)
    np.savez(cache, dates=[date])
    with pytest.raises(FileNotFoundError, match="20261218"):
        fd.load_panel(date, data_root=tmp_path)


def test_failed_formula_preserves_existing_shadow(tmp_path, monkeypatch):
    date = "20261221"
    _sources(tmp_path, date)
    panel = tmp_path / "panel.npz"
    np.savez(panel, **{"B_000905.SH_open": [1], "B_000905.SH_close": [2]})
    monkeypatch.setattr(fd, "load_panel", lambda *a, **kw: panel)
    monkeypatch.setattr(
        fd,
        "evaluate_extra_columns",
        lambda *a, **kw: ({}, {"bad": "missing formula"}, ["000001.SZ"]),
    )
    out = tmp_path / "shadow"
    target = fd.partition_path(out, "factor_dictionary", date)
    target.parent.mkdir(parents=True)
    target.write_bytes(b"keep")
    with pytest.raises(RuntimeError, match="missing formula"):
        fd.build_factor_dictionary_snapshot(date, data_root=tmp_path, out_root=out)
    assert target.read_bytes() == b"keep"


def test_incremental_run_reports_pending_and_skips_existing(tmp_path, monkeypatch):
    _sources(tmp_path, "20261221")
    _sources(tmp_path, "20261222")
    out = tmp_path / "shadow"
    existing = fd.partition_path(out, "factor_dictionary", "20261221")
    existing.parent.mkdir(parents=True)
    existing.touch()
    raw = fd.partition_path(tmp_path, "1_kline_data/daily_unadjusted", "20261223")
    raw.parent.mkdir(parents=True)
    raw.touch()
    monkeypatch.setattr(fd, "build_factor_dictionary_snapshot", lambda date, **kw: date)
    report = fd.update_missing_snapshots("2026-12-21", data_root=tmp_path, out_root=out)
    assert report["built"] == ["20261222"]
    assert report["existing"] == ["20261221"]
    assert "6_ml_datasets/l1_l2_factors" in report["pending"]["20261223"]


def test_official_partition_is_protected_and_cannot_validate_itself(tmp_path):
    target = fd.partition_path(tmp_path, fd.SCHEMA_KEY, "20261218")
    target.parent.mkdir(parents=True)
    frame = pd.DataFrame({"symbol": ["000001.SZ"], "date": [pd.Timestamp("20261218")]})
    frame.to_parquet(target, index=False)
    with pytest.raises(FileExistsError):
        fd.build_factor_dictionary_snapshot(
            "20261218", data_root=tmp_path, out_root=tmp_path / "6_ml_datasets"
        )
    with pytest.raises(ValueError, match="independent"):
        validate(target, target, target)
    shadow = tmp_path / "shadow.parquet"
    frame.attrs["source"] = "self_built_ashare_daily"
    frame.to_parquet(shadow, index=False)
    with pytest.raises(ValueError, match="independent"):
        validate(target, shadow, target)
