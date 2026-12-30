"""Small real parquet panels covering the weekly/daily hand-off."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS.parents[1]))

from ashare_daily import factor_dictionary as fd  # noqa: E402

PREVIOUS = "20261225"
TODAY = "20261228"


def _write(root, rel, date, frame):
    path = fd.partition_path(root, rel, date)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    return path


@pytest.fixture
def lake(tmp_path, monkeypatch):
    monkeypatch.setenv("QM_FIN_CACHE_DIR", str(tmp_path / "cache"))
    root = tmp_path / "isolated"
    for date in [PREVIOUS, TODAY]:
        bars = pd.DataFrame(
            {
                "symbol": ["000001.SZ", "000002.SZ"],
                "time": pd.Timestamp(date),
                "open": 10.0,
                "high": 10.0,
                "low": 10.0,
                "close": 10.0,
                "volume": 100.0,
                "amount": 0.1,
            }
        )
        for rel in fd.PANEL_SOURCES[:2]:
            _write(root, rel, date, bars)
        index = bars.iloc[:1].assign(symbol="000905.SH")
        _write(root, fd.PANEL_SOURCES[2], date, index)
        val = bars[["symbol", "time"]].assign(**dict.fromkeys(fd.VALUATION_FIELDS, 1.0))
        _write(root, fd.PANEL_SOURCES[3], date, val)
        # The TDX snapshot has a listing missing from the daily file, and
        # excludes a stock present in that file. Its order differs from the panel.
        base = dict.fromkeys(fd.base_columns(), 1.0)
        symbols = ["600001.SH", "000001.SZ"] if date == TODAY else ["000001.SZ"]
        base.update(symbol=symbols, date=pd.Timestamp(date), close=10.25)
        _write(root, fd.PANEL_SOURCES[-1], date, pd.DataFrame(base))
    return root


def test_cache_tracks_backdated_replacement_and_ignores_future(lake, monkeypatch):
    future = fd.partition_path(lake, fd.PANEL_SOURCES[0], "20261229")
    future.parent.mkdir(parents=True)
    future.write_bytes(b"unfinished future file")
    cache = fd.load_panel(TODAY, data_root=lake)
    with np.load(cache) as panel:
        assert panel["dates"].tolist() == [PREVIOUS, TODAY]
        assert panel["W_close"][0, 0] == 10.25
    with monkeypatch.context() as patch:
        patch.setattr(fd.duckdb, "connect", lambda: pytest.fail("expected cache hit"))
        assert fd.load_panel(TODAY, data_root=lake) == cache

    prev = fd.partition_path(lake, fd.PANEL_SOURCES[-1], PREVIOUS)
    timestamp = prev.stat().st_mtime_ns
    replacement = prev.with_suffix(".new")
    pd.read_parquet(prev).assign(close=10.75).to_parquet(replacement, index=False)
    os.utime(replacement, ns=(timestamp, timestamp))
    replacement.replace(prev)
    with np.load(fd.load_panel(TODAY, data_root=lake)) as panel:
        assert panel["W_close"][0, 0] == 10.75


def test_cache_tracks_minute_addition_and_removal(lake):
    cache = fd.load_panel(TODAY, data_root=lake)
    bars = pd.DataFrame(
        {
            "symbol": ["000001.SZ", "000003.SZ", "000905.SH"] + ["000004.SZ"] * 240,
            "time": pd.Timestamp("2026-12-25 09:31"),
            "open": 11.0,
            "high": 11.0,
            "low": 11.0,
            "close": 11.0,
            "volume": 0.0,
            "amount": 0.0,
        }
    )
    minute = _write(lake, fd.MINUTE_SOURCE, PREVIOUS, bars)
    old = cache.stat().st_mtime_ns - 1_000_000_000
    os.utime(minute, ns=(old, old))
    with np.load(fd.load_panel(TODAY, data_root=lake)) as panel:
        assert panel["symbols"].tolist() == [
            "000001.SZ",
            "000002.SZ",
            "000003.SZ",
            "600001.SH",
        ]
        np.testing.assert_equal(panel["W_close"][0], [10.25, 10, 11, np.nan])
    minute.unlink()
    with np.load(fd.load_panel(TODAY, data_root=lake)) as panel:
        assert "000003.SZ" not in panel["symbols"]


def test_daily_output_keeps_tdx_rows_and_joins_formulas_by_symbol(lake, monkeypatch):
    def formulas(path, **kwargs):
        with np.load(path) as panel:
            symbols = panel["symbols"].tolist()
            values = np.arange(len(symbols), dtype=np.float64)
        return dict.fromkeys(fd.extra_formula_columns(), values), {}, symbols

    monkeypatch.setattr(fd, "evaluate_extra_columns", formulas)
    result = fd.build_factor_dictionary_snapshot(
        TODAY, data_root=lake, out_root=lake / "6_ml_datasets"
    )
    out = pd.read_parquet(result["output"])
    assert out.shape == (2, 571)
    assert out.symbol.tolist() == ["000001.SZ", "600001.SH"]
    assert out.close.tolist() == [10.25, 10.25]
    assert out[fd.extra_formula_columns()[0]].tolist() == [0, 2]
