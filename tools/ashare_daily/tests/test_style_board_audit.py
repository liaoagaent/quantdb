"""Prevent style coverage, archive or reference defects from scoring as improvements."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import audit_style_boards as audit  # noqa: E402
import audit_concept_history as history  # noqa: E402


def styles():
    return pd.DataFrame(
        {
            "SectorCode": list(audit.STYLE_BOARDS.values()),
            "SectorName": list(audit.STYLE_BOARDS),
            "Symbol": ["000001.SZ", "000002.SZ", "600000.SH", "000001.SZ"],
        }
    )


def test_replace_whole_boards_only():
    rows = styles()
    extra = rows.iloc[[0]].assign(SectorCode="other")
    old = pd.concat([extra, rows.assign(Symbol="000003.SZ")], ignore_index=True)
    actual = audit.replace_styles(old, rows)
    pd.testing.assert_frame_equal(actual, pd.concat([extra, rows], ignore_index=True))
    assert old.iloc[-1].Symbol == "000003.SZ"
    for bad in [rows.iloc[1:], pd.concat([rows, rows.iloc[[1]]]), extra]:
        with pytest.raises(ValueError, match="Invalid style"):
            audit.replace_styles(old, bad)


def test_down_board_empty_and_locked_members_are_mutually_exclusive():
    locked, opened = audit.DOWN_BOARDS
    base = styles().iloc[:2].assign(SectorCode=[locked, opened])
    revised = audit.with_limit_down(base, {locked: {"000001.SZ"}, opened: set()})
    assert revised.SectorCode.tolist() == [locked]
    assert revised.Symbol.tolist() == ["000001.SZ"]
    with pytest.raises(ValueError, match="overlapping"):
        audit.with_limit_down(base, {locked: {"000001.SZ"}, opened: {"000001.SZ"}})
    with pytest.raises(ValueError, match="Missing"):
        audit.with_limit_down(base, {locked: {"000001.SZ"}})


def test_aggregate_screen_does_not_replace_exact_membership():
    rows = styles()
    archive = rows.copy()
    archive.at[0, "Symbol"] = "000004.SZ"
    stock = pd.DataFrame({"volume": 100, "amount": 5}, index=rows.Symbol.unique())
    changes = pd.DataFrame({1500: 1}, index=stock.index)
    bars = pd.DataFrame({"volume": 1, "amount": 50000}, index=rows.SectorCode)
    intra = pd.DataFrame({"code": rows.SectorCode, "time": 1500, "up": 1, "down": 0})
    stats = audit.verify_styles(rows, archive, stock, changes, bars, intra)
    assert stats.verified_totals.all()
    assert stats.missing.sum() == stats.extra.sum() == 1
    stats = audit.verify_styles(rows, None, stock, changes, bars, intra)
    assert "missing" not in stats and "extra" not in stats
    for cut, actual in [(None, intra.iloc[1:]), (rows.iloc[1:], intra)]:
        with pytest.raises(ValueError, match="Incomplete style"):
            audit.verify_styles(rows, cut, stock, changes, bars, actual)


def test_exact_pairing_counts_new_errors_and_one_ulp():
    ref = pd.DataFrame({"f": [1.0, 2.0, np.nan, 3.0]})
    before = pd.DataFrame({"f": [1.0, np.nan, np.nan, 4.0]})
    after = pd.DataFrame({"f": [np.nextafter(1.0, 2.0), 2.0, 0.0, 3.0]})
    s = audit.paired(before, after, ref).loc["f"]
    assert s.before == s.different == s.fixed == s.introduced == 2
    assert s.one_sided_null == 1
    with pytest.raises(ValueError, match="type"):
        audit.paired(before, after.astype("float32"), ref)
    with pytest.raises(ValueError, match="order"):
        audit.paired(before, after.iloc[::-1], ref)


def test_feed_clock_ignores_unchanged_boards_and_preserves_empty_previous():
    rows = styles()
    first = rows.SectorCode.iloc[0]
    stock = pd.DataFrame({"volume": 100, "amount": 5}, index=rows.Symbol.unique())
    changes = pd.DataFrame({935: -1, 1500: 1}, index=stock.index)
    bars = pd.DataFrame({"volume": 1, "amount": 50000}, index=rows.SectorCode)
    five = pd.DataFrame(
        {"code": [first, first], "time": [935, 1500], "up": [0, 1], "down": [1, 0]}
    )
    result = audit.compare_clocks(rows, rows.iloc[1:], stock, changes, bars, five)
    assert result.boards.tolist() == [1, 1]
    assert result.current_breadth_error.tolist() == [0, 0]
    assert result.previous_breadth_error.tolist() == [1, 1]
    assert result.current_daily.eq(1).all()
    assert result.previous_daily.eq(0).all()
    with pytest.raises(ValueError, match="changed boards"):
        audit.compare_clocks(rows, rows, stock, changes, bars, five)


def test_close_only_never_carries_previous_price(monkeypatch, tmp_path):
    def read(path, **_):
        if "trading_days" in str(path):
            return pd.DataFrame(
                {"TradingDate": ["20261214", "20261215"], "IsTradingDay": [1, 1]}
            )
        if "min5_kline" in str(path):
            return pd.DataFrame(
                {
                    "time": pd.to_datetime(["2026-12-15 14:55", "2026-12-15 15:00"]),
                    "symbol": ["000001.SZ", "000002.SZ"],
                    "close": [12.0, 13.0],
                }
            )
        return pd.DataFrame(
            {"symbol": ["000001.SZ", "000002.SZ"], "close": [10.0, 10.0]}
        )

    monkeypatch.setattr(pd, "read_parquet", read)
    with pytest.raises(ValueError, match="Incomplete"):
        history.load_bars(tmp_path, "20261215")
    _, change = history.load_bars(tmp_path, "20261215", close_only=True)
    assert list(change) == [1500]
    assert np.isnan(change.at["000001.SZ", 1500])
    assert change.at["000002.SZ", 1500] == 3
