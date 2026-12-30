"""Raw board clues must be kept separate from exact reference verification."""

import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import audit_concept_history as history  # noqa: E402


def fixture():
    rows = pd.DataFrame(
        {
            "SectorCode": ["a", "a", "b"],
            "SectorName": ["A", "A", "B"],
            "Symbol": ["000001.SZ", "600000.SH", "600000.SH"],
        }
    )
    stocks = pd.DataFrame(
        {"amount": [2.0, 3.0], "volume": [500, 1000]}, index=["000001.SZ", "600000.SH"]
    )
    changes = pd.DataFrame({935: [1, -1], 1500: [0, 1]}, index=stocks.index)
    bars = pd.DataFrame(
        {"amount": [50000.0, 30000.0], "volume": [15.0, 10.0]}, index=["a", "b"]
    )
    intra = pd.DataFrame(
        {
            "code": ["a", "b", "a", "b"],
            "time": [935, 935, 1500, 1500],
            "up": [1, 0, 1, 1],
            "down": [1, 1, 0, 0],
        }
    )
    return rows, stocks, changes, bars, intra


def test_breadth_requires_close_and_both_daily_totals():
    rows, stocks, changes, bars, intra = fixture()
    intra.loc[0, "down"] = 0
    intra.loc[3, "down"] = 1
    stats = history.check_snapshot(rows, stocks, changes, bars, intra)
    assert stats.daily_ok.all()
    assert stats.matching_slots.tolist() == [1, 1]
    assert stats.verified_totals.tolist() == [True, False]
    bars.loc["a", "amount"] += 100
    stats = history.check_snapshot(rows, stocks, changes, bars, intra)
    assert not stats.verified_totals.any()
    with pytest.raises(ValueError, match="Duplicate"):
        history.check_snapshot(rows, stocks, changes, bars, pd.concat([intra, intra]))
    with pytest.raises(ValueError, match="Incomplete"):
        history.check_snapshot(rows, stocks, changes, bars, intra.iloc[1:])
    with pytest.raises(ValueError, match="Invalid"):
        history.check_snapshot(rows, stocks, changes, bars, intra.assign(up=0.5))


def test_no_factor_based_tie_break():
    assert history.select_snapshot({"a": 3, "b": 2}) == "a"
    with pytest.raises(ValueError, match="Ambiguous"):
        history.select_snapshot({"a": 3, "b": 3})
    with pytest.raises(ValueError, match="support"):
        history.select_snapshot({"a": 0})


def test_earlier_universe_cannot_silently_shrink(tmp_path, monkeypatch):
    members, stocks, *_ = fixture()
    data = stocks.reset_index(names="symbol")
    ref = (
        history.ratios(stocks.amount, members)["flat"]
        .rename(history.RATIO)
        .rename_axis("symbol")
        .reset_index()
    )

    def read(path, **_):
        return ref if "l1_factors" in str(path) else data

    monkeypatch.setattr(pd, "read_parquet", read)

    def probe():
        return list(history.held_out_amount(tmp_path, "20261221", {"x": members}))[0]

    ok = probe()
    assert ok["status"] == "scored" and ok["flat"] == ok["blocks48"] == 0
    ref = ref.iloc[:1]
    assert probe() == {
        "day": "20261221",
        "daily_rows": 2,
        "reference_rows": 1,
        "status": "unmatched_universe",
    }


def test_missing_positions_and_partial_final_block():
    values = np.arange(51, dtype=float) + 0.01
    values[2] = np.nan
    s = history.market_totals(values)
    assert s["flat"] == np.nansum(values)
    assert s["blocks48"] == np.nansum(values[:48]) + np.nansum(values[48:])
    with pytest.raises(ValueError):
        history.market_totals([1.0, np.inf])
    rows, stocks, *_ = fixture()
    actual = history.ratios(stocks.amount.iloc[::-1], rows)
    expected = pd.Series([1.0, 0.8], index=stocks.index)
    expected = expected.clip(*expected.quantile([0.01, 0.99]))
    for result in actual.values():
        pd.testing.assert_series_equal(result, expected)


def test_archive_does_not_hide_newer_input(tmp_path):
    def stamp(name, day):
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
        # At 16:00 UTC it is midnight in Shanghai.
        t = datetime(2026, 12, day, 16, tzinfo=timezone.utc).timestamp()
        os.utime(p, (t, t))
        return p

    for n in ("tdxzs3.cfg", "specgpext.txt", "infoharbor_block.dat", "spblock.dat"):
        stamp("T0002/hq_cache/" + n, 23)
    stamp("T0002/signals/extern_sys.txt", 21)
    archived = stamp("archive", 21)
    dates = history.input_dates(archived, tmp_path)
    assert dates == {"local": "20261224", "supplemented": "20261224"}


def test_vintage_panel_reports_all_dates_and_never_edits_snapshots(
    tmp_path, monkeypatch
):
    base, *_ = fixture()
    dynamic = base.iloc[:1].assign(SectorCode=history.BOARDS["昨日涨停"])
    members = pd.concat([base, dynamic])
    original = members.copy()
    ref = pd.DataFrame(
        {
            "symbol": ["000001.SZ", "600000.SH"],
            "date": pd.Timestamp("20261221"),
            "concept_diversity": [1.0, 2.0],
        }
    )
    monkeypatch.setattr(history, "_read_reference", lambda _: ref)
    records = list(
        history.compare_vintages(
            tmp_path,
            ["20261221"],
            {"test": members},
            {"20261221": dynamic, "20261222": dynamic.iloc[:0]},
        )
    )
    assert [row["different"] for row in records] == [1, 0]
    assert [row["future_candidate"] for row in records] == [False, True]
    pd.testing.assert_frame_equal(members, original)


def test_reference_opened_only_after_independent_replay(tmp_path, monkeypatch):
    rows, stocks, *_ = fixture()
    fields = [history.RATIO] + [f"concept_{i}" for i in range(9)]
    factors = pd.DataFrame(0.0, index=stocks.index, columns=fields)
    factors[history.RATIO] = history.ratios(stocks.amount, rows)["flat"]
    factors["amount"] = stocks.amount
    flow = pd.Series([1.0, 2.0], index=stocks.index)
    monkeypatch.setattr(history, "rebuild", lambda *_: (factors, flow))
    monkeypatch.setattr(
        history.l1,
        "_opening_placeholders",
        lambda *_: pd.DataFrame(columns=["symbol", "amount"]),
    )
    monkeypatch.setattr(history, "partition_path", lambda *_: Path(__file__))
    seen = []
    func = history.ratios

    def predict(*args):
        res = func(*args)
        seen.append("frozen")
        return res

    def reference(_):
        assert seen == ["frozen"]
        x = factors[fields].copy()
        x.iloc[0, 1] = np.nextafter(0.0, 1.0)
        return x.assign(date=pd.Timestamp("20261221"), symbol=x.index)

    monkeypatch.setattr(history, "ratios", predict)
    monkeypatch.setattr(history, "_read_reference", reference)
    stats = history.compare_day(tmp_path, tmp_path, "20261221", 1, rows, stocks)
    assert stats.exact.sum() == 9 and stats.different.sum() == 1
