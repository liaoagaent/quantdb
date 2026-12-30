"""Raw clock coverage must never be confused with common-row agreement."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import audit_today_depth as depth  # noqa: E402
import audit_today_events as events  # noqa: E402


def make(times):
    return depth.numbered(times, np.zeros((len(times), 40)))


def test_keep_stable_duplicate_order_and_count():
    times = [34_201_000, 34_200_000, 34_200_000]
    keys, values = make(times)
    assert (keys % 1_000_000).tolist() == [0, 1, 0]
    partner = make(times[:2])
    result = depth.pair((keys, values), partner)
    assert result["only_left"] == 1
    assert result["common"] == result["exact_rows"] == 2
    assert result["exact_stocks"] == 0
    other = make(times)
    values[1, 0] = np.nan
    values[2, 1] = 1
    stats = depth.pair((keys, values), other)
    assert stats["complete_rows"] == 2 and stats["exact_rows"] == 1
    assert stats["different_cells"] == stats["missing_cells"] == 1
    assert stats["compared_cells"] == 119


def test_time_union_does_not_double_count_same_row():
    wind = make([33_960_000, 33_960_000, 41_404_000, depth.END])[0]
    a = make([33_960_000])[0]
    b = make([33_960_000, depth.END])[0]
    stats = depth.coverage(wind, a, b)
    assert stats["missing_tdx"] == 3 and stats["recoverable_times"] == 1
    assert stats["missing_both_rows"] == 2
    assert stats["missing_both_wait"] == stats["missing_both_lunch"] == 1
    assert depth.clock_stats(b)["post"] == 1
    assert depth.pair(make([depth.END]), make([depth.END]))["exact_stocks"] == 1
    with pytest.raises(ValueError, match="empty session"):
        make([33_299_999, depth.END + 1])


def test_later_empty_response_preserves_success(tmp_path):
    ok = {
        "symbol": "600001.SH",
        "period": 7169,
        "date": "20261230",
        "status": "ok",
        "captured_at": "a",
    }
    empty = dict(ok, captured_at="z", status="empty")
    for suffix, record in [("_market22", ok), ("", empty)]:
        (tmp_path / f"manifest{suffix}.jsonl").write_text(json.dumps(record) + "\n")
    assert events._manifest(tmp_path, "20261230")[("600001.SH", 7169)] == ok


def test_tdx_gaps_count_only_full_exact_ths_books_by_original_occurrence():
    first = 33_960_000
    wind, values = make([first, first, 41_404_000, 41_405_000, 50_000_000, depth.END])
    tdx, _ = make([first])
    ths, quotes = make([first, first, 41_404_000, 41_405_000, depth.END])
    values[1, -1] = quotes[1, -1] = 300
    quotes[2, -1] = 1  # A single different field out of forty.
    quotes[3, 8] = values[3, 8] = np.nan  # Missing on both sides is not verified.
    stats = depth.coverage(wind, tdx, ths, wind_values=values, ths_values=quotes)
    assert stats["missing_tdx"] == 5
    assert stats["recoverable_times"] == 4
    assert stats["recoverable_exact_rows"] == 2
    assert stats["recoverable_exact_repeats"] == 1
    assert stats["recoverable_exact_wait"] == stats["recoverable_exact_post"] == 1
    assert stats["recoverable_exact_lunch"] == 0
    assert stats["missing_both_rows"] == stats["missing_both_rest"] == 1
    assert (
        stats["recoverable_conflict_rows"] == stats["recoverable_incomplete_rows"] == 1
    )
    with pytest.raises(ValueError, match="both full"):
        depth.coverage(wind, tdx, ths, wind_values=values)


def test_zero_gaps_and_no_ths_overlap_are_not_recoveries():
    wind, values = make([34_300_000])
    other, quotes = make([depth.END])
    for tdx in (wind, other):
        stats = depth.coverage(wind, tdx, other, wind_values=values, ths_values=quotes)
        assert stats["recoverable_times"] == stats["recoverable_exact_rows"] == 0
        assert stats["recoverable_conflict_rows"] == 0
        assert stats["recoverable_incomplete_rows"] == 0


@pytest.mark.parametrize(
    "wrong",
    [
        {"date": "20261229"},
        {"symbol": "600002.SH"},
        {"status": "empty"},
        {"period": 7169},
        {"request": {"datetime_expr": "4096(1798593300-1798693300)"}},
        {"request": {"datetime_expr": "4096(1798614300-1798593300)"}},
    ],
)
def test_inspect_validates_identity_before_counting_gap_recoveries(
    monkeypatch, tmp_path, wrong
):
    s, day = "600001.SH", "20261230"
    entry = {
        "symbol": s,
        "date": day,
        "status": "ok",
        "period": 4096,
        "request": {"datetime_expr": "4096(1798593300-1798614300)"},
    }
    frame = pd.DataFrame(0, index=[34_201_000, depth.END], columns=depth.BOOK)
    frame["wind_code"], frame["trade_date"] = s, day
    monkeypatch.setattr(depth, "tdx_book", lambda path: make([34_201_000]))
    monkeypatch.setattr(depth, "ths_book", lambda *args: make([depth.END]))
    monkeypatch.setattr(depth, "wind_raw", lambda *args: frame)

    def inspect(e):
        return depth.inspect((s, day, tmp_path, tmp_path, e, tmp_path))

    good = inspect(entry)
    assert good["recoverable_exact_rows"] == 1
    bad = inspect({**entry, **wrong})
    assert bad["ths_error"] and "recoverable_exact_rows" not in bad
    frame.loc[depth.END, "wind_code"] = None
    bad = inspect(entry)
    assert bad["wind_error"] and "recoverable_exact_rows" not in bad
