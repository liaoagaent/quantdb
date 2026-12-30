from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from ashare_daily.board_changes import _candidates, _triples, estimate_changes


def _case():
    idx = ["000001.SZ", "600001.SH", "600002.SH", "600003.SH"]
    members = pd.DataFrame(
        {"SectorCode": "880501.SH", "SectorName": "A", "Symbol": idx[:2]}
    )
    stocks = pd.DataFrame(
        {"volume": [400, 500, 800, 900], "amount": [1.0, 2.0, 4.0, 5.0]}, index=idx
    )
    change = pd.DataFrame({1500: [1.0, -1.0, 1.0, 0.0]}, index=idx)
    bars = pd.DataFrame({"volume": [12.0], "amount": [50000.0]}, index=["880501.SH"])
    close = pd.DataFrame({"time": 1500, "up": 2, "down": 0}, index=bars.index)
    return members, stocks, change, bars, close


def test_one_removal_one_addition_and_ambiguous_rejection():
    members, stocks, change, bars, close = _case()
    data, actions = estimate_changes(
        members, stocks, change, bars, close, protected=set()
    )
    assert data.Symbol.tolist() == ["000001.SZ", "600002.SH"]
    assert actions.removed.item() == "600001.SH"
    assert actions.added.item() == "600002.SH"
    assert members.Symbol.tolist() == ["000001.SZ", "600001.SH"]
    for protect, quotes in [(set(), close.assign(down=1)), ({"880501.SH"}, close)]:
        _, actions = estimate_changes(
            members, stocks, change, bars, quotes, protected=protect
        )
        assert actions.empty
    stocks.iloc[-1] = stocks.iloc[-2]
    change.iloc[-1] = change.iloc[-2]
    _, actions = estimate_changes(members, stocks, change, bars, close, protected=set())
    assert actions.empty


def test_missing_slot_cannot_vote_and_wrong_day_clock_rejected():
    members, stocks, change, bars, close = _case()
    change.iloc[2] = np.nan
    _, actions = estimate_changes(members, stocks, change, bars, close, protected=set())
    assert actions.empty
    with pytest.raises(ValueError, match="inputs"):
        estimate_changes(
            members, stocks, change, bars, close.assign(time=1455), protected=set()
        )


def test_one_match_must_also_be_unique_against_pairs():
    x = np.array([[1.0, 2.0, 1, 0], [1.0, 3.0, 0, 1], [2.0, 5.0, 1, 1]])
    assert list(_candidates(x, x[-1], np.array([1e-6, 1e-6]))) == [(2,), (0, 1)]


def test_triples_match_brute_force_with_signed_counts_and_no_reuse():
    rows = np.array(
        [
            [1, 4, 1, 0],
            [-2, -5, -1, 0],
            [3, 6, 0, 1],
            [-4, -7, 0, -1],
            [5, 8, 0, 0],
            [6, 9, 1, 0],
            [7, 10, 1, 0],
            [8, 11, 0, 0],
            [9, 12, 0, 0],
        ],
        float,
    )
    sums = {
        idx: rows[list(idx)].sum(axis=0) for idx in combinations(range(len(rows)), 3)
    }
    for delta in sums.values():
        expected = sorted(
            k for k, value in sums.items() if np.array_equal(value, delta)
        )
        assert sorted(_triples(rows, delta, np.array([0.1, 0.1]))) == expected


def test_triple_fallback_requires_explicit_flag_and_consistent_quotes():
    members, stocks, change, bars, close = _case()
    original = members.iloc[:1]
    bars = bars.assign(volume=26.0, amount=120000.0)
    close = close.assign(down=1)
    _, simple = estimate_changes(original, stocks, change, bars, close, protected=set())
    assert simple.empty
    proposed, complex_ = estimate_changes(
        original, stocks, change, bars, close, protected=set(), triples=True
    )
    assert len(proposed) == 4 and len(complex_) == 1
