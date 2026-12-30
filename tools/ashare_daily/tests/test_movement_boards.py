import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import audit_movement_boards as audit  # noqa: E402
from ashare_daily.movement_boards import movement_members  # noqa: E402


def groups(
    changes,
    prefix="000",
    exchange="SZ",
    *,
    live=True,
    risk=False,
    sealed=False,
    high=None,
    low=None,
):
    idx = pd.Index([f"{prefix}{i:03d}.{exchange}" for i in range(len(changes))])
    close = 100 + np.array(changes)
    bars = pd.DataFrame(
        {
            "close": close,
            "volume": 1,
            "high": close if high is None else high,
            "low": close if low is None else low,
        },
        index=idx,
    )
    basis = pd.Series(100.0, index=idx)
    stock_flags = [pd.Series(v, index=idx) for v in (live, risk, sealed)]
    x = movement_members(bars, basis, *stock_flags)
    return {k: [idx.get_loc(s) for s in g.Symbol] for k, g in x.groupby("SectorCode")}


@pytest.mark.parametrize(
    "prefix,exchange,n",
    [("600", "SH", 1), ("300", "SZ", 2), ("688", "SH", 2), ("920", "BJ", 3)],
)
def test_exclusive_seven_and_ten_percent_endpoints(prefix, exchange, n):
    moves = np.array([5 * n - 0.01, 5 * n, 7 * n, 7 * n + 0.01, 10 * n - 0.01, 10 * n])
    result = groups(np.concatenate([moves, -moves]), prefix, exchange)
    assert result == {
        "880886.SH": [1, 2],
        "880784.SH": [7, 8],
        "880690.SH": [3, 4],
        "880691.SH": [9, 10],
    }


def test_range_requires_both_sides_and_includes_risk_warning_names():
    out = groups(
        [0] * 6,
        high=[104, 104.01, 108.5, 105, 105, 106],
        low=[96, 96, 100, 96, 96, 96],
        risk=True,
        live=[True] * 4 + [False, True],
        sealed=[False] * 5 + [True],
    )
    assert out == {"880864.SH": [1, 3]}
    assert groups([0] * 2, "920", "BJ", high=[110, 110.01], low=[90, 90]) == {
        "880864.SH": [1]
    }
    assert not groups([6, 8], risk=True)
    assert not groups([8, -8], sealed=True)


def test_missing_reference_not_silently_a_nonmember():
    idx = ["600000.SH"]
    bars = pd.DataFrame(
        {"volume": [100], "close": [10], "high": [11], "low": [9]}, index=idx
    )
    live = pd.Series(True, index=idx)
    with pytest.raises(ValueError, match="ex-rights"):
        movement_members(bars, pd.Series(np.nan, index=idx), live, ~live, ~live)
    with pytest.raises(ValueError, match="inputs"):
        movement_members(
            bars, pd.Series(10, index=idx), live.reset_index(drop=True), ~live, ~live
        )


def test_no_partial_or_duplicate_replacement():
    members = pd.DataFrame(
        {
            "SectorCode": list(audit.MOVEMENT_BOARDS),
            "SectorName": list(audit.MOVEMENT_BOARDS.values()),
            "Symbol": "600000.SH",
        }
    )
    updated = members.assign(Symbol="000001.SZ")
    pd.testing.assert_frame_equal(audit.extend(members, updated), updated)
    for broken in [updated.iloc[:-1], pd.concat([updated, updated])]:
        with pytest.raises(ValueError, match="replacement"):
            audit.extend(members, broken)


def test_break_requires_two_sealed_sessions_and_ordinary_previous_event():
    stocks = pd.Index(["600000.SH", "600001.SH", "600002.SH", "600003.SH", "600004.SH"])

    def event(bits, ordinary="11111"):
        def flags(s):
            return pd.Series([v == "1" for v in s], index=stocks)

        return flags(bits), flags("00000"), flags(ordinary)

    # Last stock is still sealed, second lacks the ordinary event tag.
    result = audit.broken_members(
        event("00001", "10000"), event("11011", "10111"), event("11101")
    )
    assert result.Symbol.tolist() == ["600000.SH"]
    assert result.SectorCode.tolist() == ["880963.SH"]


def test_nested_trials_replace_only_registered_groups_in_fixed_order():
    def part(groups, stock):
        return pd.DataFrame(
            {
                "SectorCode": list(groups.values()),
                "SectorName": list(groups),
                "Symbol": stock,
            }
        )

    groups = {
        "weak": audit.WEAK_BOARD,
        "state": audit.STATE_BOARD,
        "records": audit.RECORD_BOARDS,
        "broken": audit.BROKEN_BOARD,
        "margin": audit.MARGIN_BOARD,
        "valuation": audit.VALUATION_BOARDS,
        "weekly": audit.WEEKLY_BOARDS,
        "momentum": audit.MOMENTUM_BOARDS,
        "turnover": audit.TURNOVER_BOARD,
        "listings": audit.LISTING_BOARDS,
    }
    updates = {key: part(value, "600001.SH") for key, value in groups.items()}
    other = part({"unrelated": "880501.SH"}, "000001.SZ")
    base = pd.concat([other, *updates.values()]).assign(Symbol="000001.SZ")
    tests = audit.additional_groups(dict(updates, unrelated=other))
    assert [key for key, _, _ in tests] == [
        "listings",
        "turnover",
        "momentum",
        "weekly",
        "valuation",
        "broken",
        "margin",
        "records",
        "state",
        "weak",
    ]
    changed = base
    for _, rows, codes in tests:
        changed = audit.extend(changed, rows, codes)
    assert len(changed) == len(base)
    assert changed.Symbol.iloc[0] == "000001.SZ"
    assert changed.Symbol.iloc[1:].eq("600001.SH").all()
    assert base.Symbol.eq("000001.SZ").all()
