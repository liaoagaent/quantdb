"""Verify membership rules without reading any factor or using the audit day's bars."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import audit_dynamic_boards as audit  # noqa: E402


def bars(close):
    names = ["000001.SZ", "600001.SH", "300001.SZ", "920001.BJ", "688001.SH"]
    return pd.DataFrame(
        {"high": close, "close": close, "volume": 100, "amount": 2.0}, index=names
    )


def test_limit_event_uses_integer_ticks_and_rejects_missing_tags():
    prev = bars([10.05, 10.05, 10, 10.05, 10])
    frame = bars([11.06, 11.06, 12, 13.06, 12])
    frame.loc["688001.SH", "volume"] = 0
    flags = pd.Series({"000001.SZ": "U", "600001.SH": "Z"})
    u, z, ordinary = audit.events(frame, prev, flags)
    assert u.tolist() == [True, False, True, True, False]
    assert z.tolist() == [False, True, False, False, False]
    assert ordinary.sum() == 1
    with pytest.raises(ValueError, match="limit"):
        audit.events(frame, prev, flags.iloc[:0])


def test_first_board_looks_back_four_days_and_preserves_empty_groups():
    days = [bars([10, 10, 10, 3, 90]) for _ in range(6)]
    days[0] = bars([11, 11, 14.4, 3, 90])
    days[1].loc["300001.SZ", ["close", "high"]] = 12.0
    days[4].loc["600001.SH", ["close", "high"]] = 11.0
    days[4].loc["688001.SH", "high"] = 100.0
    limits = [pd.Series({"000001.SZ": "U", "300001.SZ": "U"})] * 5
    top = pd.DataFrame({"ts_code": ["000001.SZ", "600001.SH"], "name": ["A", "*ST B"]})
    result = audit.estimate(days, limits, top)
    groups = result.groupby("SectorName").Symbol.agg(set).to_dict()
    assert groups["昨日首板"] == {"000001.SZ"}
    assert groups["昨日连板"] == {"300001.SZ"}
    assert "昨ST首板" not in groups and "百元股" not in groups
    assert groups["昨日上榜"] == {"000001.SZ"}
    assert groups["低价股"] == {"920001.BJ"}
    old = pd.DataFrame(
        {"SectorCode": ["880665.SH", "880501.SH"], "Symbol": ["600001.SH"] * 2}
    )
    combined = audit.replace_boards(old, result)
    assert "880665.SH" not in set(combined.SectorCode)
    assert "880501.SH" in set(combined.SectorCode)


def test_membership_is_checked_separately_from_board_totals():
    p = bars([1.0] * 5)
    quote = pd.DataFrame({"volume": [1.0], "amount": [20000.0]}, index=["880879.SH"])
    members = pd.DataFrame(
        {"SectorCode": ["880879.SH"], "SectorName": ["低价股"], "Symbol": ["600001.SH"]}
    )
    other = members.assign(Symbol="000001.SZ")
    stats = audit.check_members(members, other, p, quote)
    assert stats.loc["880879.SH", "aggregate_ok"]
    assert stats.loc["880879.SH", "member_diff"] == 2
    assert stats.has_bar.sum() == 1 and stats.aggregate_ok.count() == 1


def test_sessions_exclude_present_and_future_days(monkeypatch, tmp_path):
    history = [f"202612{d}" for d in (14, 15, 16, 17, 18, 21, 22, 23)]
    used = []
    monkeypatch.setattr(audit, "daily", lambda _, d: used.append(d))
    monkeypatch.setattr(
        audit,
        "records",
        lambda *args: pd.DataFrame({"ts_code": ["000001.SZ"], "limit": ["U"]}),
    )
    monkeypatch.setattr(audit, "estimate", lambda *args: None)
    audit.prior_members(tmp_path, tmp_path, history[6], history)
    assert used == history[:6][::-1]
    with pytest.raises(ValueError, match="six previous"):
        audit.prior_members(tmp_path, tmp_path, history[5], history)
