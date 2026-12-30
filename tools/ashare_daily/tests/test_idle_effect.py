"""A time sample never gives permission to change the active order book."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from audit_auction_sample import Clock  # noqa: E402
from audit_idle_effect import adjust, needs_replay, open_sample, read_first  # noqa: E402


def test_first_mark_checks_both_markets_on_same_axis(tmp_path):
    symbols = ["600001.SH", "000002.SZ", "600003.SH", "600004.SH", "600005.SH"]
    shifts = [(7, 100), (6, 1300), (7, 400), (7, 450), (7, 540)]
    clocks = [
        Clock("20261223", s, phase, 0, offset, phase, 4 if phase == 6 else 8)
        for s, (phase, offset) in zip(symbols, shifts, strict=True)
    ]
    first = dict(zip(symbols, [33157, 33186, 33127, 33127, 33127], strict=True))
    result = open_sample(clocks, first.get)
    assert [next(iter(result.slots[s].values())) for s in symbols] == [
        False,
        False,
        True,
        True,
        True,
    ]
    assert len(result.anchors) < len(symbols)
    assert needs_replay(clocks[-1], result.slots[symbols[-1]], None)
    assert not needs_replay(clocks[1], result.slots[symbols[1]], None)
    f = tmp_path / symbols[1] / "行情.csv"
    f.parent.mkdir()
    f.write_text("header\n000002.SZ,x,20261223,91306000,x\n")
    assert read_first(tmp_path, "20261223", symbols[1]) == 33186
    with pytest.raises(ValueError, match="identity"):
        read_first(tmp_path, "20261224", symbols[1])


@pytest.mark.parametrize(
    "ms,expected", [(199, True), (200, False), (300, False), (549, False), (550, True)]
)
def test_delayed_sh_first_mark_matches_snapshot_clock(ms, expected):
    clock = Clock("20261223", "600001.SH", 7, 1, ms, 7, 8)
    assert not needs_replay(clock, {33127: expected}, None)
    assert needs_replay(clock, {33127: not expected}, None)


def test_wrapped_lunch_clock_and_wrong_opening_market():
    clock = Clock("20261223", "000002.SZ", 55, 0, 2000, 55, 4)
    frame = pd.DataFrame(
        {
            "seconds": [46315, 46375, 46435],
            "volume": 0,
            "price": 1.0,
            "_row_source": "reported",
        }
    )
    new, info = adjust(frame, {46375: False}, None, clock)
    assert new.seconds.tolist() == [46315, 46435]
    assert info
    for wrong in [33127, 46380]:
        with pytest.raises(ValueError, match="outside"):
            adjust(frame, {wrong: True}, None, clock)


def test_cannot_extend_close_past_img_or_change_a_lunch_trade():
    frame = pd.DataFrame(
        {
            "seconds": [46380, 46410, 54000],
            "volume": [0, 10, 100],
            "_row_source": "reported",
            "price": 1.0,
        }
    )
    clock = Clock("20261223", "600001.SH", 0, 0, 250, 0, 8)
    slots = {46380: False, 54090: True}
    new, info = adjust(frame, slots, pd.DataFrame({"time_ms": [150000000]}), clock)
    assert new is frame and not info
    new, info = adjust(frame, slots, pd.DataFrame({"time_ms": [150130000]}), clock)
    assert info == {"post": 1, "post_reported": 0}
    assert new.seconds.tolist() == [46380, 46410, 54000, 54090]
    assert new.volume.tolist() == [0, 10, 100, 0]
    assert len(frame) == 3
    with pytest.raises(ValueError, match="outside"):
        adjust(frame, {34680: False}, None, clock)
