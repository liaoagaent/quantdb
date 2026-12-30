"""Pure TDX timing checks. No reference factors or historical symbols required."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_auction_sample import Clock  # noqa: E402
from audit_midday_window import adjust, bounds, candidate, write_results  # noqa: E402


def test_no_signal_does_not_reuse_previous_stock_or_field_counts(tmp_path):
    for file in ("symbols.tsv", "fields.tsv"):
        (tmp_path / file).write_text("day\n20261018\n")
    dates = ["20261019"]
    write_results(
        dates,
        [],
        pd.DataFrame({"day": dates, "lo": [0], "hi": [5]}),
        tmp_path,
        tmp_path,
    )
    for file in ("symbols.tsv", "fields.tsv"):
        assert pd.read_csv(tmp_path / file, sep="\t").empty


def test_every_tied_minimum_survives_one_channel_removal():
    data = pd.DataFrame(
        {
            "channel": np.repeat([1, 2, 3], 3),
            "joint": np.tile([100, 5000, 15700], 3),
            55: np.tile([True, False, True], 3),
        }
    )
    # To omit both external observations start after 100 and end no later than 15700.
    assert bounds(data, 55) == (101, 700)
    assert bounds(data.iloc[:6], 55) is None
    data.loc[data.channel.eq(3), "joint"] = [300, 5000, 15300]
    assert bounds(data, 55) == (101, 700)
    data[55] = False
    assert bounds(data, 55) is None


def test_uncertain_boundary_leaves_current_grid_unchanged():
    def clock(p, offset):
        return Clock("20261019", "000001.SZ", p, False, offset, p, 4)

    assert candidate(clock(15, 294), (115, 204)) is False
    assert candidate(clock(15, 294), (115, 295)) is None
    assert candidate(clock(15, 444), (935, 1000)) is True
    assert candidate(clock(0, 444), (935, 1000)) is False
    assert candidate(clock(0, 294), (115, 204)) is True
    assert candidate(clock(0, 294), None) is None
    assert candidate(clock(12, 500), (0, 1000)) is None


def static():
    return pd.DataFrame(
        {
            "seconds": [41402.0, 46455.0, 46515.0, 46575.0, 46802.0],
            "volume": [11, 0, 0, 0, 23],
            "amount": [34.0, 0.0, 0.0, 0.0, 64.0],
            "_row_source": ["reported", "clock", "clock", "clock", "reported"],
            "bid": [6.0, 6.0, 6.0, 6.0, 6.1],
        }
    )


def test_idle_roundtrip_keeps_prints_and_neighbours():
    original = static()
    gap = adjust(original, 46515, True)
    assert len(gap) == 4
    pd.testing.assert_frame_equal(adjust(gap, 46515, False), original)
    for field, value in [
        ("_row_source", "reported"),
        ("bid", 6.1),
        ("volume", 1),
        ("amount", 1),
    ]:
        f = original.copy()
        f.loc[2, field] = value
        with pytest.raises(ValueError):
            adjust(f, 46515, True)
    with pytest.raises(ValueError):
        adjust(original.drop(index=1), 46515, True)
    with pytest.raises(ValueError):
        adjust(original, 46515, False)
