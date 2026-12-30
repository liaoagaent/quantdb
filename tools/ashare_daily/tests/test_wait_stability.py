"""Tests for the raw-only clock diagnostic and its uncertainty bounds."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_wait_stability import interval, peak, windows  # noqa: E402


def test_half_open_grid_and_all_tied_starts():
    sample = pd.DataFrame(
        {"mark": [-2000, 0, 500, 2000], "residual": [1.0, -1.0, -1.0, 1.0]}
    )
    assert peak(sample, 1000) == (-499, 0)
    assert peak(sample.assign(residual=0.0), 1000) == (-2999, 2000)
    with pytest.raises(ValueError):
        peak(sample, 0)


def test_require_complete_intersection_of_channels_and_widths():
    rows = pd.DataFrame(
        [(1, c, w, -1000, -500) for c in [0, 1, 2, 3] for w in [2000, 2250, 2500]],
        columns=["day", "omit_channel", "width_ms", "lo", "hi"],
    )
    assert interval(rows) == (-500, 1000)
    rows.loc[0, ["lo", "hi"]] = [1100, 1200]
    assert interval(rows) == (1200, 1000)
    with pytest.raises(ValueError):
        interval(rows.iloc[1:])


def test_no_future_session_can_change_an_existing_window():
    frame = pd.DataFrame(
        [
            (day, f"{channel}/{mark}", 0, 0, mark, channel, -day if mark == 0 else 1)
            for day in range(3)
            for channel in [1, 2, 3]
            for mark in [-3000, 0, 3000]
        ],
        columns=["day", "symbol", "phase", "delayed", "mark", "channel", "signal"],
    )
    all_days = windows(frame)
    pd.testing.assert_frame_equal(
        windows(frame[frame.day < 2]), all_days[all_days.day == 1]
    )
    with pytest.raises(ValueError):
        windows(pd.concat([frame, frame.iloc[:1]]))
