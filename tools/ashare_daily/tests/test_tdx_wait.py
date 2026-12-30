"""Causal wait windows and independently required native packet controls."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ashare_daily import tdx_wait as wait  # noqa: E402


def _frames():
    frames = []
    for day in ("20250303", "20250304", "20250305"):
        rows = []
        for channel in (1, 2, 3):
            for i, mark in enumerate((-3050, 0, 3050)):
                pulse = -2 if day == "20250305" and mark == 0 else 0
                rows.append(
                    (
                        f"6000{channel}{i}.SH",
                        day,
                        channel,
                        30,
                        mark // 1000 % 30,
                        0,
                        mark,
                        pulse,
                        pulse,
                    )
                )
        rows.append(("000001.SZ", day, 2011, 60, 48, 0, -12000, -5, 10))
        frames.append(pd.DataFrame(rows, columns=wait._FIELDS))
    return frames


def test_two_neighbor_controls_and_stable_code_order():
    history = _frames()
    original = [part.copy() for part in history]
    assert wait.wait_windows([]) == {}
    assert wait.wait_windows(history[:1]) == {}
    assert wait.wait_windows(history[:2]) == {}
    expected = {"history": (0, 1), "adjacent": (0, 1)}
    assert wait.wait_windows(history) == expected
    for current, before in zip(history, original, strict=True):
        pd.testing.assert_frame_equal(current, before)
    shuffled = [f.sample(frac=1, random_state=1) for f in history]
    for rows in shuffled:
        rows.loc[rows.step == 60, "pulse60"] = 400
    assert wait.wait_windows(shuffled) == expected
    history[-1]["pulse30"] = 0
    assert wait.wait_windows(history) == {"history": (0, 1)}


def test_channel_break_or_missing_common_channel_vetoes_neighbor_rule():
    history = _frames()
    # The immediate code neighbors are now six seconds apart.
    for rows in history:
        mask = rows.step == 30
        rows.loc[mask, "mark"] *= 2
        rows.loc[mask, "phase"] = rows.loc[mask, "mark"] // 1000 % 30
    assert wait.wait_windows(history) == {"history": (0, 1)}
    history[0].loc[history[0].channel == 3, "channel"] = 4
    assert wait.wait_windows(history) == {}


def test_neighbor_wrap_and_directional_filters():
    f = _frames()[0].iloc[:6].copy()
    f["mark"] = [13800, -13150, -10100, -10000, -6950, -2500]
    f["pulse30"] = [1, 3, 5, 10, 11, 19]
    f["pulse60"] = -f.pulse30
    result = wait._neighbor_pulses(f)
    assert result.pulse30.iloc[:5].tolist() == [-2, 0, 2, -1, 1]
    assert result.pulse60.iloc[:5].tolist() == [2, 0, -2, 1, -1]
    assert result.iloc[-1].isna().all()


def test_no_signal_with_a_flat_or_single_clock_fold():
    f = _frames()
    for rows in f:
        rows["mark"] = 0
        rows["phase"] = 0
    assert wait.wait_windows(f) == {}
    assert wait.stable_center_window(f) is None
    assert wait.stable_center_window(f[:2]) is None


def test_weighted_wait_median_needs_fold_invariance_and_common_support():
    table = pd.DataFrame(
        {
            "lo": [-3100, -3100, -3100, -3090],
            "hi": [-3099, -3099, -3099, -3089],
            "width_ms": 2000,
            "omit_channel": [0, 1, 2, 3],
        }
    )
    assert wait._median_window(table, (-2500, -2000)) == (-3099, -1099)
    assert wait._median_window(table, (-2000, -1900)) is None
    table.loc[0, ["lo", "hi"]] = [-3090, -3089]
    assert wait._median_window(table, (-2500, -2000)) is None


def test_only_stability_uses_sessions_older_than_two_lags():
    history = _frames()
    history.insert(0, history[0].assign(day="20250228"))
    for rows in history:
        rows["pulse60"] = 0
        rows["pulse30"] = 0
        rows["phase"] = 0
        rows.loc[rows.step == 30, "mark"] = [0, 1000, 1300] * 3
        rows["delayed"] = rows.mark.ge(1000).astype(int)
    history[0].loc[history[0].mark == 0, "pulse60"] = 3
    assert wait.wait_windows(history[-3:]) == {}
    assert wait.wait_windows(history) == {"stability": (-1000, 1)}


def test_session_identity_validation():
    first, second, third = _frames()
    with pytest.raises(ValueError, match="chronological"):
        wait.wait_windows([second, first])
    with pytest.raises(ValueError, match="chronological"):
        wait.wait_windows([first, first])
    with pytest.raises(ValueError, match="identities"):
        wait.wait_windows([pd.concat([first, first.iloc[:1]])])
    for col, bad in [
        ("day", "20250230"),
        ("step", 60),
        ("mark", 15000),
        ("pulse60", float("nan")),
        ("channel", 0),
        ("delayed", 2),
    ]:
        with pytest.raises(ValueError):
            wait.wait_windows([first, second, third.assign(**{col: bad})])
