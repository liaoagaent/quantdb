"""Independent 09:27 historical projection and overlap controls."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import audit_wait_history as history  # noqa: E402
from audit_auction_sample import Clock  # noqa: E402


def sample():
    return pd.DataFrame(
        [
            (day, f"{channel}/{mark}", mark, channel, day if mark else -day)
            for day in range(1, 5)
            for channel in [11, 12, 13]
            for mark in [-3000, 0, 3000]
        ],
        columns=["day", "symbol", "mark", "channel", "signal"],
    )


def test_matching_requires_both_lags_and_unchanged_channel():
    frame = sample()
    frame.loc[0, "channel"] = 14
    rows = history.paired(frame.drop(index=1), [1, 2, 3])
    assert len(rows) == 7
    assert not rows.symbol.isin(["11/-3000", "11/0"]).any()
    assert (rows.signal.abs() == 3).all()
    assert (rows.recent.abs() == 2).all()
    assert (rows.older.abs() == 1).all()
    with pytest.raises(ValueError):
        history.paired(frame, [1, 3, 2])


def test_require_all_votes_all_channels_and_no_lookahead():
    frame = sample()
    windows = history.windows(frame)
    rows = windows[windows.day == 3]
    assert rows.historical_trial.all()
    assert len(rows) == 3 * 4 * 3
    assert history.interval(rows) == (0, 1)
    pd.testing.assert_frame_equal(rows, history.windows(frame[frame.day < 4]))
    with pytest.raises(ValueError, match="Missing historical votes"):
        history.interval(rows[rows.vote != "maximum"])
    partial = rows[~((rows.vote == "maximum") & (rows.omit_channel == 11))]
    with pytest.raises(ValueError, match="Inconsistent omitted channels"):
        history.interval(partial)
    with pytest.raises(ValueError):
        history.interval(rows.iloc[1:])


def test_incomplete_or_flat_history_is_not_a_window():
    frame = sample()
    for broken in [
        frame[frame.day < 3],
        frame[frame.channel != 13],
        pd.concat([frame, frame.iloc[:1]]),
        frame.assign(signal=float("nan")),
    ]:
        with pytest.raises(ValueError):
            history.windows(broken)
    assert history.windows(frame.assign(signal=0)).overlap_ms.eq(0).all()


def test_votes_use_signed_pulses_and_only_current_marks(monkeypatch):
    frame = sample()
    frame = frame[frame.day <= 3].copy()
    frame.loc[frame.day != 3, "mark"] += 20
    votes = []

    def capture(rows, width):
        if width == 2000 and len(rows) == 9:
            assert set(rows.mark) == {-3000, 0, 3000}
            votes.append(rows.residual.iloc[:3].tolist())
        return 0, 0

    monkeypatch.setattr(history.wait, "peak", capture)
    history.windows(frame)
    assert votes == [[3, -3, 3], [4, -4, 4], [1, -2, 1]]


@pytest.mark.parametrize("action", [True, False])
def test_exclude_prior_controls_and_non_shanghai_symbols(monkeypatch, action):
    day = "20261222"
    rows = [Clock(day, f"60000{i}.SH", i, False, 50, i, 8) for i in range(5)]
    rows.append(Clock(day, "000001.SZ", 3, False, 50, 3, 4))
    common = {c.symbol for c in rows if c.phase != 4}
    # Both removal and insertion controls must be reserved.
    monkeypatch.setattr(
        history.lunch, "candidate", lambda c, _: action if c.phase == 2 else None
    )
    picks, counts = history.select(rows, common, (0, 5000), (1050, 2050), None)
    assert picks == [rows[3]]
    assert counts == {"prior_wait": 1, "prior_1253": 1, "reserved_edge": 1}
    picks, _ = history.select(rows, common, (0, 3050), (1050, 2050), None)
    assert not picks
