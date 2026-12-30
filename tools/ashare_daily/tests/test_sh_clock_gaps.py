"""Exercise timing hypotheses on synthetic inputs, including negative controls."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import audit_sh_clock_gaps as audit  # noqa: E402


def cluster(*series):
    return {i: (10 * i, np.array(t)) for i, t in enumerate(series)}


def test_two_neighbours_never_override_a_direct_publication():
    common = [54013, 54043, 54103]
    group = cluster(common, common, [54013, 54103])
    assert audit.candidates(13, group) == {54073: "surrounding"}
    for second in (54073, 54074, 54014, 54044, 54104):
        assert not audit.candidates(13, cluster(common, common, [54013, 54103, second]))
    assert not audit.candidates(13, cluster(common, common))
    assert not audit.candidates(13, cluster(common, common, common, common))


def test_fractional_message_and_fourth_beat_must_share_a_witness():
    rest = [54007, 54037]
    for msg, label in (
        (54061.5, "fractional"),
        (54061, "no_fraction_control"),
        (54059.9, "no_fraction_control"),
    ):
        group = cluster([54007, msg, 54098], rest, rest)
        assert audit.candidates(7, group) == {54067: label}
    assert audit.candidates(7, cluster([54007, 54098], [54007, 54061.5], rest)) == {
        54067: "no_fraction_control"
    }
    for tick in (54067, 54068, 54097):
        assert not audit.candidates(
            7, cluster([54007, 54061.5, 54098], rest, [54007, tick])
        )


def test_later_beat_is_held_out_even_if_it_contradicts_the_hypothesis():
    for t in (54129, 54130):
        group = cluster([54069, 54121.5, 54160], [54069], [t])
        assert list(audit.later_checks(9, group)) == [
            {"nominal": 54129, "on_time": t == 54129, "late": t == 54130}
        ]


def test_shift_only_an_unchanged_simulated_book():
    original = pd.DataFrame(
        {
            "seconds": [54013, 54043, 54073],
            "_row_source": ["reported", "clock", "clock"],
            "volume": [1, 0, 0],
            "amount": [15.0, 0.0, 0.0],
            "bid": [15.0, 15.0, 15.0],
        }
    )
    actual = audit.move(original, 54043)
    assert actual.seconds.tolist() == [54013, 54044, 54073]
    assert original.seconds.iloc[1] == 54043
    for key, value in (
        ("volume", 1),
        ("amount", 1),
        ("_row_source", "reported"),
        ("bid", 14.99),
        ("seconds", 54013),
    ):
        broken = original.copy()
        broken.at[1, key] = value
        with pytest.raises(ValueError):
            audit.move(broken, 54043)
    broken = original.copy()
    broken.at[2, "seconds"] = 54044
    with pytest.raises(ValueError):
        audit.move(broken, 54043)


def test_trading_marks_exclude_ambiguous_or_out_of_session_observations():
    times = np.array([32000, 33301, 33302, 33305, 33305, 33308.5, 41430, 46801, 54013])
    assert audit.trading_marks(times, 13) == {33304: 33305, 46801: 46801}
