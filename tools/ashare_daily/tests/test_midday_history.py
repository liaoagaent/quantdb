"""No external files or observations are needed by these timing tests."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import audit_midday_history as study  # noqa: E402
from audit_auction_sample import Clock  # noqa: E402


def sample():
    marks = np.tile([100, 500, 15100, 15500], 3)
    channels = np.repeat([1, 2, 3], 4)
    now = np.zeros((12, 1), dtype=bool)
    history = np.tile([[False], [True], [True], [False]], (3, 1))
    return marks, channels, now, history


def test_all_ties_and_independent_channel_omissions():
    marks, channels, now, lag = sample()
    assert study.envelopes(marks, channels, now, lag, lag) == [(101, 500)]
    marks[-4:] = [200, 400, 15200, 15400]
    assert study.envelopes(marks, channels, now, lag, lag) == [(101, 500)]
    # Conflicting history makes the union constant. Every start must survive.
    assert study.envelopes(marks, channels, now, lag, ~lag) == [(0, 1000)]


def test_no_history_or_weak_support_is_not_a_negative_vote():
    marks, channels, now, lag = sample()
    assert study.envelopes(marks, channels, now, lag, now) == [None]
    lag[channels == 3] = False
    assert study.envelopes(marks, channels, now, lag, lag) == [None]
    with pytest.raises(ValueError, match="boolean"):
        study.envelopes(marks, channels, now, lag, lag.astype(float))
    with pytest.raises(ValueError, match="phase"):
        study.envelopes(marks - 1000, channels, now, lag, lag)


def test_sessions_must_be_chronological():
    study._dates(["20261015", "20261016", "20261019"])
    for days in [
        ["20261015", "20261016"],
        ["20261015", "20261019", "20261016"],
        ["20261015", "20261015", "20261019"],
    ]:
        with pytest.raises(ValueError, match="chronological"):
            study._dates(days)


def test_history_uses_symbol_alignment_and_marks_zero_current_reports():
    marks, channel, now, lag = sample()
    names = [f"item{i}" for i in range(len(marks))]
    sh = pd.DataFrame({"step": 30, "joint": marks, "channel": channel, "symbol": names})
    session = sh.join(pd.DataFrame(np.tile(now, (1, 60))))
    newcomer = session.iloc[[0]].assign(symbol="new")
    current = pd.concat([session, newcomer], ignore_index=True)
    prior = pd.DataFrame(np.tile(lag, (1, 60)), index=names)
    history = [prior, prior.iloc[::-1]]
    assert study.trial_windows(current, history[:1])[55]["reason"] == "warmup"
    r = study.trial_windows(current, history)[55]
    assert (r["sample"], r["current_sample"]) == (12, 13)
    assert r["historical_trial"] and r["zero_current_reports"]
    assert r["current_coverage"] == 0
    assert (r["lo"], r["hi"]) == (101, 500)
    current.loc[[0, 4, 8], 55] = True
    r = study.trial_windows(current, history)[55]
    assert r["reason"] == "current_supported" and r["lo"] is None
    assert not r["zero_current_reports"] and r["reported"] == 3


def test_prior_edge_exclusions_are_recomputed_without_a_symbol_list():
    # The edge test can propose the 294 ms omission but abstains at 144 ms.
    session = pd.DataFrame(
        {
            "step": 60,
            "channel": np.repeat([1, 2, 3], 4),
            "joint": np.tile([100, 250, 15100, 15250], 3),
            **{m: np.ones(12, dtype=bool) for m in range(45, 55)},
            55: np.tile([True, False, False, True], 3),
        }
    )
    a = Clock("20261019", "000001.SZ", 0, False, 144, 0, 4)
    b = Clock("20261019", "000002.SZ", 0, False, 294, 0, 4)
    unrelated = Clock("20261019", "000003.SZ", 0, False, 1044, 0, 4)
    selected, skipped = study.select([a, b, unrelated], session, (0, 129))
    assert selected == [(a, True)]
    assert len(skipped) == 1 and skipped[0]["symbol"] == b.symbol
    assert skipped[0]["reason"] == "existing_edge_trial"
    assert study.select([a], session, None) == ([], [])
    with pytest.raises(ValueError, match="Shanghai"):
        study.select([a], session.assign(step=30), (0, 129))


def test_retrospective_label_survives_the_paired_worker(monkeypatch):
    def replay(args):
        assert args == [1, 2]
        return {"mode": "opening"}, {"before": 0}, {"after": 1}

    monkeypatch.setattr(study.window, "evaluate", replay)
    meta, a, b = study.evaluate((1, 2, True))
    assert meta == {
        "mode": "opening",
        "historical_trial": True,
        "zero_current_reports": True,
    }
    assert a == {"before": 0} and b == {"after": 1}
