"""Offline 12:53 tests with fabricated timing, book and manifest records."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import audit_midday_1253 as trial  # noqa: E402
from audit_auction_sample import Clock  # noqa: E402


def sample():
    # Four interior stocks and two boundary witnesses on each channel.
    n = 18
    frame = pd.DataFrame(
        {
            "channel": np.repeat([1, 2, 3], 6),
            "joint": np.tile([1200, 2100, 3200, 4300, 5400, 8700], 3),
            **{m: np.ones(n, dtype=bool) for m in trial.OBSERVED},
        }
    )
    frame[53] = np.tile([True, False, False, False, False, True], 3)
    return frame


def test_bounds_collect_all_ties_and_leave_one_channel_out():
    marks = sample()
    assert trial.bounds(marks, 53) == (1201, 1700)
    marks.loc[marks.channel.eq(3), "joint"] = [1400, 2000, 3000, 4000, 5000, 8500]
    # Excluding channel 3 gives the outer envelope, not the full-sample cut.
    assert trial.bounds(marks, 53) == (1201, 1700)
    assert trial.bounds(marks.sample(frac=1, random_state=7), 53) == (1201, 1700)
    assert trial.bounds(marks.iloc[:12], 53) is None


def test_sparse_or_inconsistent_evidence_abstains():
    marks = sample()
    marks[53] = False
    assert trial.bounds(marks, 53) is None
    marks = sample()
    # A witness with eight adjacent observations cannot pass the ninth vote.
    marks.loc[marks.channel.eq(1), list(range(43, 51))] = False
    assert trial.bounds(marks, 53) is None
    marks = sample()
    marks[53] = 1
    with pytest.raises(ValueError, match="boolean"):
        trial.bounds(marks, 53)
    with pytest.raises(ValueError, match="minute"):
        trial.bounds(marks, 60)


def test_edges_require_unanimity_for_both_markets():
    def sh(phase, offset):
        return Clock("20261019", "600000.SH", phase, False, offset, phase, 8)

    def sz(offset):
        return Clock("20261019", "000001.SZ", 0, False, offset, 0, 4)

    assert trial.candidate(sz(1344), (1495, 2000)) is False
    assert trial.candidate(sz(1194), (1000, 1194)) is True
    assert trial.candidate(sz(1194), (1000, 1195)) is None
    assert trial.candidate(sz(1250), (1000, 2000)) is None
    assert trial.candidate(sz(1344), None) is None
    assert trial.candidate(sh(1, 264), (1495, 2000)) is False
    assert trial.candidate(sh(8, 274), (1495, 2000)) is True
    assert trial.candidate(sh(8, 234), (1000, 1194)) is False
    assert trial.candidate(sh(8, 234), (1000, 1235)) is None
    with pytest.raises(ValueError, match="interval"):
        trial.candidate(sz(1344), (1500, 1200))


def test_cannot_skip_a_stale_or_unexplained_baseline():
    t = 46388
    old = np.array([t - 30, t + 30], dtype=float)
    frame = pd.DataFrame({"seconds": [t - 30.0, t, t + 30.0]})
    frame.attrs["tdx_lunch_added"] = t
    witness = SimpleNamespace(lunch_add=t)
    digest = trial._clock_hash(old)
    assert trial._already_restored(frame, old, digest, witness, t, False)
    for wrong, proof in [(digest, None), ("stale", witness)]:
        with pytest.raises(ValueError, match="manifest"):
            trial._already_restored(frame, old, wrong, proof, t, False)
    with pytest.raises(ValueError, match="manifest"):
        trial._already_restored(frame, old, digest, witness, t, True)


def test_native_repeats_count_once_and_source_hash_is_checked(monkeypatch):
    c = Clock("20261019", "000001.SZ", 0, False, 1350, 0, 4)
    job = (Path("synthetic"), c, "img-digest", "tck-digest")
    monkeypatch.setattr(trial, "_digest", lambda p: p.parent.name + "-digest")
    book = {"time_ms": np.array([91400000, 125300000, 125300000])}
    tape = {"channel": np.array([2011]), "time_ms": np.array([100000000])}
    monkeypatch.setattr(
        trial.l2_io, "read_img_arrays", lambda p: ({"version": 2}, book)
    )
    monkeypatch.setattr(trial.l2_io, "read_colbin", lambda p: ({}, tape))
    row = trial.raw_observations(job)
    assert row[:4] == (c.day, c.symbol, 2011, 1350)
    assert sum(row[4:]) == 1 and row[4 + 53 - 10]
    tape["time_ms"][0] = 125300000
    with pytest.raises(ValueError, match="Active lunch"):
        trial.raw_observations(job)
    with pytest.raises(ValueError, match="Source changed"):
        trial.raw_observations((*job[:3], "stale"))


def test_shanghai_slot_round_trip_cannot_discard_real_rows():
    frame = pd.DataFrame(
        {
            "seconds": [46358.0, 46388.0, 46418.0],
            "volume": [0, 0, 0],
            "price": [5.5, 5.5, 5.5],
            "_row_source": ["clock"] * 3,
        }
    )
    before = frame.copy()
    gap = trial.adjust(frame, 46388, True, step=30)
    restored = trial.adjust(gap, 46388, False, step=30)
    pd.testing.assert_frame_equal(restored, before)
    pd.testing.assert_frame_equal(frame, before)
    frame.loc[1, "_row_source"] = "reported"
    with pytest.raises(ValueError, match="reported"):
        trial.adjust(frame, 46388, True, step=30)
