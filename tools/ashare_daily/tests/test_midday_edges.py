"""Synthetic coverage, tie, fallback and input-integrity checks."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import audit_midday_edges as edges  # noqa: E402
from audit_auction_sample import Clock  # noqa: E402


def marks(step=30):
    return pd.DataFrame(
        {
            "step": step,
            "channel": np.repeat([1, 2, 3], 4),
            "joint": np.tile([100, 400, 15100, 15400], 3),
            **{m: np.ones(12, dtype=bool) for m in range(45, 55)},
            55: np.tile([True, False, False, True], 3),
        }
    )


def test_opposite_edges_preserve_every_equal_optimum():
    rows = marks()
    assert edges.bounds(rows, 55) == (101, 400)
    rows.loc[rows.channel.eq(1), "joint"] = [200, 300, 15200, 15300]
    # Dropping the narrower channel restores the entire original range.
    assert edges.bounds(rows.sample(frac=1, random_state=3), 55) == (101, 400)
    rows.loc[rows.joint.eq(15400), 55] = False
    assert edges.bounds(rows, 55) is None


def test_no_interpretable_contrast_means_no_change():
    rows = marks()
    rows[55] = True
    assert edges.bounds(rows, 55) == (0, 1000)
    rows[45] = 0
    with pytest.raises(ValueError, match="boolean"):
        edges.bounds(rows, 55)
    with pytest.raises(ValueError, match="minute"):
        edges.bounds(rows, 60)


def test_shanghai_has_priority_only_with_broad_support():
    sh, sz = marks(), marks(60)
    session = pd.concat([sh, sz], ignore_index=True)
    assert edges.choose_source(session, 55)[0] == 30
    session.loc[session.step.eq(30) & session.joint.ge(15000), 55] = False
    source, group = edges.choose_source(session, 55)
    assert source == 30 and edges.bounds(group, 55) is None
    session.loc[session.step.eq(30) & session.channel.eq(2), 55] = False
    source, group = edges.choose_source(session, 55)
    assert source == 60 and edges.bounds(group, 55) == (101, 400)


def test_no_overlap_with_other_clock_audits():
    def clock(phase, ms, sh=False):
        symbol = "600000.SH" if sh else "000001.SZ"
        return Clock("20261019", symbol, phase, False, ms, phase, 8 if sh else 4)

    assert edges.candidate(clock(0, 294), 60, (0, 294)) is True
    assert edges.candidate(clock(15, 294), 60, (0, 294)) is False
    assert edges.candidate(clock(15, 294), 60, (0, 295)) is None
    # The SZ target with supported SH source belongs to the other 12:55 audit.
    assert edges.candidate(clock(0, 294), 30, (0, 294)) is None
    assert edges.candidate(clock(0, 604, True), 30, (635, 1000)) is False
    assert edges.candidate(clock(15, 589, True), 30, (635, 1000)) is True
    assert edges.candidate(clock(0, 1344), 60, (635, 1000)) is None
    assert edges.candidate(clock(8, 234, True), 30, (0, 294)) is None
    assert edges.candidate(clock(15, 589, True), 30, (0, 1000)) is None
    with pytest.raises(ValueError, match="interval"):
        edges.candidate(clock(15, 294), 60, (1000, 400))


def test_only_proven_prior_omissions_can_explain_an_old_manifest():
    prior = np.array([46470.0, 46500.0, 46530.0])
    frame = pd.DataFrame({"seconds": prior[[0, 2]]})
    frame.attrs["tdx_lunch_omitted"] = 1
    witness = SimpleNamespace(lunch_members=("witness",))
    sha = edges._clock_hash(prior)
    assert (
        edges.already_adjusted(frame, prior, sha, witness, 46500, True)
        == "already_omitted"
    )
    for evidence, digest in [(witness, "stale"), (None, sha)]:
        with pytest.raises(ValueError, match="clock"):
            edges.already_adjusted(frame, prior, digest, evidence, 46500, True)
    frame.loc[1, "seconds"] += 1
    with pytest.raises(ValueError, match="clock"):
        edges.already_adjusted(frame, prior, sha, witness, 46500, True)


def test_earlier_shanghai_phase_wrap_and_duplicate_native_prints(monkeypatch):
    c = Clock("20261019", "600000.SH", 29, True, 180, 29, 7)
    assert edges._position(c) == (180, -1)
    job = (Path("synthetic"), c, "img", "tck")
    monkeypatch.setattr(edges, "_verify", lambda *args: ("img", "tck"))
    book = {"time_ms": np.array([91459000, 125459000, 125459000])}
    tape = {"time_ms": np.array([100000000]), "channel": np.array([1001])}
    monkeypatch.setattr(
        edges.l2_io, "read_img_arrays", lambda path: ({"version": 2}, book)
    )
    monkeypatch.setattr(edges.l2_io, "read_colbin", lambda path: ({}, tape))
    row = edges.raw_observations(job)
    assert row[:5] == (c.day, c.symbol, 30, 1001, 180)
    assert sum(row[5:]) == 1 and row[5 + 10 + 55]
    tape["channel"][0] = 0
    with pytest.raises(ValueError, match="channel"):
        edges.raw_observations(job)
