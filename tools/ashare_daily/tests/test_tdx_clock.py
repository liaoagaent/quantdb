"""Only corroborated TDX times may affect a synthetic heartbeat."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ashare_daily import tdx_clock as clock  # noqa: E402


def _times():
    indices = np.arange(120)
    return 34200 + 3 * indices + indices % 2


def test_signature_requires_observed_drift():
    ticks = _times()
    assert clock._signature(ticks) is None
    assert clock._signature(np.r_[33000, ticks[:70]]) is None
    assert clock._signature(np.r_[33000, 34200 + np.arange(120) * 3]) is None
    assert clock._signature(np.r_[33000, ticks, 34201]) is None
    phase, slots = clock._signature(np.r_[33000, ticks, ticks[1], 43500, 54000])
    assert phase == 0 and len(slots) == 120
    assert slots[34203] == 34204


def test_consensus_requires_two_reports_and_unanimous_overlap():
    _, slots = clock._signature(np.r_[33000, _times()])
    one = dict(slots)
    del one[34230]
    assert not clock._consensus(0, {"a": one, "b": slots})
    group = {"a": one, "b": slots, "c": dict(one)}
    assert clock._consensus(0, group)["a"].marks == {}
    group["c"][34230] = 34230
    result = clock._consensus(0, group)
    assert result["a"].marks == {34230: 34230}
    assert result["b"].marks == {}
    group["c"][34230] = 34231
    assert not clock._consensus(0, group)
    group["c"] = {34230: 34230}
    assert not clock._consensus(0, group)


@pytest.mark.parametrize("source", ["reported", "replayed", "clock"])
def test_protect_observations_and_order(source):
    s = pd.DataFrame(
        {
            "seconds": [
                34020.0,
                34227.0,
                34231.0,
                34233.0,
                41430.0,
                46830.0,
                46831.0,
                54000.0,
            ],
            "_row_source": [
                "clock",
                "reported",
                source,
                "reported",
                "clock",
                "reported",
                "clock",
                "clock",
            ],
            "volume": [0, 5, 0, 2, 0, 3, 0, 0],
        }
    )
    s.attrs["tdx_phase"] = 0
    orig = s.copy()
    ev = clock.Evidence(
        0,
        ("a", "b", "c"),
        {34020: 34021, 34230: 34230, 41430: 41431, 46830: 46830, 54000: 54001},
    )
    assert clock.apply_clock(s, "a", ev) == int(source == "clock")
    if source == "clock":
        orig.loc[2, "seconds"] = 34230
    pd.testing.assert_frame_equal(s, orig)
    assert clock.apply_clock(s, "a", ev) == 0
    with pytest.raises(ValueError, match="inconsistent"):
        clock.apply_clock(s, "x", ev)


def test_edges_never_use_conflicting_or_wait_votes():
    sample = np.array([33331, 33961, 54001, 54031])
    group = {"a": sample, "b": sample, "c": np.array([33300])}
    assert clock._edge_votes(0, group)["c"] == {33330: 33331, 54030: 54031}
    group["d"] = np.array([33330, 54030])
    assert not clock._edge_votes(0, group)
    s = pd.DataFrame(
        {
            "seconds": [33300, 33330, 33960, 54030],
            "_row_source": ["reported", "clock", "clock", "reported"],
        }
    )
    ev = clock.Evidence(
        0, (), {}, ("a", "b", "c"), {33330: 33331, 33960: 33961, 54030: 54031}, 14
    )
    s.attrs.update(tdx_phase=0, tdx_offset_ms=14)
    assert clock.apply_clock(s, "c", ev) == 1
    assert s.seconds.tolist() == [33300, 33331, 33960, 54030]
    s.attrs["tdx_offset_ms"] = 34
    with pytest.raises(ValueError, match="inconsistent"):
        clock.apply_clock(s, "c", ev)


def test_lunch_requires_matching_offsets_and_vetoes_positive_evidence():
    group = {s: (384, np.array([33960, 41430, 41460])) for s in "abc"}
    assert set(clock._lunch_votes(group)) == set("abc")
    group["c"] = (414, np.array([41430]))
    assert not clock._lunch_votes(group)
    group["d"] = group["a"]
    group["e"] = (409, np.array([46500]))
    assert not clock._lunch_votes(group)


def test_lunch_needs_a_witness_in_both_sessions_at_the_same_offset():
    group = {s: (384, np.array([41430, 41460])) for s in "abc"}
    group["d"] = (384, np.array([33960]))
    group["e"] = (409, np.array([33960, 41430]))
    assert not clock._lunch_votes(group)
    group["a"] = (384, np.array([34020, 41430]))
    result = clock._lunch_votes(group)
    assert set(result) == set("abcd")
    assert result["d"] == (384, tuple("abcd"))
    group["c"] = (384, np.array([34020]))
    assert not clock._lunch_votes(group)


def test_repeated_lunch_slot_needs_two_witnesses_at_the_same_offset():
    votes = np.arange(360, 370)
    group = {
        "a": (364, np.array([41415, 46515, 46515]), votes),
        "b": (364, np.array([41415]), votes),
        "c": (364, np.array([]), votes),
    }
    assert not clock._lunch_additions(15, group)
    group["b"] = (384, np.array([46515]), np.arange(380, 390))
    assert not clock._lunch_additions(15, group)
    group["b"] = group["a"]
    assert clock._lunch_additions(15, group)["c"] == (364, 46515, ("a", "b"))
    group["c"] = (364, np.array([41416]), votes)
    assert not clock._lunch_additions(15, group)


def test_quiet_lunch_cutoff_excludes_late_reports_and_unanchored_groups():
    group = {s: (234, np.array([41408]), np.arange(230, 240)) for s in "abc"}
    assert set(clock._lunch_additions(8, group)) == set(group)
    group["b"] = (234, np.array([41408, 46658]), np.arange(230, 240))
    assert not clock._lunch_additions(8, group)
    group["b"] = group["c"] = (234, np.array([]), np.arange(230, 240))
    assert not clock._lunch_additions(8, group)


def test_only_a_consistent_shared_maximum_can_cross_the_lunch_cutoff():
    group = {s: (254, np.array([41408]), np.arange(250, 260)) for s in "ab"}
    group["c"] = (204, np.array([]), np.arange(150, 260))
    assert clock._lunch_additions(8, group) == {"c": (204, 46388, ("a", "b"))}
    group["c"] = (204, np.array([]), np.arange(200, 210))
    assert not clock._lunch_additions(8, group)


def test_morning_lunch_anchors_only_vote_within_their_offset_cluster():
    group = {s: (224, np.array([41408]), np.arange(220, 230)) for s in "abc"}
    group["unrelated"] = (724, np.array([46658]), np.arange(720, 730))
    assert set(clock._lunch_additions(8, group)) == set("abc")


def test_intraday_early_slot_requires_two_compatible_unopposed_reports():
    group = {s: (4, np.array([34208, 34208, 41408])) for s in "ab"}
    group["c"] = (4, np.array([]))
    assert clock._channel_marks(8, group) == {"c": {34208: 34208}}
    group["b"] = (14, np.array([34208]))
    assert not clock._channel_marks(8, group)
    group["b"] = group["a"]
    group["other"] = (4, np.array([34209]))
    assert not clock._channel_marks(8, group)


def test_post_print_has_to_come_from_a_confirmed_peer():
    group = {
        "a": (34, np.array([54019, 54080, 54109])),
        "b": (14, np.array([54019])),
        "c": (24, np.array([54002])),
    }
    assert clock._channel_marks(19, group) == {
        "b": {54079: 54080},
        "c": {54079: 54080},
    }
    group["c"] = (24, np.array([54079]))
    assert not clock._channel_marks(19, group)
    group["c"] = (24, np.array([54020]))
    assert not clock._channel_marks(19, group)
    group["c"] = (24, np.array([54019]))
    group["a"] = (34, np.array([54080]))
    assert not clock._channel_marks(19, group)


def test_post_vote_stays_within_channel_clock_cluster_and_slot():
    group = {
        "a": (14, np.array([54025, 54055, 54084])),
        "b": (14, np.array([54025, 54084])),
        "c": (24, np.array([54002])),
    }
    assert clock._channel_marks(24, group) == {
        "b": {54054: 54055},
        "c": {54024: 54025, 54054: 54055},
    }
    group["c"] = (35, np.array([]))
    assert not clock._channel_marks(24, group)
    group["c"] = (14, np.array([]))
    group["b"] = (14, np.array([54002]))
    assert not clock._channel_marks(24, group)


def test_channel_vote_needs_distinct_stocks_and_no_contradiction_per_slot():
    group = {
        "a": (14, np.array([54022, 54052, 54082])),
        "b": (34, np.array([54022, 54052, 54082])),
        "c": (15, np.array([54002, 54051])),
    }
    assert clock._post_channel_votes(21, group) == {"c": {54021: 54022, 54081: 54082}}
    group["b"] = (35, np.array([54022, 54052]))
    assert not clock._post_channel_votes(21, group)
    group["b"] = (14, np.array([54002]))
    group["a"] = (14, np.array([54082, 54082]))
    assert not clock._post_channel_votes(21, group)
    group["b"] = (14, np.array([54082]))
    assert not clock._post_channel_votes(2, group)


def test_final_post_slot_requires_two_consecutive_prints_and_no_contradiction():
    group = {s: (4, np.array([])) for s in "abc"}
    group["a"] = (14, np.array([54067]))
    assert not clock._channel_marks(6, group)
    group["a"] = (14, np.array([54067, 54097]))
    assert clock._channel_marks(6, group) == {"b": {54066: 54067}, "c": {54066: 54067}}
    group["b"] = (4, np.array([54096]))
    assert not clock._channel_marks(6, group)
    group["b"] = (24, np.array([]))
    assert not clock._channel_marks(6, group)


@pytest.mark.parametrize("change", ["price", "volume", "amount", "source", None])
def test_lunch_add_only_between_matching_static_rows(change):
    rows = pd.DataFrame(
        {
            "seconds": [46485.0, 46545.0],
            "price": 5.0,
            "amount": 0.0,
            "volume": 0.0,
            "_row_source": "clock",
        }
    )
    rows.attrs["tdx_phase"] = 15
    if change == "source":
        rows.at[0, "_row_source"] = "reported"
    elif change:
        rows.at[1, change] = 1
    result = clock._restore_lunch_repeat(rows, 46515)
    assert len(rows) == 2
    if change:
        assert result is rows
    else:
        assert result.seconds.tolist() == [46485, 46515, 46545]
        assert result.attrs["tdx_phase"] == 15
        assert result.attrs["tdx_lunch_added"] == 46515
        assert clock._restore_lunch_repeat(result, 46515) is result


def test_lunch_evidence_cannot_be_reused_for_another_stock_or_offset():
    f = pd.DataFrame({"seconds": [46485, 46545], "_row_source": "clock"})
    f.attrs.update(tdx_phase=15, tdx_delayed=False, tdx_offset_ms=364)
    ev = clock.Evidence(
        15,
        (),
        {},
        offset_ms=364,
        lunch_add=46515,
        lunch_target="c",
        lunch_witnesses=("a", "b"),
    )
    assert clock.apply_clock(f, "c", ev) == 0
    with pytest.raises(ValueError, match="inconsistent"):
        clock.apply_clock(f, "b", ev)
    f.attrs["tdx_offset_ms"] = 365
    with pytest.raises(ValueError, match="inconsistent"):
        clock.apply_clock(f, "c", ev)


@pytest.mark.parametrize("conflict", [33961, 41431, 46500])
def test_lunch_conflicting_idle_observation_vetoes_whole_band(conflict):
    group = {s: (384, np.array([33960, 41430])) for s in "abc"}
    group["d"] = (409, np.array([conflict]))
    assert not clock._lunch_votes(group)


@pytest.mark.parametrize("change", ["reported", "replayed", "volume", "price", None])
def test_only_static_lunch_repeat_can_be_omitted(change):
    s = pd.DataFrame(
        {
            "seconds": [46470, 46500, 46530],
            "_row_source": "clock",
            "price": 2.5,
            "volume": 0,
        }
    )
    s.attrs.update(tdx_phase=0, tdx_delayed=False, tdx_offset_ms=384)
    if change in ("reported", "replayed"):
        s.loc[1, "_row_source"] = change
    elif change:
        s.loc[1, change] = 1
    ev = clock.Evidence(0, (), {}, offset_ms=384, lunch_members=("a", "b", "c"))
    assert clock.apply_clock(s, "a", ev) == 0
    assert len(s) == (3 if change else 2)
    assert s.attrs.get("tdx_lunch_omitted", 0) == int(change is None)
    assert s.index.tolist() == list(range(len(s)))


def test_wait_preserves_native_zero_prints(monkeypatch):
    frame = pd.DataFrame(
        {
            "seconds": [33960.0, 34020.0],
            "_row_source": ["reported", "clock"],
            "volume": [0, 0],
        }
    )
    img = pd.DataFrame({"time_ms": [92600000, 92600000, 92700000]})
    monkeypatch.setattr(
        clock.l2, "_build_frames", lambda *args, **kwargs: (frame, None, None)
    )
    with pytest.raises(ValueError, match="auction wait"):
        clock.factor_frames(None, img, "a", None)
    frame.loc[1, "_row_source"] = "reported"
    assert clock.factor_frames(None, img, "a", None)[-1] == 0


def test_session_scoped_to_selected_sh_v2_files(monkeypatch, tmp_path):
    calls = []

    def read(path):
        calls.append(path)
        return {"version": 2}, {"time_ms": np.array([93000000])}

    monkeypatch.setattr(clock.l2_io, "read_img_arrays", read)
    assert not clock.session_clocks(tmp_path, "20261221", ["000001.SZ", "600000.SH"])
    assert calls == [tmp_path / "dt=20261221" / "img" / "600000.SH.bin.gz"]
    monkeypatch.setattr(clock.l2_io, "read_img_arrays", lambda p: ({"version": 1}, {}))
    with pytest.raises(ValueError, match="expected v2"):
        clock.session_clocks(tmp_path, "20261221", ["600000.SH"])
