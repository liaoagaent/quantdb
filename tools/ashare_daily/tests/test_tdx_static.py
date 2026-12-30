"""TDX-only decisions must never change a native packet or an active book."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ashare_daily import tdx_close, tdx_static as trial  # noqa: E402

SYMBOL = "000001.SZ"


def _frame(seconds):
    frame = pd.DataFrame(
        {
            "seconds": seconds,
            "volume": 0,
            "price": 11.5,
            "amount": 0.0,
            "_row_source": "clock",
        }
    )
    frame.attrs.update(
        tdx_phase=0, tdx_delayed=False, tdx_wait_phase=0, tdx_offset_ms=294
    )
    return frame


def _apply(frame, *slots, orders=()):
    prop = trial.Proposal(SYMBOL, 0, 294, 0, False, slots)
    return trial.apply(
        frame,
        pd.DataFrame({"seconds": []}),
        pd.DataFrame({"seconds": orders}),
        SYMBOL,
        prop,
    )


@pytest.mark.parametrize(
    "change", ["reported", "replayed", "trade", "book", "order", "nan"]
)
def test_no_wait_edits_on_real_packets_or_changed_books(change):
    frame = _frame([33960, 34020, 34080, 34140])
    if change in ("reported", "replayed"):
        frame.loc[1, "_row_source"] = change
    elif change == "trade":
        frame.loc[2, "volume"] = 1
    elif change == "book":
        frame.loc[2, "price"] = 11.51
    elif change == "nan":
        frame.loc[0, "price"] = np.nan
    view, info = _apply(
        frame, (34020, False, "stability"), orders=[34055] if change == "order" else []
    )
    assert view is frame and not any(info.values())


def test_reevaluate_only_static_gaps_with_two_neighbors():
    frame = _frame([33960, 34020, 34080, 34140, 46320, 46440, 46500])
    frame.loc[0, "_row_source"] = "reported"
    old = frame.copy()
    view, info = _apply(
        frame,
        (34020, False, "stability"),
        (46380, True, "sz_1253"),
        (46500, False, "sh_1255"),
    )
    assert view.seconds.tolist() == [33960, 34080, 34140, 46320, 46380, 46440, 46500]
    assert info == {"added": 1, "removed": 1, "reported_removed": 0}
    pd.testing.assert_frame_equal(frame, old)
    frame.attrs["tdx_wait_phase"] = 1
    with pytest.raises(ValueError, match="stale"):
        _apply(frame, (34020, False, "history"))


def test_native_lunch_packet_veto_and_boundary_agreement():
    c = SimpleNamespace(
        step=60,
        phase=0,
        wait_phase=0,
        joint=294,
        shift=0,
        offset_ms=294,
        delayed=False,
        native55=False,
    )
    spans = {"sh_1255": (100, 200), "edge_1255": (100, 900)}
    assert not trial._lunch_slots(c, spans)
    spans["edge_1255"] = (100, 210)
    assert trial._lunch_slots(c, spans) == [(46500, False, "sh_1255")]
    c.native55 = True
    assert not trial._lunch_slots(c, spans)
    assert trial._lunch_gap(100, (100, 200), 1000) is None
    assert trial._lunch_gap(1100, (100, 200), 1000) is None
    assert trial._lunch_gap(1200, (100, 200), 1000) is False
    # An absent or inconclusive edge cannot justify a cross-market addition.
    c.offset_ms = c.joint = 594
    spans = {"sh_1255": (795, 844), "edge_1255": None}
    assert not trial._lunch_slots(c, spans)
    spans["edge_1255"] = (300, 900)
    assert not trial._lunch_slots(c, spans)
    spans["edge_1255"] = (635, 1000)
    assert trial._lunch_slots(c, spans) == [(46500, True, "sh_1255")]


def test_close_requires_channel_stability_and_real_unchanged_terminal_book():
    sh = pd.DataFrame({"channel": np.repeat([1, 2, 3], 100), "delay_ms": 1200})
    assert not trial._early_close(sh)
    sh.loc[:20, "delay_ms"] = 700
    assert not trial._early_close(sh)
    sh["delay_ms"] = 700
    assert trial._early_close(sh)
    sh.loc[0, "delay_ms"] = np.nan
    assert not trial._early_close(sh)
    book = {
        "time_ms": np.array([150000000, 150001006, 150130000, 150130000]),
        "ask_px": np.array([[1, 2], [0, 0], [1, 2], [1, 2]]),
    }
    assert trial._terminal_repeat(book)
    book["totals_valid"] = np.array([0, 1, 0, 0])
    assert not trial._terminal_repeat(book)
    book["totals_valid"][:] = 1
    book["time_ms"][:2] = [150030000, 150000000]
    assert not trial._terminal_repeat(book)
    book["time_ms"][:2] = [150000000, 150001006]
    book["ask_px"][-1, 1] = 3
    assert not trial._terminal_repeat(book)


def test_terminal_add_retains_closing_print_and_checks_late_orders():
    frame = _frame([53997, 54000])
    frame.loc[1, ["_row_source", "volume", "amount"]] = ["reported", 120, 1380]
    slot = (54090, True, "early_close")
    view, info = _apply(frame, slot)
    assert info["added"] == 1 and not info["removed"]
    assert view.seconds.tolist() == [53997, 54000, 54090]
    assert view.volume.tolist() == [0, 120, 0]
    assert view.amount.tolist() == [0.0, 1380.0, 0.0]
    assert _apply(frame, slot, orders=[54000.5])[0] is frame
    frame = _frame([54000, 54090])
    assert _apply(frame, (54090, False, "late_close"))[0] is frame
    frame.loc[1, "_row_source"] = "reported"
    assert _apply(frame, (54090, False, "late_close"))[0] is frame


@pytest.mark.parametrize(
    "dates",
    [["20250106"], ["20250107"], ["20250102", "20250102"], ["20250103", "20250102"]],
)
def test_never_use_duplicate_or_future_sessions(dates, tmp_path):
    with pytest.raises(ValueError, match="earlier"):
        trial.plan(tmp_path, "20250106", [SYMBOL], 1, dates)


def test_weights_require_agreeing_windows_and_full_offset_range():
    sh = pd.DataFrame({53: [False, True]})
    wait = {"history": (100, 300)}
    assert not trial._weight_windows(wait, {}, sh)
    wait["adjacent"] = (300, 400)
    assert not trial._weight_windows(wait, {}, sh)
    wait["adjacent"] = (200, 400)
    windows = trial._weight_windows(wait, {}, sh)
    assert windows == {"core": (-250, 750), "wait_tail": (-1600, 400)}
    wait["stability"] = (190, 400)
    windows = trial._weight_windows(wait, {}, sh)
    assert windows["sh_wait"] == (-925, 1325)
    c = SimpleNamespace(offset_ms=104, offset_min=100, offset_max=109)
    assert trial._covered(c, 744, windows["core"])
    assert not trial._covered(c, 745, windows["core"])
    assert not trial._covered(c, -249, windows["core"])


def test_ambiguous_lunch_edge_and_close_overlap_are_retained():
    c = SimpleNamespace(
        step=30,
        phase=0,
        wait_phase=0,
        delayed=False,
        joint=214,
        shift=0,
        offset_ms=214,
        offset_min=210,
        offset_max=219,
        native55=False,
    )
    windows = {"sh_prior": (0, 150)}
    spans = {"edge_1255": (0, 300)}
    slots = []
    trial._extra_lunch(c, spans, windows, slots)
    assert slots == [(46500, False, "sh_prior")]
    slots.clear()
    c.offset_min = 190
    trial._extra_lunch(c, spans, windows, slots)
    assert not slots
    c.offset_min = 210
    windows["sh_prior"] = (0, 211)
    trial._extra_lunch(c, spans, windows, slots)
    assert not slots
    windows["sh_prior"] = (0, 150)
    c.native55 = True
    trial._extra_lunch(c, spans, windows, slots)
    assert not slots


def test_sparse_lunch_requires_both_markets_and_keeps_existing_decisions():
    sh = pd.DataFrame({53: [False, False]})
    spans = {"prior_1255": (400, 800), "sz_1253": (1000, 1250)}
    assert "sh_sparse" not in trial._weight_windows({}, spans, sh)
    spans["sz_1253"] = (1000, 1200)
    windows = trial._weight_windows({}, spans, sh)
    assert windows["sh_sparse"] == (600, 7600)
    sh.loc[1, 53] = True
    assert "sh_sparse" not in trial._weight_windows({}, spans, sh)
    c = SimpleNamespace(
        step=30,
        phase=7,
        wait_phase=7,
        delayed=False,
        shift=7,
        joint=7754,
        offset_ms=754,
        offset_min=750,
        offset_max=759,
        native53=False,
    )
    slots = []
    trial._extra_lunch(c, spans, windows, slots)
    assert slots == [(46387, True, "sh_sparse")]
    trial._extra_lunch(c, spans, windows, slots)
    assert len(slots) == 1
    c.offset_min = 590
    slots.clear()
    trial._extra_lunch(c, spans, windows, slots)
    assert not slots


def test_reported_weight_only_applies_to_a_static_sz_repeat():
    frame = _frame([33960, 34020, 34080, 34140])
    frame["_row_source"] = "reported"
    old = frame.copy()
    quiet = pd.DataFrame({"seconds": []})
    for name, symbol, allow, expected in [
        ("stability", SYMBOL, False, 0),
        ("history", SYMBOL, True, 0),
        ("stability", "600001.SH", True, 0),
        ("stability", SYMBOL, True, 1),
    ]:
        prop = trial.Proposal(symbol, 0, 294, 0, False, ((34020, False, name),), allow)
        view, info = trial.apply(frame, quiet, quiet, symbol, prop)
        assert len(view) == len(frame) - expected
        assert info["reported_removed"] == expected
    pd.testing.assert_frame_equal(frame, old)
    assert (
        trial.apply(frame, pd.DataFrame({"seconds": [34018]}), quiet, SYMBOL, prop)[0]
        is frame
    )
    frame.loc[1, "volume"] = 1
    assert trial.apply(frame, quiet, quiet, SYMBOL, prop)[0] is frame


def test_midday_native_repeat_requires_unchanged_valid_raw_book():
    seconds = np.array([41402, 46260, 46380, 46380, 46500])
    book = {
        "bid_shares": np.array([[100, 0]] * 5),
        "totals_valid": np.ones((5, 2), dtype=bool),
    }
    assert not trial._lunch_repeat(book, seconds, 46260)
    assert trial._lunch_repeat(book, seconds, 46380)
    book["totals_valid"][2, 1] = False
    assert not trial._lunch_repeat(book, seconds, 46380)
    book["totals_valid"][2, 1] = True
    book["bid_shares"][3, 1] = 1
    assert not trial._lunch_repeat(book, seconds, 46380)


def test_weighted_native_lunch_is_opt_in_and_counted_despite_clock_label():
    c = SimpleNamespace(
        step=60,
        phase=0,
        wait_phase=0,
        joint=1194,
        shift=0,
        offset_ms=1194,
        delayed=False,
        native53=True,
        repeat53=False,
    )
    spans = {"sz_1253": (1000, 1194)}
    assert not trial._lunch_slots(c, spans, weighted=True)
    c.repeat53 = True
    assert not trial._lunch_slots(c, spans)
    slots = trial._lunch_slots(c, spans, weighted=True)
    assert slots == [(46380, False, "repeat_sz_1253")]
    frame = _frame([46320, 46380, 46440])
    view, info = _apply(frame, *slots)
    assert info == {"reported_removed": 1, "removed": 1, "added": 0}
    assert len(frame) == 3 and len(view) == 2


def test_uncertain_sz_front_edge_needs_all_cuts_and_no_conflicting_vote():
    c = SimpleNamespace(
        step=60,
        phase=0,
        wait_phase=0,
        joint=1044,
        shift=0,
        offset_ms=1044,
        offset_min=1040,
        offset_max=1049,
        delayed=False,
        native53=False,
    )
    windows = {"sh_prior": (400, 800), "sh_sparse": (600, 7600)}
    slots = []
    trial._extra_lunch(c, {"sz_1253": (1100, 1200)}, windows, slots)
    assert not slots
    trial._extra_lunch(c, {"sz_1253": (1000, 1200)}, windows, slots)
    assert slots == [(46380, False, "sz_edge")]


def _raw_book(*times):
    return {
        "time_ms": np.array(times, dtype=np.int64),
        "ask_shares": np.ones((len(times), 10)),
        "totals_valid": np.ones((len(times), 2), dtype=bool),
    }


def test_missing_terminal_requires_matching_first_later_packets():
    book = _raw_book(150000000, 150030000, 150200000, 150200000)
    assert tdx_close.terminal_gap(book)
    book["ask_shares"][-1, 9] = 2
    assert not tdx_close.terminal_gap(book)
    assert not tdx_close.terminal_gap(_raw_book(150000000))
    assert not tdx_close.terminal_gap(_raw_book(150000000, 150130000, 150200000))


def test_double_packets_need_brackets_and_every_valid_raw_field():
    book = _raw_book(150030000, 150030000, 150130000, 150130000, 150200000, 150200000)
    assert tdx_close.bracketed_count(book) == 2
    book["totals_valid"][3, 1] = False
    assert tdx_close.bracketed_count(book) == -1
    book["totals_valid"][3, 1] = True
    book["ask_shares"][2, 9] = 0
    assert tdx_close.bracketed_count(book) == -1
    for n in (0, 1):
        b = _raw_book(150030000, 150030000, *([150130000] * n), 150200000, 150200000)
        assert tdx_close.bracketed_count(b) == n
    assert tdx_close.bracketed_count(_raw_book(150030000, 150200000)) == -1


def _channel():
    df = pd.DataFrame(
        {
            "symbol": [f"{600000 + i}.SH" for i in range(105)],
            "channel": 12,
            "phase": 1,
            "wait_phase": 1,
            "delayed": 0,
            "offset_min": 220,
            "offset_ms": 224,
            "offset_max": 229,
            "delay_ms": 1050,
            "terminal_repeat": False,
            "bracketed_count": 0,
        }
    )
    df.loc[:4, ["phase", "wait_phase"]] = 0
    df.loc[:2, "bracketed_count"] = 2
    df.loc[:2, "terminal_repeat"] = True
    df.loc[5:6, "delay_ms"] = 770
    return df


@pytest.mark.parametrize(
    "key,i,value",
    [
        ("delay_ms", 6, 771),
        ("bracketed_count", 0, 1),
        ("bracketed_count", 4, -1),
        ("offset_min", 0, 199),
        ("offset_max", 4, 230),
        ("terminal_repeat", 0, False),
    ],
)
def test_channel_close_needs_majority_and_two_outside_witnesses(key, i, value):
    df = _channel()
    assert tdx_close.channel_close(df) == set(df.symbol.iloc[:5])
    df.loc[i, key] = value
    assert not tdx_close.channel_close(df)


def test_close_gap_support_is_market_specific():
    sh = (
        _channel()
        .iloc[:4]
        .assign(step=30, channel=[1, 2, 3, 4], terminal_gap=[False] * 3 + [True])
    )
    assert tdx_close.early_gaps(sh) == {sh.symbol.iloc[3]}
    sh.loc[2, ["step", "phase", "wait_phase"]] = [60, 30, 30]
    assert not tdx_close.early_gaps(sh)


def test_late_close_requires_prior_channels_and_shift_beyond_both_days():
    def session(delay):
        return pd.DataFrame(
            {"step": 30, "channel": np.repeat([1, 2, 3], 100), "delay_ms": delay}
        )

    old, recent, now = session(600), session(800), session(810)
    assert not tdx_close.late_close([recent, now])
    assert tdx_close.late_close([old, recent, now])
    assert not tdx_close.late_close([old, old, recent])
    assert not tdx_close.late_close([old, now, now])
    assert not tdx_close.late_close([recent, old, now.replace({"channel": {1: 4}})])
    now.loc[now.channel == 1, "delay_ms"] = 799
    assert not tdx_close.late_close([old, recent, now])


def test_terminal_omission_protects_reported_and_active_rows():
    frame = _frame([54000, 54030, 54090])
    frame.loc[2, "_row_source"] = "reported"
    assert _apply(frame, (54090, False, "late_clock"))[0] is frame
    slot = (54090, False, "late_repeat")
    view, info = _apply(frame, slot)
    assert view.seconds.tolist() == [54000, 54030] and info["reported_removed"] == 1
    assert _apply(frame, slot, orders=[54089])[0] is frame
    frame.loc[2, "price"] = 1
    assert _apply(frame, slot)[0] is frame


def test_linked_wait_lunch_veto_is_atomic():
    frame = _frame([33960, 34020, 34080, 34140, 46440, 46500, 46560])
    frame.loc[1, "_row_source"] = "reported"
    p = trial.Proposal(
        SYMBOL,
        0,
        294,
        0,
        False,
        ((46500, False, "repeat_joint_1255"), (34020, False, "wait_tail")),
        True,
    )
    quiet = pd.DataFrame({"seconds": []})
    view, info = trial.apply(frame, quiet, quiet, SYMBOL, p)
    assert set(frame.seconds) - set(view.seconds) == {34020, 46500}
    assert info["reported_removed"] == 2
    for when in (34001, 46501):
        view, info = trial.apply(
            frame, quiet, pd.DataFrame({"seconds": [when]}), SYMBOL, p
        )
        assert view is frame and not any(info.values())
    frame.loc[5, "price"] = 2
    assert trial.apply(frame, quiet, quiet, SYMBOL, p)[0] is frame


def test_wait_tail_requires_history_for_sh_and_all_tied_clock_fits():
    c = SimpleNamespace(
        step=30,
        phase=0,
        wait_phase=0,
        delayed=False,
        joint=294,
        mark=294,
        offset_ms=294,
        offset_min=290,
        offset_max=299,
        native55=False,
    )
    slots = []
    windows = {"wait_tail": (300, 2300), "joint_1255": (120, 200)}
    assert trial._wait_source(c, False, {}, windows, slots) is None and not slots
    assert trial._wait_source(c, True, {}, windows, slots) == "wait_tail"
    assert slots == [(46500, False, "joint_1255")]
    c.native55, c.repeat55 = True, False
    windows["wait_tail"] = (250, 2250)
    assert trial._wait_source(c, True, {}, windows, []) is None
    c.native55 = False
    c.offset_min = 199
    assert trial._wait_source(c, True, {}, windows, []) is None


def test_balanced_estimate_needs_full_interval_and_never_overrides():
    c = SimpleNamespace(
        step=60,
        phase=0,
        wait_phase=0,
        delayed=False,
        joint=444,
        shift=0,
        offset_ms=444,
        offset_min=440,
        offset_max=449,
        native55=True,
    )
    slots = []
    trial._extra_lunch(c, {}, {"balanced": (449, 520)}, slots)
    assert not slots
    w = {"balanced": (450, 520)}
    trial._extra_lunch(c, {}, w, slots)
    trial._extra_lunch(c, {}, w, slots)
    assert slots == [(46500, True, "balanced")]
