"""Residual shares must be justified by events, book totals and reported lots."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ashare_daily import book_replay as replay  # noqa: E402


def test_sz_interval_requires_all_reports_and_enough_evidence():
    marks = np.arange(34200000, 34503000, 3000)
    times = np.column_stack([marks + 40, marks + 50]).ravel()
    states = np.arange((len(times) + 1) * 3).reshape(-1, 3)
    raw = states[1::2].copy()
    assert replay._sz_clock_interval(times, marks, raw, states, 44) == (40, 50)
    assert replay._sz_clock_interval(times, marks[:99], raw[:99], states, 44) is None
    raw[-1, 1] += 1
    assert replay._sz_clock_interval(times, marks, raw, states, 44) is None


def test_sz_equal_totals_still_require_exact_neighbors_and_stable_cuts(monkeypatch):
    monkeypatch.setattr(replay, "_sz_clock_interval", lambda *args: (40, 50))
    snap = pd.DataFrame(
        {
            f"{s}_{k}{j}": [0.0, 0.0]
            for s in ("bid", "ask")
            for k in ("price", "vol")
            for j in range(1, 11)
        }
    )
    snap["bid_price1"] = [1.0, 1.1]
    snap["bid_vol1"] = 100
    snap["ask_price1"] = 1.2
    snap["ask_vol1"] = 20
    sides = (
        (
            np.array([0, 2, 3]),
            np.array([10000, 10000, 11000]),
            np.array([100, -100, 100]),
        ),
        (np.array([1]), np.array([12000]), np.array([20])),
    )
    states = np.tile([0, 100, 20], (5, 1))

    def cuts(last=40, existing=(), start=34200000):
        times = start + np.array([-10, -5, 3040, 3000 + last])
        return replay._verified_sz_cuts(
            snap,
            times,
            np.array([start, start + 6000]),
            44,
            states,
            states[:2],
            sides,
            existing,
        )

    assert cuts() == [(0, 34203, 4)]
    assert not cuts(45)
    assert not cuts(existing={34203})
    assert not cuts(start=41394000)
    assert not cuts(start=53817000)
    def longer(first, second, duration):
        start = 34200000
        times = start + np.array([-10, -5, first, second])
        return replay._verified_sz_cuts(
            snap, times, np.array([start, start + duration]), 44,
            states, states[:2], sides, (),
        )

    assert longer(6010, 6040, 9000) == [(0, 34206, 4)]
    assert longer(3010, 3040, 12000) == [(0, 34203, 4)]
    assert not longer(3010, 6040, 9000)  # Two slots contain events.
    assert not longer(3045, 6040, 9000)  # Unstable earlier cut.
    assert not longer(3010, 3040, 60000)  # Stale native book.
    assert not longer(3010, 3040, 11000)  # Off-grid endpoint.
    snap.loc[1, "ask_vol10"] = 1
    assert not cuts()


def test_visible_multilevel_replacement_needs_count_and_price_evidence():
    snap = pd.DataFrame({f"bid_price{i}": [float(11-i)] for i in range(1, 11)})
    empty = (np.array([], dtype=int),) * 3

    def observed(px, qty):
        events = np.arange(len(px)), np.array(px) * 10000, np.array(qty)
        return replay._visible_count_change(snap, 0, [events, empty], 0, len(px))

    assert observed([9, 9, 8, 8, 9], [-100, -100, -200, 200, 200])
    assert not observed([9, 9, 8, 8, 9], [-100, -100, -200, 100, 300])
    assert not observed([9, 9, 11, 11, 9], [-100, -100, -200, 200, 200])
    assert not observed([9, 9, 8, 8, 9, 8], [-100, -100, -200, 100, 200, 100])
    assert not observed([9, 9, 9, 9, 9], [-100, -100, -200, 200, 200])


def test_cut_matches_all_totals_then_nearest_position():
    states = np.array([[0, 0, 0], [0, 320, 0], [0, 320, 100], [0, 320, 0]])
    raw = np.array([[0, 320, 0], [0, 320, 0], [0, 320, 100], [1, 320, 100]])
    cut, ok = replay._locate(states, raw, np.array([0, 3, 1, 2]))
    assert cut.tolist() == [1, 3, 2, 2]
    assert ok.tolist() == [True, True, True, False]


def test_equal_message_distances_use_time_to_valid_interval():
    states = np.array([[0, 0, 0], [0, 400, 448], [0, 400, 433], [0, 400, 448]])
    times = np.array([0, 830, 1090])
    marks = np.array([840, 960, 1084])
    cut, ok = replay._locate(
        states,
        np.tile(states[1], (3, 1)),
        times.searchsorted(marks, "right"),
        times=times,
        quote_ms=marks,
    )
    assert ok.all()
    assert cut.tolist() == [1, 1, 3]


@pytest.mark.parametrize("ask_lots,expected", [(300, 257), (400, 457)])
def test_equal_totals_require_both_sides_to_validate(ask_lots, expected):
    # A 200-share cancellation and replacement restore the total but move
    # shares from price 101 to 100. Only the later cut fits the reported bid.
    states = np.array(
        [[0, 0, 0], [0, 457, 0], [0, 457, 320], [0, 257, 320], [0, 457, 320]]
    )
    bid = (np.array([0, 2, 3]), np.array([101, 101, 100]), np.array([457, -200, 200]))
    ask = (np.array([1]), np.array([102]), np.array([320]))
    bid_at_cut = np.array([[457, 0]])
    books = [
        (np.array([[101, 100]]), np.array([[200, 200]]), bid_at_cut),
        (np.array([[102]]), np.array([[ask_lots]]), np.array([[320]])),
    ]
    replay._resolve_ties(
        states,
        states[[2]],
        np.array([2]),
        np.array([2]),
        np.array([True]),
        [bid, ask],
        books,
    )
    assert bid_at_cut[0, 0] == expected


def test_sh_resting_remainder_and_cancel():
    # An active fill before the new order is already excluded from size 357.
    tck = pd.DataFrame({"buy_order_id": [7, 7, 7, 7], "order_type_or_side": [48] * 4})
    events = replay._events(
        tck,
        True,
        np.array([False, True, False, False]),
        np.ones(4, bool),
        np.array([101, 102, 101, 0]),
        np.array([200, 357, 112, 245]),
    )
    got = replay._depth(events, np.full((4, 1), 102), np.arange(1, 5), 5)
    assert got.ravel().tolist() == [0, 357, 245, 0]


def test_sz_order_sequence_repairs_both_sides_without_changing_trades():
    # The buy was tagged with an old sell ID, and the sell has two IDs.
    # The execution and cancellation still refer to the real sequences.
    tck = pd.DataFrame(
        {
            "seq": [12, 15, 16, 17],
            "order_type_or_side": [50, 50, 48, 48],
            "exec_type_or_side": [66, 83, 48, 67],
            "buy_order_id": [0, 12, 12, 12],
            "sell_order_id": [9, 13, 15, 0],
        }
    )
    new = np.array([True, True, False, False])
    before = tck.copy()
    for bid, remaining in [(True, [251, 251, 200, 0]), (False, [0, 158, 107, 107])]:
        events = replay._events(
            tck,
            bid,
            new,
            np.ones(4, bool),
            np.array([101, 101, 101, 0]),
            np.array([251, 158, 51, 200]),
        )
        got = replay._depth(events, np.full((4, 1), 101), np.arange(1, 5), 5)
        assert got.ravel().tolist() == remaining
    pd.testing.assert_frame_equal(tck, before)
    tck["order_type_or_side"] = 48
    assert replay._parent_ids(tck, True, new).tolist() == [0, 12, 12, 12]
    assert replay._parent_ids(tck, False, new).tolist() == [9, 13, 15, 0]


@pytest.mark.parametrize("protection", [0, 95])
def test_sz_market_remainder_uses_last_immediate_fill(protection):
    tck = pd.DataFrame(
        {
            "time_ms": [93000100] * 3 + [93000400, 93000500],
            "sell_order_id": [7] * 5,
            "order_type_or_side": [49, 48, 48, 48, 48],
            "exec_type_or_side": [83, 48, 48, 48, 67],
        }
    )
    events = replay._events(
        tck,
        False,
        np.array([True, False, False, False, False]),
        np.ones(5, bool),
        np.array([protection, 103, 102, 101, 0]),
        np.array([300, 100, 54, 46, 100]),
    )
    levels = np.array([[101, 102, 103]] * 3)
    got = replay._depth(events, levels, np.array([3, 4, 5]), 6)
    assert got.tolist() == [[0, 146, 0], [0, 100, 0], [0, 0, 0]]


def test_sz_no_immediate_execution_keeps_order_price():
    tck = pd.DataFrame(
        {
            "time_ms": [93000100, 93000200, 93000300],
            "buy_order_id": [7, 7, 7],
            "order_type_or_side": [49, 48, 48],
            "exec_type_or_side": [66, 48, 67],
        }
    )
    events = replay._events(
        tck,
        True,
        np.array([True, False, False]),
        np.ones(3, bool),
        np.array([0, 102, 0]),
        np.array([300, 40, 260]),
    )
    assert events[1].tolist() == [0, 0, 0]


@pytest.mark.parametrize("protection", [0, 95])
def test_sz_own_best_uses_live_price_even_after_parent_cancel(protection):
    tck = pd.DataFrame(
        {
            "sell_order_id": [1, 2, 3, 2, 3],
            "order_type_or_side": [50, 50, 85, 48, 48],
        }
    )
    events = replay._events(
        tck,
        False,
        np.array([True, True, True, False, False]),
        np.ones(5, bool),
        np.array([104, 102, protection, 0, 0]),
        np.array([300, 200, 151, 200, 51]),
    )
    got = replay._depth(events, np.array([[102, 104]] * 3), np.array([3, 4, 5]), 6)
    assert got.tolist() == [[351, 300], [151, 300], [100, 300]]


def test_auction_uses_only_qualifying_orders_at_each_cut():
    events = np.arange(4), np.array([100, 102, 104, 104]), np.array([52, 53, 54, -12])
    prices = np.array([102, 100, 103])
    cuts = np.array([4, 2, 3])
    assert replay._auction(events, prices, cuts, True).tolist() == [95, 105, 54]
    assert replay._auction(events, prices, cuts, False).tolist() == [105, 52, 105]


def test_count_change_needs_a_visible_price_and_unchanged_book():
    marks = np.array([34200000, 34206000])
    times = 34200000 + np.array([500, 700, 1500])
    states = np.array([[0, 500, 400], [0, 400, 400], [0, 300, 400], [0, 500, 400]])
    new = np.array([False, False, True])
    raw = states[[0, 3]]
    books = [(np.array([[120, 119], [120, 119]]), None, None)]

    def cuts(prices):
        bid = (np.arange(3), np.array(prices), np.array([-100, -100, 200]))
        return replay._missing_sz_cuts(times, marks, 0, states, raw, new, [bid], books)

    assert cuts([120, 120, 120]) == [(0, 34203, None)]
    assert not cuts([118, 118, 118])
    assert not cuts([120, 120, 119])
    assert not cuts([0, 0, 0])


def test_changed_quote_requires_matching_neighbors_and_quiet_boundary():
    marks = np.array([34200000, 34206000])
    times = 34200000 + np.array([500, 4000])
    states = np.array([[0, 200, 300], [100, 100, 200], [100, 100, 250]])
    raw = states[[0, 2]]

    def cuts():
        return replay._missing_sz_cuts(
            times, marks, 0, states, raw, np.array([False, True]), [], []
        )

    assert cuts() == [(0, 34203, 1)]
    raw[1, 1] += 1
    assert not cuts()
    raw[1, 1] -= 1
    times[0] = 34202990
    assert not cuts()
    times[0] = 34200500
    times[1] = 34203010
    assert not cuts()


def test_rebuild_gap_preserves_cumulative_prints_and_only_live_levels():
    snap = pd.DataFrame({"seconds": [34200], "cum_volume": [0], "price": [10.0]})
    bid = (
        np.array([0, 1, 3]),
        np.array([98000, 99000, 99000]),
        np.array([50, 120, -100]),
    )
    ask = (
        np.array([2, 3, 4]),
        np.array([101000, 101000, 102000]),
        np.array([200, -100, 300]),
    )
    trade = np.array([False, False, False, True, False])
    price = np.array([98000, 99000, 101000, 100000, 102000])
    states = np.zeros((6, 3), dtype=int)
    states[4:, 0] = 100
    row = replay._restore_quote(snap, 0, 34203, 4, [bid, ask], states, trade, price)
    assert (row["price"], row["cum_volume"]) == (10.0, 100)
    assert (row["bid_price1"], row["bid_vol1"], row["bid_vol2"]) == (9.9, 20, 50)
    assert (row["ask_price1"], row["ask_vol1"], row["ask_vol2"]) == (10.1, 100, 0)
    assert snap.cum_volume.item() == 0
    bid[2][2] = -121
    assert (
        replay._restore_quote(snap, 0, 34203, 4, [bid, ask], states, trade, price)
        is None
    )


def test_clock_fit_uses_last_included_and_first_excluded_trade():
    marks = np.array([34200000, 34203000, 34206000])
    trades = np.array([34200140, 34200150, 34203100, 34203200])
    # The third mark reports an unmatched feed total and gets no vote.
    assert (
        replay.clock_offset(
            trades, np.array([20, 50, 150, 170]), marks, np.array([20, 150, 999])
        )
        == 144
    )


@pytest.mark.parametrize(
    "extra,total,expected",
    [(0, 0, [240, 240, 0, 180]), (10, 0, None), (0, 1, None)],
)
def test_auction_retry_requires_unique_quantities_and_same_trade_total(
    extra, total, expected
):
    # The last sell exceeds the published imbalance. An earlier cut fits,
    # unless an intervening odd lot leaves two plausible residuals.
    bid = (np.array([0]), np.array([103]), np.array([240]))
    ask = (np.array([1, 2, 3]), np.array([101, 102, 102]), np.array([420, extra, 300]))
    result = replay._nearby_auction(
        [bid, ask],
        102,
        (240, 720 + extra),
        4,
        np.array([0, 100, 970, 990]),
        1000,
        np.zeros(5, dtype=int),
        total,
        np.array([200, 200, 0, 100]),
    )
    if expected is None:
        assert result is None
    else:
        assert result.tolist() == expected


def test_auction_clock_band_never_discards_print_or_quote_change():
    t = [33256, 33916, 33946, 33976, 34006]
    data = pd.DataFrame(
        {
            "seconds": t,
            "bid_price1": [0, 11, 11, 11, 11],
            "bid_vol1": [0, 100, 100, 100, 100],
            "volume": [0] * 5,
        }
    )
    from ashare_daily.snapshot_clock import prepare_snapshot_frame

    def has_repeat(frame, offset=180, gap=(16100, 18250)):
        snap = prepare_snapshot_frame(
            frame, "600001.SH", compressed=False, offset_ms=offset, auction_gap_ms=gap
        )
        return 33976 in snap.seconds.values

    assert not has_repeat(data)
    assert has_repeat(data, gap=None)
    assert has_repeat(data, gap=(57500, 59700))
    assert has_repeat(data.assign(deal_count=[0, 0, 0, 1, 0]))
    assert has_repeat(data.assign(amount=[0, 0, 0, 11, 0]))
    assert has_repeat(data, 70)
    assert has_repeat(data.assign(volume=[0, 0, 0, 12, 0]))
    assert has_repeat(data.assign(cum_volume=[0, 50, 50, 60, 60]))
    assert has_repeat(data.assign(bid_vol1=[0, 100, 100, 103, 100]))


def test_auction_gap_is_scoped_to_the_market_heartbeat_period():
    from ashare_daily.snapshot_clock import _in_auction_gap

    gap = (57500, 59700)
    assert _in_auction_gap(30, 27, False, 500, gap)
    assert _in_auction_gap(30, 27, True, 10, gap)
    assert not _in_auction_gap(60, 27, False, 500, gap)
    assert _in_auction_gap(60, 57, False, 500, gap)
    assert not _in_auction_gap(30, 29, False, 700, gap)
    assert not _in_auction_gap(30, 29, False, None, gap)
    with pytest.raises(ValueError, match="auction gap"):
        _in_auction_gap(30, 27, False, 500, (100, 100))


def test_overlay_rejects_undated_compact_rows():
    from build_l2_elths import _overlay_elths_on_img

    frame = pd.DataFrame({"seconds": [34200, 34203], "price": [10, 11]}, index=[1, 4])
    for side in ("bid", "ask"):
        for i in range(1, 11):
            frame[f"{side}_price{i}"] = 10.0
            frame[f"{side}_vol{i}"] = 189
    rows = [
        {"time": "09:30:00", "price": 10.05, "bids": [(10, 123)], "asks": [(10.1, 234)]}
    ]
    out = _overlay_elths_on_img(frame, rows)
    assert out.price.tolist() == [10, 11]
    assert out.bid_vol1.tolist() == [189, 189]
    assert out.ask_vol1.tolist() == [189, 189]
    assert out.ask_price1.tolist() == [10, 10]
    assert out.bid_vol2.tolist() == [189, 189]


def test_recovery_checks_lots_and_never_changes_price_or_trade_volume(monkeypatch):
    tck = pd.DataFrame(
        {
            "buy_order_id": [1, 0, 1, 1],
            "sell_order_id": [0, 2, 2, 2],
            "rec_type": [0, 0, 1, 1],
            "exec_type_or_side": [66, 83, 48, 48],
            "price": [10.0, 10.1, 10.0, 10.0],
            "volume_shares": [587, 788, 100, 100],
            "order_type_or_side": [50, 50, 48, 48],
        }
    )
    img = pd.DataFrame(
        {
            "total_volume_shares": [100, 100],
            "total_bid_volume_shares": [487, 487],
            "total_ask_volume_shares": [688, 688],
        }
    )
    snap = pd.DataFrame({"seconds": [34200.0, 34203.0], "cum_volume": [100, 100]})
    for side in ["bid", "ask"]:
        for i in range(1, 11):
            snap[f"{side}_price{i}"] = 0.0
            snap[f"{side}_vol{i}"] = 0.0
    snap["bid_price1"] = 10.0
    snap["ask_price1"] = 10.1
    snap["bid_vol1"] = [400.0, 300.0]
    snap["ask_vol1"] = 600.0
    replay.recover_shares(
        snap, tck, img, np.array([34100.0, 34101.0, 34200.1, 34204.0])
    )
    assert snap.bid_vol1.tolist() == [487.0, 300.0]
    assert snap.ask_vol1.tolist() == [688.0, 688.0]
    assert snap.bid_price1.tolist() == [10.0, 10.0]
    assert snap.cum_volume.tolist() == [100, 100]

    # Even a matching replay must never overwrite an exact source observation.
    for side in ("bid", "ask"):
        for i in range(1, 11):
            img[f"{side}_shares_valid_{i}"] = False
    img["bid_shares_valid_1"] = [True, False]
    snap["bid_vol1"] = [465.0, 400.0]
    replay.recover_shares(
        snap, tck, img, np.array([34100.0, 34101.0, 34200.1, 34204.0])
    )
    assert snap.bid_vol1.tolist() == [465.0, 487.0]

    for side in ("bid", "ask"):
        for i in range(1, 11):
            img[f"{side}_shares_valid_{i}"] = True
    monkeypatch.setattr(
        replay, "_recover_lots", lambda *args: pytest.fail("replayed exact sizes")
    )
    calls = []
    monkeypatch.setattr(
        replay, "_missing_sz_cuts", lambda *args: calls.append(args[2]) or []
    )
    prior = snap.copy()
    offset = replay.recover_shares(
        snap, tck, img, np.array([34100.0, 34101.0, 34200.1, 34204.0]), sz_updates=[]
    )
    assert offset is not None and calls == [offset]
    pd.testing.assert_frame_equal(prior, snap)
