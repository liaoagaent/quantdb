"""Regression checks for the L1/L2 snapshot and comparison paths."""

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ashare_daily import l2  # noqa: E402
from ashare_daily.l2_ref import factor_2_10_liquidity as liquidity  # noqa: E402
from ashare_daily.l2_ref import factor_2_5_depth as depth  # noqa: E402
from ashare_daily.l2_ref import factor_2_6_order_flow as flow  # noqa: E402
from ashare_daily.l2_ref import moments  # noqa: E402
from audit_l1_l2 import _read_reference, compare, summarize  # noqa: E402


@pytest.mark.parametrize(
    "symbol,early,count,last,blank",
    [
        ("000001.SZ", 33246, 87, 46746, 2),
        ("000002.SZ", 33261, 89, 46761, 3),
        ("600001.SH", 33247, 178, 46777, 5),
        ("600002.SH", 33263, 180, 46793, 6),
    ],
)
def test_heartbeat_clock_and_volume(symbol, early, count, last, blank):
    frame = pd.DataFrame(
        {
            "seconds": [early, 41401, 45000, 46801, 53820, 54000, 54003.23, 54110],
            "volume": [0, 5, 0, 7, 8, 10, 0, 0],
            "bid_price1": [0, 2, 2, 3, 0, 4, 4, 4],
            "cum_volume": [0, 5, 5, 12, 20, 30, 30, 30],
        }
    )
    out = l2.prepare_snapshot_frame(frame, symbol, compressed=False)
    assert (out.seconds < 33300).sum() == blank
    lunch = out[out.seconds.between(41404, 46799)]
    assert len(lunch) == count
    assert lunch.seconds.iloc[-1] == last
    assert (lunch.bid_price1 == 2).all()
    assert (lunch.cum_volume == 5).all()
    assert out.volume.sum() == 30
    assert out.seconds.max() == 54000
    assert out.seconds.is_unique


@pytest.mark.parametrize(
    "previous,offset,expected",
    [(53998, 914, 54001), (53995, 914, 54001), (53999, 914, 54002), (53998, 4, 54002)],
)
def test_fractional_close_needs_both_clock_and_cadence(previous, offset, expected):
    frame = pd.DataFrame(
        {
            "seconds": [31516, previous, 54002.073, 54016],
            "cum_volume": [0, 400, 530, 530],
            "volume": [0, 400, 130, 0],
        }
    )
    out = l2.prepare_snapshot_frame(frame, "600001.SH", offset_ms=offset)
    assert out.loc[out.volume == 130, "seconds"].item() == expected
    assert out.volume.sum() == 530


def test_compressed_auction_heartbeat_not_a_second_print():
    frame = pd.DataFrame(
        {"seconds": [31510, 33901, 33910, 34000], "volume": [0, 12, 3, 8]}
    )
    out = l2.prepare_snapshot_frame(frame, "600001.SH")
    assert out.seconds.is_unique
    assert out.loc[out.seconds == 33940, "volume"].item() == 0
    assert out.volume.sum() == 23
    assert out.seconds.max() == 34000


def test_late_trading_clock_advances_lunch_count_without_moving_quotes():
    from ashare_daily.snapshot_clock import _lunch_grid

    early = _lunch_grid(30, 8, 234)
    late = _lunch_grid(30, 8, 249)
    assert len(early) == 178
    assert len(late) == 179
    assert np.array_equal(early, late[late != 46388])
    assert 46508 not in late
    assert np.array_equal(late, _lunch_grid(30, 8, 24, delayed=True))
    assert len(_lunch_grid(30, 3, 14, delayed=True)) == 177
    assert len(_lunch_grid(30, 15, 14, delayed=True)) == 180
    assert len(_lunch_grid(60, 6, 144, delayed=True)) == 87


def test_lunch_skips_late_repeats_and_preserves_cumulative_count():
    frame = pd.DataFrame(
        {
            "seconds": [33246, 41400, 46800],
            "volume": [0, 100, 100],
            "deal_count": [0, 24, 25],
        }
    )
    out = l2.prepare_snapshot_frame(frame, "000001.SZ", compressed=False)
    lunch = out[out.seconds.between(41404, 46799)]
    assert lunch.seconds.iloc[0] == 41466
    assert not lunch.seconds.isin([46386, 46506]).any()
    assert (lunch.volume == 0).all()
    assert (lunch.deal_count == 24).all()


def test_static_repeat_requires_unchanged_trade_count():
    frame = pd.DataFrame(
        {
            "seconds": [33258, 33900, 33978, 34038],
            "volume": [0, 300, 0, 0],
            "price": [0, 5, 5, 5],
            "deal_count": [0, 12, 12, 12],
        }
    )
    kwargs = {"compressed": False, "offset_ms": 100, "auction_gap_ms": (18000, 18200)}
    out = l2.prepare_snapshot_frame(frame, "000001.SZ", **kwargs)
    assert 33978 not in out.seconds.values
    frame.loc[2, "deal_count"] += 1
    out = l2.prepare_snapshot_frame(frame, "000001.SZ", **kwargs)
    assert 33978 in out.seconds.values


def test_sh_heartbeat_does_not_duplicate_late_real_quote():
    data = pd.DataFrame(
        {"seconds": [31513, 33302, 33314, 33345], "volume": [0, 1, 2, 3]}
    )
    out = l2.prepare_snapshot_frame(data, "600001.SH")
    assert 33313 not in out.seconds.values
    assert out.loc[out.seconds == 33314, "volume"].item() == 2
    assert out.loc[out.seconds == 33343, "volume"].item() == 0
    assert out.volume.sum() == 6


def test_bucket_vwap_uses_slice_sums():
    price = np.repeat([1.17, 5.19], 100)
    volume = np.arange(1.0, 201.0)
    amount = price * volume
    frame = pd.DataFrame(
        {
            "bucket": np.repeat([0, 300], 100),
            "price": price,
            "volume": volume,
            "amount": amount,
        }
    )
    bars = liquidity._vwap_bars(frame)
    for i, group in enumerate((slice(0, 100), slice(100, 200))):
        assert bars.amount.iloc[i] == amount[group].sum()
        assert bars.vwap.iloc[i] == amount[group].sum() / volume[group].sum()


def test_depth_recovery_counts_intervening_rows(monkeypatch):
    bid = np.array([1, 10, 1, 1, 10, 10, 10, 10, 10, 10, 10, 1])
    data = {"seconds": np.arange(len(bid)) + 35000}
    for i in range(1, 11):
        data[f"bid_price{i}"] = 15 - i
        data[f"ask_price{i}"] = 15 + i
        data[f"bid_vol{i}"] = bid
        data[f"ask_vol{i}"] = 10
    frame = pd.DataFrame(data)
    monkeypatch.setattr(depth, "load_snapshot", lambda _: frame)
    assert depth.compute("600001.SH")["micro_depth_recovery"] == (0 + 1 + 0) / 3


def test_module_failure_is_reported_and_context_cleared(monkeypatch):
    original = np.getbufsize()

    def broken(_):
        assert np.getbufsize() == 1 << 20
        raise ValueError("bad quote")

    mod = SimpleNamespace(__name__="depth", compute=broken)
    monkeypatch.setattr(l2, "_modules", lambda: [mod])
    with pytest.raises(RuntimeError, match="depth.*bad quote"):
        l2.compute_frames(pd.DataFrame({"price": [1]}), None, None, "000001.SZ")
    assert l2._hf.load_snapshot(None).empty
    assert np.getbufsize() == original


@pytest.mark.parametrize(
    "n,expected",
    [
        (49, "0x1.c66f69ade4d59p-3"),
        (512, "0x1.d21a7a7468c8fp-7"),
        (513, "0x1.eea278a1a5176p-7"),
        (775, "0x1.4dfddb39c9a93p-8"),
        (1023, "0x1.fc2fe33f192d7p-7"),
        (1024, "0x1.0f9cdf9743c7bp-6"),
        (1357, "0x1.addfabb241bbcp-10"),
    ],
)
def test_fused_products_at_block_boundaries(monkeypatch, n, expected):
    i = np.arange(n, dtype=float)
    x, y = i % 11, i**2 % 13
    assert moments.correlation(x, y) == float.fromhex(expected)
    cov = moments.covariance(x, y)
    monkeypatch.setattr(moments, "_native", None)
    assert moments.correlation(x, y) == float.fromhex(expected)
    assert moments.covariance(x, y) == cov


def test_invalid_and_constant_correlation():
    assert np.isnan(moments.correlation([1, 1], [1, 2]))
    assert np.isnan(moments.correlation([1, np.nan], [1, 2]))
    assert np.isnan(moments.covariance([1], [2]))
    assert moments.covariance([1, 1], [1, 2]) == 0


@pytest.mark.parametrize("reverse", [False, True])
def test_exchange_id_ties_use_decimal_text_without_mutating_feed(reverse):
    orders = pd.DataFrame(
        {
            "seconds": [1.0, 1.0, 1.0, 1.001, 2.0],
            "exch_order_id": [99, 100, 100, 1, 0],
            "volume": [1, 2, 3, 4, 5],
        }
    )
    if reverse:
        orders = orders.iloc[[3, 0, 1, 2, 4]]
    original = orders.copy()
    sorted_orders = flow._ordered_events(orders)
    assert sorted_orders.volume.tolist() == [2, 3, 1, 4, 5]
    pd.testing.assert_frame_equal(orders, original)
    legacy = orders.drop(columns="exch_order_id")
    assert flow._ordered_events(legacy) is legacy


def test_fused_line_fit_and_python_fallback(monkeypatch):
    pytest.importorskip("scipy")
    x = np.arange(51)
    y = ((x * 11 + 3) % 17) / 17.0
    original = y.copy()
    slope = moments.linear_slope(x, y)
    monkeypatch.setattr(moments, "_axpy", None)
    assert moments.linear_slope(x, y) == slope
    np.testing.assert_array_equal(y, original)
    assert slope.hex() == "0x1.63da0163da029p-10"
    assert np.isnan(moments.linear_slope([1, 1, 1], [2, 3, 4]))
    with pytest.raises(ValueError, match="paired"):
        moments.linear_slope(x, y[:-1])


def test_householder_update_keeps_the_product_residual(monkeypatch):
    x = np.array([1.0 + 2.0**-27])
    scale = 1.0 - 2.0**-27
    y = np.array([-1.0])
    for native in (moments._axpy, None):
        monkeypatch.setattr(moments, "_axpy", native)
        assert moments._update_tail(x, scale, y).item() == -(2.0**-54)
        assert y.item() == -1.0


def test_volume_moments_keep_sample_counts_and_skip_missing():
    assert np.isnan(moments.volume_moments([1, 2, np.nan])).all()
    assert moments.volume_moments([3, 3, np.nan, 3, 3]) == (0.0, 0.0)
    skew, kurt = moments.volume_moments([1, 2, 3])
    assert skew == 0.0 and np.isnan(kurt)
    assert moments.volume_moments([1, 2, np.nan, 3, 4]) == pytest.approx((0.0, -1.2))
    assert np.isnan(moments.realized_moments([0.0, 0.0], 0.0)).all()


def test_reference_scalar_power_rounding():
    import math

    if moments._power is math.pow:
        pytest.skip("VC++ 2013 scalar pow unavailable")
    j = np.arange(9)
    v = (246 * (j + 3) ** 4 + 101 * j) % 200000
    assert moments.volume_moments(v)[0].hex() == "0x1.8fd617b4ac39bp-1"
    r = ((125 * (j + 3) ** 4 + 101 * j) % 200000) / 173601.0 - 0.5
    skew, kurt = moments.realized_moments(r, (r * r).sum())
    assert skew.hex() == "-0x1.11f61260482e7p-1"
    assert kurt.hex() == "0x1.a20f5c87d252bp+0"


def test_roll_normalizes_current_returns_before_lagged_returns():
    prices = [
        9.27,
        9.64,
        9.12,
        9.56,
        9.82,
        9.87,
        9.26,
        9.29,
        9.55,
        9.35,
        9.65,
        9.18,
        9.15,
        9.04,
        9.42,
        9.19,
        9.26,
        9.82,
    ]
    deal = pd.DataFrame({"price": prices, "seconds": np.arange(len(prices))})
    assert liquidity._roll_spread(deal) == float.fromhex("0x1.3d2505cbd41e6p+0")
    assert np.isnan(liquidity._roll_spread(deal.assign(price=9.25)))


def test_delayed_grid_changes_the_session_end_cutoff():
    ts = [31500, *np.arange(33301, 33379, 3), 54001, 54060, 54090, 54120]
    frame = pd.DataFrame({"seconds": ts})
    for compressed in (True, False):
        out = l2.prepare_snapshot_frame(
            frame, "600001.SH", compressed=compressed, offset_ms=14
        )
        assert out.seconds.max() == 54060
        assert out.seconds.is_unique


def test_shift_across_open_suppresses_blank_and_advances_lunch_grid():
    ticks = [31529, *np.arange(33300, 33390, 3), 41400, 46800]
    frame = pd.DataFrame({"seconds": ticks, "volume": np.zeros(len(ticks))})
    for compressed in (True, False):
        out = l2.prepare_snapshot_frame(
            frame, "600001.SH", compressed=compressed, offset_ms=34
        )
        assert out.seconds[out.seconds < 33300].iloc[-1] == 33269
        lunch = out.seconds[(out.seconds > 41400) & (out.seconds < 46800)]
        assert len(lunch) == 179
        assert lunch.iloc[-1] == 46769


def test_shanghai_session_end_uses_real_closing_print():
    marks = [31520, 41396, 41399, 46802, 53999, 54002.243, 54020]
    frame = pd.DataFrame(
        {
            "seconds": marks,
            "price": [0, 1, 2, 3, 4, 5, 5],
            "volume": [0, 1, 1, 1, 1, 7, 0],
        }
    )
    result = l2.prepare_snapshot_frame(frame, "600001.SH").set_index("seconds")
    assert result.loc[41402, "price"] == 2
    assert result.loc[54002, "price"] == 5
    assert result.loc[54002, "volume"] == 7
    assert result.volume.sum() == 11
    assert result.index.is_unique
    raw = l2.prepare_snapshot_frame(frame, "600001.SH", compressed=False)
    assert not raw.seconds.isin([41402, 54002]).any()
    duplicate = pd.concat(
        [frame, pd.DataFrame([{"seconds": 54001, "price": 6, "volume": 7}])],
        ignore_index=True,
    )
    real = l2.prepare_snapshot_frame(duplicate, "600001.SH").set_index("seconds")
    assert real.loc[54001, "price"] == 6
    assert 54002 not in real.index
    assert real.volume.sum() == 11


def test_late_close_requires_a_trade_and_matching_clock():
    data = pd.DataFrame(
        {
            "seconds": [31520, 53999, 54003.023, 54020],
            "cum_volume": [0, 400, 530, 530],
        }
    )
    for volume, offset, included in [
        (530, 984, True),
        (400, 984, False),
        (530, 5, False),
    ]:
        data.loc[2, "cum_volume"] = volume
        snap = l2.prepare_snapshot_frame(data, "600001.SH", offset_ms=offset)
        assert (54002 in snap.seconds.values) == included
        assert snap.seconds.is_unique
        if included:
            assert snap.set_index("seconds").at[54002, "cum_volume"] == 530


def test_shanghai_preopen_cutoff_and_static_auction_clock():
    ticks = np.arange(33302, 33362, 3)
    frame = pd.DataFrame({"seconds": [31507, *ticks, 33910, 34198, 34202, 34232]})
    early = l2.prepare_snapshot_frame(frame, "600001.SH", offset_ms=504)
    late = l2.prepare_snapshot_frame(frame, "600001.SH", offset_ms=564)
    assert 33127 not in early.seconds.values
    assert 33127 in late.seconds.values
    assert 33937 in late.seconds.values
    assert 33938 not in late.seconds.values
    assert 34208 in late.seconds.values
    assert 34207 not in late.seconds.values


def test_first_print_preempts_delayed_heartbeat_at_both_opens():
    ticks = np.arange(33302, 33362, 3)
    frame = pd.DataFrame(
        {"seconds": [31510, *ticks, 34201, 34205, 41402, 46801, 46805]}
    )
    out = l2.prepare_snapshot_frame(frame, "600001.SH", offset_ms=4)
    assert out.seconds[out.seconds.between(34200, 34205)].tolist() == [34201, 34205]
    assert out.seconds[out.seconds.between(46800, 46805)].tolist() == [46801, 46805]


def test_weighted_depth_keeps_missing_level_positions():
    # Two valid levels (1 and 3) give sample covariance -2, variance 1.
    prices = np.array([[10, 0, 8], [11, 0, 0]], dtype=float)
    sizes = np.array([[100, 30, 300], [10, 0, 0]], dtype=float)
    assert moments.depth_slope(prices, sizes) == -2
    assert np.isnan(moments.depth_slope(prices[1:], sizes[1:]))


def test_count_types_and_strict_missing_values():
    counts = pd.DataFrame(dict.fromkeys(l2.INTEGER_COLUMNS, [1.0, 0.0]))
    l2.align_count_types(counts)
    assert (counts.dtypes == "int64").all()
    counts["micro_jump_flag"] = [1.5, 0.0]
    with pytest.raises(TypeError):
        l2.align_count_types(counts)
    expected = pd.DataFrame({"x": [1.0, np.nan, np.nan, 2.0]})
    actual = pd.DataFrame({"x": [np.nextafter(1.0, 2.0), np.nan, 2.0, np.nan]})
    stats = compare(actual, expected).loc["x"]
    assert stats.different == 3
    assert stats.one_sided_null == 2
    assert stats["abs_gt_1e-9"] == 0
    with pytest.raises(ValueError, match="symbol"):
        compare(actual.iloc[::-1], expected)


def test_audit_rejects_local_build_but_warns_on_replaced_partition(tmp_path):
    path = tmp_path / "data.parquet"
    sidecar = tmp_path / "provenance.json"
    frame = pd.DataFrame({"value": [1.0]})
    frame.to_parquet(path)
    meta = {"source": "self_built_ashare_daily"}
    sidecar.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="self-built"):
        _read_reference(path)
    meta["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    sidecar.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="Self-built"):
        _read_reference(path)
    updated = frame + 1
    updated.to_parquet(path)
    with pytest.warns(UserWarning, match="Stale provenance"):
        pd.testing.assert_frame_equal(_read_reference(path), updated)
    updated.attrs["source"] = meta["source"]
    updated.to_parquet(path)
    with pytest.raises(ValueError, match="Self-built"):
        _read_reference(path)


def test_summary_never_counts_rounding_or_dtype_differences_as_exact():
    target = pd.DataFrame({"same": [1.0], "typed": [1], "rounded": [1.0]})
    result = target.assign(typed=1.0, rounded=np.nextafter(1.0, 2.0))
    stats = compare(result, target).assign(date="20261218", source="img")
    row = summarize(stats).iloc[0]
    assert row.fields == row.cells == 3
    assert row.exact_fields == row.different == row.dtype_diff == 1
    assert row.abs_gt_1e_9 == 0
