"""Checks for independent daily replay, panel alignment and cross-sectional weights."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ashare_daily import l1  # noqa: E402
import audit_l1_formulas as audit  # noqa: E402
import audit_l1_market_axis as market  # noqa: E402


def test_market_average_preserves_historical_slots_without_prices_or_future_leak():
    day = pd.Timestamp("2026-12-24")
    dates = pd.bdate_range(end=day, periods=76)
    codes = [f"{i:06d}.SZ" for i in range(1, 259)]
    returns = pd.Series(np.random.default_rng(13).normal(size=258), index=codes)
    original = returns.copy()
    # All sessions are present. Only the stock at position -75 is in range.
    simple = pd.DataFrame({"time": dates, "symbol": codes[0], "close": 5.0})
    extra = pd.DataFrame(
        {
            "time": [dates[0], dates[1], dates[2], day + pd.Timedelta(days=1)],
            "symbol": ["600001.SH", "600002.SH", "920001.BJ", "600003.SH"],
            "close": [5.0, 1000.0, 0.1, 0.2],
        }
    )
    history = pd.concat([simple, extra], ignore_index=True).sample(
        frac=1, random_state=4
    )
    padded = returns.reindex(codes + ["600002.SH"])
    assert l1._market_return_mean(returns, history, day) == padded.mean()
    assert l1._market_return_mean(returns, history, day, sessions=1) == returns.mean()
    assert (
        l1._market_return_mean(returns, history, day, sessions=76)
        == returns.reindex(codes + ["600001.SH", "600002.SH"]).mean()
    )
    pd.testing.assert_series_equal(returns, original, check_exact=True)
    with pytest.raises(ValueError, match="positive"):
        l1._market_return_mean(returns, history, day, sessions=0)


def test_reduction_check_rejects_noncomparable_prices_and_stocks():
    returns = pd.Series([0.01, 0.03, 0.07, 0.12], index=list("abcd"))
    groups = pd.Series(["A", "A", "B", "B"], index=returns.index)
    avg = groups.map(returns.groupby(groups).mean())
    panel = pd.DataFrame({"day": returns})
    ref = pd.DataFrame(
        {
            "mom_ret_20d": market.clip(returns),
            "ind_strength_20": market.clip(returns - avg),
            "ind_relative_momentum_20": market.clip(avg - returns.mean()),
        }
    )
    check = market.evaluate(returns, groups, panel, ref, [1])
    assert [r["different"] for r in check] == [0, 0]
    missing = market.evaluate(returns, groups, panel, ref.iloc[:-1], [1])
    assert missing == [{"status": "unmatched_universe"}]
    ref.loc["b", "mom_ret_20d"] = np.nextafter(0.03, 1.0)
    mismatch = market.evaluate(returns, groups, panel, ref, [1])
    assert mismatch == [{"status": "unmatched_returns"}]


def test_local_concept_replay_hashes_only_consumed_pairs(tmp_path, monkeypatch):
    data = pd.DataFrame(
        {
            "SectorType": ["概念板块", "概念板块", "行业板块", "概念板块"],
            "SectorCode": ["880735.SH", "880524.SH", "881201.SH", "880524.SH"],
            "Symbol": ["000001.SZ", "600001.SH", "600002.SH", "600001.SH"],
        }
    )
    monkeypatch.setattr(audit, "build_sector_members", lambda tdx_root: data)
    pairs, digest = audit._local_concepts(tmp_path)
    assert pairs.Symbol.tolist() == ["600001.SH", "000001.SZ"]
    data = data.iloc[[1, 0]]
    assert audit._local_concepts(tmp_path)[1] == digest
    data = data.iloc[:1]
    assert audit._local_concepts(tmp_path)[1] != digest
    data = data.iloc[:0]
    with pytest.raises(ValueError, match="No concept members"):
        audit._local_concepts(tmp_path)


def test_only_single_unlisted_flat_0931_stock_is_a_placeholder(tmp_path):
    history = pd.DataFrame({"symbol": ["600002.SH"], "close": [3.0]})
    day = "20261222"
    path = tmp_path / "1_kline_data/min1_kline" / f"dt={day}" / "data.parquet"
    assert l1._opening_placeholders(tmp_path, day, history).empty
    path.parent.mkdir(parents=True)
    data = pd.DataFrame(
        {
            "symbol": [
                "600001.SH",
                "600002.SH",
                "000001.SH",
                "000003.SZ",
                "000004.SZ",
                "000005.SZ",
                "000006.SZ",
                "000006.SZ",
                "920001.BJ",
            ],
            "time": pd.Timestamp("2026-12-22 09:31"),
            "volume": 0,
            "amount": 0.0,
            "open": 7.23,
            "high": 7.23,
            "low": 7.23,
            "close": 7.23,
        }
    )
    data.loc[3, "volume"] = 100
    data.loc[4, "high"] = 7.24
    data.loc[5, "time"] += pd.Timedelta(minutes=1)
    data.to_parquet(path, index=False)
    extra = l1._opening_placeholders(tmp_path, day, history)
    assert extra.symbol.tolist() == ["600001.SH"]
    assert extra.close.tolist() == [7.23]


@pytest.mark.parametrize("has_index", [True, False])
def test_benchmark_uses_its_own_calendar_before_gathering(
    tmp_path, monkeypatch, has_index
):
    days = pd.bdate_range("2024-01-01", periods=255)
    px = np.arange(1, 256, dtype=float)
    close = pd.DataFrame({"trading": px, "suspended": px}, index=days)
    close.loc[days[-3:], "suspended"] = np.nan
    close.loc[days[-1], "suspended"] = px[-1]
    if has_index:
        path = tmp_path / "index.parquet"
        path.touch()
        monkeypatch.setattr(l1, "partition_path", lambda *args: path)
        prices = iter(px[-250:])
        monkeypatch.setattr(
            pd,
            "read_parquet",
            lambda *args, **kw: pd.DataFrame(
                {"symbol": ["000905.SH"], "close": [next(prices)]}
            ),
        )
    market = l1._benchmark_returns(tmp_path, close)
    assert market.index.equals(days)
    assert market.iloc[:6].isna().all().all()
    assert market.iloc[6, 0] == px[6] / px[5] - 1
    gathered = l1._compact_history((close,) * 5 + (market,))[-1]
    assert gathered.count().tolist() == [249, 247]
    assert gathered.iloc[-1, 1] == px[-1] / px[-2] - 1


def test_compact_history_keeps_shares_and_market_on_their_bar_dates():
    price = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [7.0, 8.0, np.nan, 10.0]})
    shares = pd.DataFrame(
        {"a": [11.0, 22.0, 33.0, 44.0], "b": [55.0, 66.0, 77.0, 88.0]}
    )
    market = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [1.0, 2.0, 3.0, 4.0]})
    data = l1._compact_history((price,) * 5 + (shares, market), size=3)
    assert data[3]["a"].tolist() == [2.0, 3.0, 4.0]
    assert data[3]["b"].tolist() == [7.0, 8.0, 10.0]
    assert data[5]["b"].tolist() == [55.0, 66.0, 88.0]
    assert data[6]["b"].tolist() == [1.0, 2.0, 4.0]
    assert np.isnan(price.b.iloc[2])


def test_caps_are_per_column_and_do_not_touch_market_values_or_ranks():
    values = np.arange(102, dtype=float)
    df = pd.DataFrame(
        dict.fromkeys(
            (
                "turn_1",
                "mom_ma_gap_5",
                "amount",
                "fun_mv_rank",
                "fun_value_zscore",
                "ind_crowding_20",
                "ind_volume_ratio_20",
            ),
            values,
        )
    )
    df.loc[0, "mom_ma_gap_5"] = np.nan
    l1._clip_cross_section(df)
    assert df.turn_1.iloc[0] == 1.01
    assert df.ind_volume_ratio_20.iloc[-1] == 99.99
    assert np.isnan(df.mom_ma_gap_5.iloc[0])
    assert df.mom_ma_gap_5.iloc[1] == 2
    for key in ("amount", "fun_mv_rank", "fun_value_zscore", "ind_crowding_20"):
        np.testing.assert_array_equal(df[key], values)


def test_tck_net_uses_print_side_on_ties_and_excludes_cancels(monkeypatch):
    tape = {
        "exec_type_or_side": [66, 83, 67, 80, 66, 83, 66],
        "rec_type": [1, 1, 1, 1, 0, 1, 1],
        "buy_order_id": [2, 3, 0, 0, 0, 8, 1],
        "sell_order_id": [2, 3, 0, 0, 0, 7, 2],
        "price": [10.0, 20.0, 30.0, 30.0, 30.0, 8.0, 9.0],
        "volume_shares": [300, 100, 100, 100, 100, 200, 100],
    }

    def read(_):
        return {"symbol": "600001.SH"}, {k: np.array(v) for k, v in tape.items()}

    monkeypatch.setattr(audit.l2_io, "read_colbin", read)
    old = np.getbufsize()
    assert audit._net_flow("sample") == ("600001.SH", 0.17)
    assert np.getbufsize() == old
    tape["rec_type"] = [0] * 7
    with pytest.raises(ValueError, match="no usable trades"):
        audit._net_flow("sample")


def test_end_of_day_refresh_uses_actual_prints_for_both_ranks(tmp_path):
    symbols = ["600001.SH", "600002.SH", "000001.SZ"]
    day = "20261225"
    folder = tmp_path / "2_base_sector"
    inst = folder / "instrument_detail/instrument_list.parquet"
    inst.parent.mkdir(parents=True)
    dated = inst.parent / "history" / f"dt={day}.parquet"
    dated.parent.mkdir()
    pd.DataFrame({"Symbol": symbols, "rs_hycode_sim": ["a", "b", "b"]}).to_parquet(
        dated
    )
    pd.DataFrame({"Symbol": symbols, "rs_hycode_sim": ["z"] * 3}).to_parquet(inst)
    assert l1.instrument_path(tmp_path, day) == dated
    assert l1.instrument_path(tmp_path, "20261224") == inst
    members = folder / "sector_concept/history" / f"dt={day}.parquet"
    members.parent.mkdir(parents=True)
    fallback = members.parent.parent / "sector_members.parquet"
    pd.DataFrame({"SectorCode": ["x", "y", "y"], "Symbol": symbols}).to_parquet(
        fallback
    )
    pd.DataFrame(
        {
            "SectorCode": ["b", "a", "b", "a", "a"],
            "Symbol": [symbols[i] for i in [2, 0, 1, 1, 1]],
        }
    ).to_parquet(members)
    assert l1.concept_path(tmp_path, day) == members
    assert l1.concept_path(tmp_path, "20261224") == fallback
    one = tmp_path / "6_ml_datasets/l1_factors" / f"dt={day}" / "data.parquet"
    two = tmp_path / "6_ml_datasets/l1_l2_factors" / f"dt={day}" / "data.parquet"
    for path in (one, two):
        path.parent.mkdir(parents=True)
    frame = pd.DataFrame(
        {"symbol": symbols, "ind_netflow_rank_20": 0.0, "concept_flow_rank": 0.0}
    )
    frame.to_parquet(one)
    frame.iloc[[1, 0]].assign(flow_net_amount=[-1.0, 3.0]).to_parquet(two)
    assert l1.update_netflow_rank_from_l2(tmp_path, day)
    for path in (one, two):
        updated = pd.read_parquet(path).set_index("symbol")
        assert updated.loc[symbols[0], "concept_flow_rank"] == 1.0
        assert updated.loc[symbols[1], "concept_flow_rank"] == 0.75
        assert updated.loc[symbols[1], "ind_netflow_rank_20"] == 0.5
    assert pd.read_parquet(one).concept_flow_rank.iloc[2] == 0.5
