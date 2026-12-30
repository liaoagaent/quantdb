"""Checks for the offline WQ015 audit, independent of official snapshots."""

import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import diagnose_a015 as diag
import validate_a015_history as history


def test_diagnostic_uses_daily_pool_unless_legacy_mask_requested(tmp_path):
    dates = np.array(["20260901", "20260902", "20260903", "20260904", "20261202"])
    prices = np.array([[2.0, 1.0, 3.0, 4.0]] * 5)
    prices[2:, :2] = np.nan
    prices[3:, 2] = np.nan
    panel = tmp_path / "panel.npz"
    np.savez(
        panel,
        dates=dates,
        symbols=["600001.SH", "920001.BJ", "000001.SZ", "000002.SZ"],
        W_close=prices,
        W_high=prices,
        W_low=prices,
        W_volume=prices,
    )
    _, _, x, y, *_ = diag.read_inputs(panel, diag.fd.HISTORY_DAYS)
    np.testing.assert_equal(x[0], [0.5, 0.25, 0.75, 1])
    np.testing.assert_equal(x, y)
    _, _, x, y, *_ = diag.read_inputs(
        panel, diag.fd.HISTORY_DAYS, legacy_active_mask=True
    )
    # The third symbol last quoted on the inclusive 90-day boundary.
    np.testing.assert_equal(x[0], [np.nan, np.nan, 0.5, 1])
    np.testing.assert_equal(y[0], [1 / 3, np.nan, 2 / 3, 1])


def test_rank_recovery_keeps_midpoints_and_changing_universe():
    pct = np.array([[0.75, 0.75, np.nan], [1 / 3, 2 / 3, 1.0]])
    assert diag.integer_ranks(pct) == [[9, 9, None], [4, 8, 12]]


def test_signed_squared_correlation_and_constant_fallback():
    assert diag.corr_key([0, -20, -20], [0, -90, 180]) == Fraction(-1, 28)
    assert diag.corr_key([0, 4, 24], [0, -204, -108]) == Fraction(-1, 28)
    assert diag.corr_key([0, 1, 2], [0, 0, 1]) == Fraction(3, 4)
    assert diag.corr_key([1, 1, 1], [1, 2, 3]) == 0
    assert diag.corr_key([1, None, 2], [1, 2, 3]) == 1
    assert diag.corr_key([1, None, 2], [1, 2, None]) is None


def test_joint_ties_respect_capacity_and_invisible_members():
    ranks = np.array([[1.0, 2.0, 3.0, 4.0], [4.0, 2.0, 3.0, 1.0]])
    groups = [[0, 1, 2], [1, 2, 3]]
    # Single-day members need rank 1.5. The shared visible name needs 6.
    # An unobserved member takes the remaining 1.5 on both dates.
    delta = np.array([1, 4, np.nan, 1])
    assert list(diag.zero_solutions(ranks, groups, delta)) == [(2, 2)]
    delta[2] = 0
    assert not list(diag.zero_solutions(ranks, groups, delta))
    assert not list(diag.remaining_slots(np.array([1.0, 3.0]), []))


def test_a015_exact_check_includes_official_nulls_and_float32_steps():
    pred = pd.DataFrame(
        [[np.nan, 1.0, 0.5, np.nan]],
        index=[20261218],
        columns=["000001.SZ", "600001.SH", "920001.BJ", "600002.SH"],
    )
    ref = pd.DataFrame(
        {
            "symbol": pred.columns,
            "dt": 20261218,
            "feat_wq_a015": [
                np.nan,
                np.nan,
                np.nextafter(np.float32(0.5), np.float32(1)),
                1,
            ],
        }
    )
    stats = history.compare(pred, ref.iloc[::-1]).iloc[0]
    assert stats.rows == 4 and stats.null_mismatch == 2 and stats.unequal == 3
    with pytest.raises(ValueError, match="missing"):
        history.compare(pred.iloc[:, :-1], ref)


def test_a015_rolling_replay_never_uses_a_future_price():
    dates = pd.bdate_range("2025-01-01", periods=100).strftime("%Y%m%d").to_numpy()
    syms = pd.Index(["000001.SZ", "600001.SH", "920001.BJ", "600002.SH"])
    rng = np.random.default_rng(13)
    h, v = rng.random((2, len(dates), len(syms)))
    h[1:-1, 3] = np.nan
    v[1:-1, 3] = np.nan
    for mode in ("rolling", "expanded"):
        both = history.replay(dates, syms, h, v, dates[-2], mode)
        first = history.replay(dates[:-1], syms, h[:-1], v[:-1], dates[-2], mode)
        pd.testing.assert_frame_equal(both.iloc[:1], first)


def test_history_rejects_local_reference(tmp_path):
    path = tmp_path / "data.parquet"
    frame = pd.DataFrame({"symbol": ["000001.SZ"]})
    frame.attrs["source"] = "self_built_ashare_daily"
    frame.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="independent"):
        history._check_reference([path])
