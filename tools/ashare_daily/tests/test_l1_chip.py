"""Exact numerical checks for L1 chip distributions and rolling windows."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ashare_daily.l1 import _chip_distribution, _chip_factors  # noqa: E402


@pytest.mark.parametrize(
    "low,high,close,expected",
    [
        (0.40, 0.40, 0.50, 1.0),  # Single price in the second bin.
        (0.50, 0.50, 0.50, 0.0),  # Exact edge belongs on the right.
        (0.38, 0.41, 0.50, 0.0),  # No center in this non-flat interval.
        (0.90, 0.99, 1.00, 1.0),  # Clamp to the last bin.
        (0.375, 0.625, 0.625, 0.5),  # Count both ends, exclude close itself.
    ],
)
def test_chip_bar_assignment_and_strict_profit_cut(low, high, close, expected):
    # The first bar establishes the price grid without contributing mass.
    profit, width, step = _chip_distribution(
        np.array([[1.0], [high]]),
        np.array([[0.0], [low]]),
        np.array([[0], [100]]),
        np.array([close]),
        n_bins=4,
    )
    assert step.item() == 0.25
    assert profit.item() == expected
    assert width.item() == (0.25 if expected == 0.5 else 0.0)


def _window(high, low, volume, close):
    edges = np.linspace(low.min(), high.max(), 101)
    centers = (edges[1:] + edges[:-1]) / 2
    hist = np.zeros(100)
    for i, shares in enumerate(volume):
        bins = np.flatnonzero((centers >= low[i]) & (centers <= high[i]))
        assert len(bins)
        for j in bins:
            hist[j] += shares * 0.97 ** (len(volume) - 1 - i) / len(bins)
    total = hist.sum()
    profit = hist[centers < close].sum() / total
    left, right = np.searchsorted(hist.cumsum() / total, [0.05, 0.95])
    return profit, centers[right] - centers[left], total


def test_chip_factors_match_independent_price_grids_exactly():
    days = np.arange(60)
    low = 9.01 + (days * 7 % 31) / 100
    high = low + 0.13 + (days * 3 % 17) / 100
    close = (low + high) / 2
    volume = 100003.0 + days * 7051
    series = [pd.DataFrame({"600001.SH": z}) for z in (close, high, low, close, volume)]
    # The free-float denominator can change independently of traded shares.
    out = _chip_factors(*series, turn1=series[-1].div(100 + days, axis=0))
    p20, width, mass20 = _window(high[-20:], low[-20:], volume[-20:], close[-1])
    p60, _, _ = _window(high, low, volume, close[-1])
    prev, _, _ = _window(high[-25:-5], low[-25:-5], volume[-25:-5], close[-6])
    _, _, mass5 = _window(high[-5:], low[-5:], volume[-5:], close[-1])
    assert {k: v.loc["600001.SH"] for k, v in out.items()} == {
        "chip_profit_ratio_20": p20,
        "chip_profit_ratio_60": p60,
        "chip_profit_delta_5": p20 - prev,
        "chip_cost_90_width": width,
        "chip_concentration_20": width / close[-1],
        "chip_floating_ratio": mass5 / mass20,
    }


def test_chip_unavailable_and_flat_windows_are_independent():
    prices = pd.DataFrame(
        {
            "600001.SH": [1.0] * 15 + [2.0] * 5,
            "600002.SH": [np.nan] * 20,
            "600003.SH": np.arange(20, dtype=float) + 1,
        }
    )
    volume = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    volume.loc[:15, "600001.SH"] = 100.0
    out = _chip_factors(prices, prices, prices, prices, volume)
    assert out["chip_floating_ratio"].isna().all()
    assert out["chip_profit_ratio_20"].notna().tolist() == [True, False, False]
    assert out["chip_profit_delta_5"].isna().all()
    assert out["chip_profit_ratio_60"].isna().all()
