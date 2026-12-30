"""L1 financial inputs must be observable as of the requested session."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ashare_daily.l1_fundamentals import (  # noqa: E402
    _income_ttm,
    _standardize,
    update_fundamentals,
)


def test_standardize_uses_one_mean_and_two_ordered_subtotals():
    x = np.random.default_rng(41).standard_normal(241)
    x[[7, 118, 225]] = np.nan
    codes = [f"{i:06d}.SZ" for i in range(1, 112)]
    codes.extend(f"{600000 + i}.SH" for i in range(130))
    values = pd.Series(x, index=codes)
    n = values.count()
    mean = (np.nansum(x[:111]) + np.nansum(x[111:])) / n
    ss = np.nansum((x[:111] - mean) ** 2) + np.nansum((x[111:] - mean) ** 2)
    expected = ((values - mean) / np.sqrt(ss / (n - 1))).fillna(0.0)
    shuffled = values.sample(frac=1, random_state=7)
    pd.testing.assert_series_equal(
        _standardize(shuffled), expected.loc[shuffled.index], check_exact=True
    )


def test_standardize_empty_and_constant_cross_sections():
    for sample in ([1.0, 1.0], [np.nan, 0.5], [np.nan, np.nan]):
        values = pd.Series(sample, index=["000001.SZ", "600000.SH"])
        np.testing.assert_array_equal(_standardize(values), [0.0, 0.0])


class TestFundamentals(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.symbols = pd.Index(
            ["600000.SH", "000001.SZ", "600001.SH", "600002.SH", "600003.SH"]
        )
        self.vdf = pd.DataFrame(
            {
                "float_mv": [36, 12, np.nan, np.nan, np.nan],
                "total_mv": [100, 80, np.nan, np.nan, np.nan],
                "equity": [50, 20, 20, 30, np.nan],
            },
            index=self.symbols,
        )
        self.out = {
            name: pd.Series(values + [np.nan] * 3, index=self.symbols)
            for name, values in {
                "fun_pe": [5.0, 4.0],
                "fun_pb": [2.0, 4.0],
                "fun_ep": [0.2, 0.25],
                "fun_roe": [40.0, 100.0],
                "fun_np_growth": [10.0, 20.0],
                "fun_peg": [0.5, 0.2],
            }.items()
        }

    def reports(self, rows):
        folder = self.root / "3_financial_data" / "income"
        folder.mkdir(parents=True)
        pd.DataFrame(
            rows,
            columns=[
                "Symbol",
                "m_timetag",
                "m_anntime",
                "net_profit_excl_min_int_inc",
            ],
        ).to_parquet(folder / "income.parquet", index=False)

    def test_missing_income_keeps_valuation_and_ranks_equity_only_stocks(self):
        old = self.out.copy()
        update_fundamentals(self.out, self.vdf, self.root, "20261218")
        for key in ["fun_pe", "fun_ep", "fun_roe", "fun_np_growth", "fun_peg"]:
            pd.testing.assert_series_equal(self.out[key], old[key], check_names=False)
        np.testing.assert_array_equal(
            self.out["fun_mv_rank"], [1, 0.75, 0.375, 0.375, np.nan]
        )
        np.testing.assert_array_equal(self.out["fun_pb"], [2, 4, 0, 0, np.nan])
        np.testing.assert_array_equal(
            self.out["fun_bp"], [0.5, 0.25, np.nan, np.nan, np.nan]
        )
        np.testing.assert_allclose(self.out["fun_value_zscore"], 0.0, atol=1e-15)

    def test_report_period_order_preserves_tied_announcements_and_no_future(self):
        s, t = self.symbols[:2]
        self.reports(
            [
                (s, "20231231", "20260801", 100),
                (s, "20241231", "20260410", 1),
                (s, "20250331", "20260410", 2),
                (s, "20250630", "20260410", 3),
                (s, "20250930", "20260410", 4),
                (s, "20250930", "20261218", 5),
                (s, "20250930", "20261219", 600),
                (s, "20260930", "20261219", 700),
                (s, "20261231", "20261201", 800),
                (s, "20260630", None, 900),
                (t, "20250331", "20250415", 9),
            ]
        )
        result = _income_ttm(self.root, "20261218", self.symbols)
        self.assertEqual(result.at[s, "current"], 11)
        self.assertTrue(result["previous"].isna().all())
        self.assertTrue(pd.isna(result.at[t, "current"]))
        update_fundamentals(self.out, self.vdf, self.root, "20261218")
        self.assertEqual(self.out["fun_ep"][s], 0.11)
        self.assertEqual(self.out["fun_pe"][s], 100 / 11)
        self.assertEqual(self.out["fun_roe"][s], 22)
        self.assertEqual(self.out["fun_pe"][t], 4)
        self.assertEqual(self.out["fun_np_growth"][s], 10)

    def test_growth_uses_four_period_lag_before_capping(self):
        s, t = self.symbols[:2]
        quarters = [
            f"{year}{end}"
            for year in (2024, 2025)
            for end in ("0331", "0630", "0930", "1231")
        ]
        self.reports(
            [
                (symbol, period, "20261001", profit)
                for symbol, values in [
                    (s, [1, 2, 3, 4, 2, 3, 4, 5]),
                    (t, [0, 0, 0, 0, 1, 1, 1, 1]),
                ]
                for period, profit in zip(quarters, values, strict=True)
            ]
        )
        update_fundamentals(self.out, self.vdf, self.root, "20261218")
        growth = (14 / 10 - 1) * 100
        self.assertEqual(self.out["fun_np_growth"][s], growth)
        self.assertEqual(self.out["fun_peg"][s], (100 / 14) / growth)
        self.assertTrue(np.isposinf(self.out["fun_np_growth"][t]))
        self.assertEqual(self.out["fun_peg"][t], 0)
        self.assertGreater(self.out["fun_value_zscore"][s], 0)
        self.assertLess(self.out["fun_value_zscore"][t], 0)
