"""Weekly TDX board estimates using only prior-week information.

The two sample weeks distinguish a 100-calendar-day listing cutoff. Both
contain five trading days. A holiday week uses the latest five sessions
ending before Monday, and identical turnover scores break in symbol order.
Neither convention is identified by the current sample.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .common import partition_path
from .extreme_boards import _stocks
from .momentum_boards import _prices
from .recent_limit_boards import _renamed
from .style_boards import StyleBoards, _date

WEEKLY_BOARDS = {"活跃股": "880837.SH"}
_COUNT = 100


class WeeklyBoards:
    """Estimate once per week. Optional KPL risk flags use the same cutoff."""

    def __init__(
        self,
        root: Path,
        days: Iterable[str],
        *,
        tdx_root: Path,
        tushare: Path | None = None,
    ):
        self.root = Path(root)
        self._risk = StyleBoards(self.root, tushare) if tushare is not None else None
        base = self.root / "2_base_sector"
        calendar = pd.read_parquet(
            base / "trading_calendar/trading_days.parquet",
            columns=["TradingDate", "IsTradingDay"],
        )
        active = calendar.loc[calendar.IsTradingDay.eq(1), "TradingDate"].astype(str)
        if not active.is_unique:
            raise ValueError("Duplicate trading session in calendar")
        sessions = sorted(active)
        history = {
            p.stem.removeprefix("dt="): p
            for p in (base / "instrument_detail/history").glob("dt=????????.parquet")
        }
        self._windows = {}
        self._snapshots = {}
        self._after_snapshot = {}
        self._bars = {}
        self._members = {}
        for day in set(days):
            if _date(day) not in active.values:
                raise ValueError(f"Unknown trading session {day}")
            date = pd.Timestamp(day)
            monday = date - pd.Timedelta(days=date.weekday())
            stop = bisect_left(sessions, monday.strftime("%Y%m%d"))
            if stop < 5:
                raise ValueError(f"Need five prior-week sessions for {day}")
            dates = sessions[stop - 5 : stop]
            self._windows[day] = dates
            prior = dates[-1]
            if prior in self._after_snapshot:
                continue
            stamp = max((s for s in history if s <= prior), default=None)
            if stamp is None:
                raise ValueError(f"No dated instrument snapshot on or before {prior}")
            if stamp not in self._snapshots:
                self._snapshots[stamp] = self._snapshot(history[_date(stamp)], stamp)
            start = bisect_left(sessions, stamp)
            if sessions[start] != stamp:
                raise ValueError(f"Unknown snapshot session {stamp}")
            self._after_snapshot[prior] = sessions[start:stop]
        self._names = _renamed(
            Path(tdx_root) / "T0002/hq_cache/profile.dat",
            {day for dates in self._after_snapshot.values() for day in dates[1:]},
        )

    @staticmethod
    def _snapshot(path: Path, stamp: str) -> pd.DataFrame:
        fields = ["J_start", "IsSTGP", "ActiveCapital"]
        if "HqDate" in pq.read_schema(path).names:
            fields.append("HqDate")
        stocks = _stocks(path, "Symbol", fields)
        if "HqDate" in stocks and not stocks.HqDate.astype(str).eq(stamp).all():
            raise ValueError(f"Instrument HqDate disagrees with snapshot {path}")
        if not stocks.IsSTGP.astype(str).isin(["0", "1"]).all():
            raise ValueError(f"Invalid ST flags in {path}")
        stocks["listed"] = pd.to_datetime(
            stocks.J_start.astype(str), format="%Y%m%d", errors="coerce"
        )
        shares = stocks.ActiveCapital.astype(float)
        if not (np.isfinite(shares) & shares.ge(0)).all():
            raise ValueError(f"Invalid active capital in {path}")
        stocks["ActiveCapital"] = shares
        return stocks

    def _daily(self, day: str) -> pd.DataFrame:
        if day not in self._bars:
            path = partition_path(self.root, "1_kline_data/daily_unadjusted", day)
            bars = _prices(path, day, ["high", "low", "close", "volume"])
            if not (
                bars.low.gt(0)
                & bars.low.le(bars.close)
                & bars.high.ge(bars.close)
                & bars.volume.ge(0)
            ).all():
                raise ValueError(f"Invalid price or volume in {path}")
            self._bars[day] = bars
        return self._bars[day]

    def _eligible(self, dates: list[str]) -> pd.Series:
        prior = dates[-1]
        history = self._after_snapshot[prior]
        stocks = self._snapshots[history[0]]
        if self._risk is None:
            risk = stocks.IsSTGP.astype(str).eq("1")
        else:
            risk = self._risk._stock_flags(prior, stocks)
        # The local name file stores effective dates and old names. A new
        # single-price decline on a rename day is only a risk proxy.
        for previous, day in zip(history[:-1], history[1:], strict=True):
            for symbol in self._names[day]:
                if symbol not in stocks.index:
                    continue
                row = self._daily(day).loc[symbol]
                if (
                    row.volume > 0
                    and row.high == row.low
                    and row.close < self._daily(previous).at[symbol, "close"]
                ):
                    risk.at[symbol] = True
        mature = stocks.listed.le(pd.Timestamp(prior) - pd.Timedelta(days=100))
        eligible = mature & ~risk & stocks.ActiveCapital.gt(0)
        return stocks.ActiveCapital[eligible].sort_index()

    def _active(self, dates: list[str]) -> pd.Index:
        shares = self._eligible(dates)
        symbols = shares.index.intersection(self._daily(dates[-1]).index)
        volume = pd.concat(
            [self._daily(day).volume.reindex(symbols) for day in dates], axis=1
        )
        if volume.isna().any().any():
            raise ValueError(f"Incomplete volume history through {dates[-1]}")
        if len(symbols) < _COUNT:
            raise ValueError(f"Insufficient eligible stocks on {dates[-1]}")
        turnover = volume.mean(axis=1) / shares.reindex(symbols)
        return turnover.nlargest(_COUNT).index.sort_values()

    def estimate(self, day: str) -> pd.DataFrame:
        if day not in self._windows:
            raise ValueError(f"Unrequested trading session {day}")
        dates = self._windows[day]
        if dates[-1] not in self._members:
            self._members[dates[-1]] = self._active(dates)
        return pd.DataFrame(
            {
                "SectorCode": WEEKLY_BOARDS["活跃股"],
                "SectorName": "活跃股",
                "Symbol": self._members[dates[-1]],
            }
        )
