"""Estimate TDX momentum boards at the end of the previous trading session.

Use session offsets for returns and calendar days for listing age. Suspensions
retain their quoted close. Exact threshold ties, the strength age cutoff and
Beijing's range threshold are hypotheses. Constituents are research estimates.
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
from .style_boards import StyleBoards, _date
from .turnover_board import _changes, _float_as_of

MOMENTUM_BOARDS = {"近期强势": "880880.SH", "最近异动": "880884.SH"}
WEAK_BOARD = {"近期弱势": "880881.SH"}


def _prices(path: Path, day: str, fields: list[str]) -> pd.DataFrame:
    if "time" in pq.read_schema(path).names:
        fields = [*fields, "time"]
    bars = _stocks(path, "symbol", fields)
    if "time" in bars:
        if not pd.to_datetime(bars.pop("time")).eq(pd.Timestamp(day)).all():
            raise ValueError(f"Daily bar date disagrees with partition {path}")
    bars = bars.astype(float)
    if not np.isfinite(bars.to_numpy()).all():
        raise ValueError(f"Non-finite market data in {path}")
    return bars


class MomentumBoards:
    """Reuse prices and dated instruments across the requested sessions."""

    def __init__(
        self,
        root: Path,
        days: Iterable[str],
        *,
        tushare: Path,
        gbbq_path: Path | None = None,
    ):
        self.root = Path(root)
        self._risk = StyleBoards(self.root, tushare)
        base = self.root / "2_base_sector"
        calendar = pd.read_parquet(
            base / "trading_calendar/trading_days.parquet",
            columns=["TradingDate", "IsTradingDay"],
        )
        sessions = calendar.loc[calendar.IsTradingDay.eq(1), "TradingDate"].astype(str)
        if not sessions.is_unique:
            raise ValueError("Duplicate trading session in calendar")
        sessions = sorted(sessions)
        self._windows = {}
        for day in days:
            pos = bisect_left(sessions, _date(day))
            if pos == len(sessions) or sessions[pos] != day:
                raise ValueError(f"Unknown trading session {day}")
            if pos < 21:
                raise ValueError(f"Need 21 prior sessions for {day}")
            self._windows[day] = sessions[pos - 21 : pos]
        self._history = {
            path.stem.removeprefix("dt="): path
            for path in (base / "instrument_detail/history").glob("dt=????????.parquet")
        }
        self._snapshots = {}
        self._prices = {}
        self._activity = {}
        self._gbbq_path = gbbq_path
        self._events = None

    def _snapshot(self, prior: str) -> tuple[str, pd.DataFrame]:
        stamp = max((s for s in self._history if s <= prior), default=None)
        if stamp is None:
            raise ValueError(f"No dated instrument snapshot on or before {prior}")
        if stamp not in self._snapshots:
            path = self._history[_date(stamp)]
            fields = ["J_start", "IsSTGP", "ActiveCapital"]
            if "HqDate" in pq.read_schema(path).names:
                fields.append("HqDate")
            stocks = _stocks(path, "Symbol", fields)
            if "HqDate" in stocks and not stocks.HqDate.astype(str).eq(stamp).all():
                raise ValueError(f"Instrument HqDate disagrees with snapshot {path}")
            if not stocks.IsSTGP.astype(str).isin(["0", "1"]).all():
                raise ValueError(f"Invalid ST flags in {path}")
            stocks["ActiveCapital"] = stocks.ActiveCapital.astype(float)
            if (
                not np.isfinite(stocks.ActiveCapital).all()
                or stocks.ActiveCapital.lt(0).any()
            ):
                raise ValueError(f"Invalid active capital in {path}")
            stocks["listed"] = pd.to_datetime(
                stocks.J_start.astype(str), format="%Y%m%d", errors="coerce"
            )
            self._snapshots[stamp] = stocks
        return stamp, self._snapshots[stamp]

    def _close(self, day: str) -> pd.Series:
        if day not in self._prices:
            path = partition_path(self.root, "1_kline_data/daily_backward", day)
            close = _prices(path, day, ["close"]).close
            if not close.gt(0).all():
                raise ValueError(f"Invalid adjusted close in {path}")
            self._prices[day] = close
        return self._prices[day]

    def _daily_activity(self, previous: str, day: str) -> pd.DataFrame:
        if day not in self._activity:
            path = partition_path(self.root, "1_kline_data/daily_unadjusted", day)
            bars = _prices(path, day, ["high", "low", "close", "volume"])
            current = self._close(day)
            if len(current.index.symmetric_difference(bars.index)):
                raise ValueError(f"Raw and adjusted stock sets disagree on {day}")
            if not (
                bars.high.ge(bars.close)
                & bars.low.le(bars.close)
                & bars.low.gt(0)
                & bars.volume.ge(0)
            ).all():
                raise ValueError(f"Invalid range or volume in {path}")
            # Use today's share basis for the ex-rights reference, in cents.
            basis = (
                self._close(previous).reindex(bars.index) * bars.close / current
            ).round(2)
            if basis.le(0).any():
                raise ValueError(f"Invalid ex-rights reference on {day}")
            self._activity[day] = pd.DataFrame(
                {
                    "amplitude": (bars.high - bars.low) / basis,
                    "volume": bars.volume,
                }
            )
        return self._activity[day]

    def _unusual(self, dates: list[str], stamp: str, stocks: pd.DataFrame) -> pd.Index:
        # ST names participate here. Require a complete three-session history.
        shares = stocks.ActiveCapital
        if self._gbbq_path is not None:
            if self._events is None:
                self._events = _changes(
                    self._gbbq_path,
                    min(self._history),
                    max(w[-1] for w in self._windows.values()),
                )
            shares = _float_as_of(shares, self._events, stamp, dates[-1])
        eligible = shares.gt(0) & stocks.listed.le(pd.Timestamp(dates[-4]))
        symbols = (
            stocks.index[eligible]
            .intersection(self._close(dates[-1]).index)
            .sort_values()
        )
        activity = [
            self._daily_activity(previous, day).reindex(symbols)
            for previous, day in zip(dates[-4:-1], dates[-3:], strict=True)
        ]
        total = activity[0] + activity[1] + activity[2]
        if total.isna().any().any():
            raise ValueError(f"Incomplete activity history through {dates[-1]}")
        higher = symbols.str.endswith(".BJ") | symbols.str.startswith(("30", "68"))
        scale = np.where(higher, 2, 1)
        turnover = total.volume / shares.reindex(symbols)
        return symbols[total.amplitude.gt(0.21 * scale) & turnover.gt(0.25 * scale)]

    def _trends(self, day: str):
        if day not in self._windows:
            raise ValueError(f"Unrequested trading session {day}")
        dates = self._windows[day]
        current = self._close(dates[-1])
        stamp, stocks = self._snapshot(dates[-1])
        risk = self._risk._stock_flags(dates[-1], stocks)
        mature = stocks.listed.le(pd.Timestamp(dates[-1]) - pd.Timedelta(days=60))
        symbols = stocks.index[mature & ~risk].intersection(current.index).sort_values()
        recent = self._close(dates[-4]).reindex(symbols)
        base = self._close(dates[0]).reindex(symbols)
        if recent.isna().any() or base.isna().any():
            raise ValueError(f"Missing adjusted price history for {day}")
        close = current.reindex(symbols)
        return dates, stamp, stocks, close, recent, base

    def weak(self, day: str) -> pd.DataFrame:
        """Independent first pass. May still require a board quote correction."""
        _, _, _, close, recent, base = self._trends(day)
        return pd.DataFrame(
            {
                "SectorCode": WEAK_BOARD["近期弱势"],
                "SectorName": "近期弱势",
                "Symbol": close.index[close.lt(recent) & close.le(0.80 * base)],
            }
        )

    def estimate(self, day: str) -> pd.DataFrame:
        dates, stamp, stocks, close, recent, base = self._trends(day)
        groups = {
            "近期强势": close.index[close.gt(recent) & close.ge(1.30 * base)],
            "最近异动": self._unusual(dates, stamp, stocks),
        }
        return pd.DataFrame(
            [
                (MOMENTUM_BOARDS[name], name, symbol)
                for name, members in groups.items()
                for symbol in members
            ],
            columns=["SectorCode", "SectorName", "Symbol"],
        )
