"""Estimate five TDX new-listing boards from prior-session information.

All ages are calendar days. The first and second years roll on the target
date. The STAR and near-term groups roll on the preceding trading session.
These clocks differ across weekends.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .common import partition_path
from .extreme_boards import ExtremeBoards, _adjust, _distributions, _stocks

LISTING_BOARDS = {
    "次新股": "880529.SH",
    "科创板次新": "880554.SH",
    "两年新股": "880870.SH",
    "近端次新": "880885.SH",
    "次新超跌": "880887.SH",
}


class ListingBoards:
    """Optionally reuse an ExtremeBoards batch's raw prices and ex-date records."""

    def __init__(
        self, root: Path, days: Iterable[str], *, extreme: ExtremeBoards | None = None
    ):
        days = set(days)
        self._market = extreme if extreme is not None else ExtremeBoards(root, days)
        if self._market.root.resolve() != Path(root).resolve():
            raise ValueError("Inconsistent data roots for listing and extreme boards")
        if not days.issubset(self._market._windows):
            raise ValueError("Missing session in shared extreme board batch")
        self._windows = {day: self._market._windows[day] for day in days}
        self._birth = {}
        self._events = {}

    def _listings(self, dates: list[str]) -> pd.Series:
        prior = dates[-1]
        history = self._market._history
        stamp = max((s for s in history if s <= prior), default=None)
        if stamp is None:
            raise ValueError(f"No dated instrument snapshot on or before {prior}")
        if stamp not in self._birth:
            path = history[stamp]
            fields = ["J_start"]
            if "HqDate" in pq.read_schema(path).names:
                fields.append("HqDate")
            frame = _stocks(path, "Symbol", fields)
            if "HqDate" in frame and not frame.HqDate.astype(str).eq(stamp).all():
                raise ValueError(f"Instrument HqDate disagrees with snapshot {path}")
            self._birth[stamp] = pd.to_datetime(
                frame.J_start.astype(str), format="%Y%m%d", errors="coerce"
            )

        bars = self._market._bars
        listed = self._birth[stamp].reindex(bars(prior).index)
        # A security may have J_start=0 or be absent in the last snapshot.
        # Do not turn an already traded name or an IPO placeholder into a new IPO.
        unknown = listed.index[listed.isna()]
        if len(unknown):
            sessions = dates
            if stamp < dates[0]:
                cal = pd.read_parquet(
                    self._market.root
                    / "2_base_sector/trading_calendar/trading_days.parquet",
                    columns=["TradingDate", "IsTradingDay"],
                )
                trading = cal.loc[cal.IsTradingDay.eq(1), "TradingDate"].astype(str)
                sessions = sorted(trading[trading.between(stamp, prior)])
            pending = unknown
            for session in reversed(sessions):
                if session <= stamp and len(pending):
                    pending = pending[~bars(session).volume.reindex(pending).gt(0)]
            for session in sessions:
                if session <= stamp or pending.empty:
                    continue
                first = bars(session).volume.reindex(pending).gt(0)
                listed.loc[pending[first]] = pd.Timestamp(session)
                pending = pending[~first]
        return listed[listed.le(pd.Timestamp(prior))].sort_index()

    def _oversold(self, dates: list[str], listed: pd.Series) -> pd.Index:
        symbols = listed.index
        if symbols.empty:
            return symbols
        market = self._market
        highs = np.stack(
            [market._bars(d).high.reindex(symbols).to_numpy(float) for d in dates]
        )
        highs[pd.to_datetime(dates).to_numpy()[:, None] < listed.to_numpy()] = np.nan
        for i, symbol in enumerate(symbols):
            if symbol not in self._events:
                events = market._events.get(symbol)
                if events is None:
                    events = _distributions(market._dividends / f"{symbol}.parquet")
                self._events[symbol] = events
            for date, amounts in self._events[symbol]:
                if dates[0] < date <= dates[-1]:
                    _adjust(highs[: bisect_left(dates, date), i], amounts, symbol, date)
        path = partition_path(market.root, "1_kline_data/daily_unadjusted", dates[-1])
        close = _stocks(path, "symbol", ["close"]).close.reindex(symbols)
        if not (close.gt(0) & np.isfinite(close)).all():
            raise ValueError(f"Invalid listing board close in {path}")
        # The sample brackets a 40% drawdown but does not identify exact ties.
        return symbols[close < 0.60 * np.fmax.reduce(highs, axis=0)]

    def estimate(self, day: str) -> pd.DataFrame:
        if day not in self._windows:
            raise ValueError(f"Unrequested trading session {day}")
        dates = self._windows[day]
        listed = self._listings(dates)
        age = (pd.Timestamp(day) - listed).dt.days
        prior_age = (pd.Timestamp(dates[-1]) - listed).dt.days
        stocks = listed.index
        groups = {
            "次新股": stocks[age.between(1, 365)],
            "科创板次新": stocks[prior_age.lt(365) & stocks.str.startswith("68")],
            "两年新股": stocks[age.between(366, 730)],
            "近端次新": stocks[prior_age.between(7, 91)],
            # In the calibration sample prior_age <= 363 gives the same result.
            "次新超跌": self._oversold(dates, listed[age.lt(365)]),
        }
        return pd.DataFrame(
            [
                (LISTING_BOARDS[name], name, symbol)
                for name, members in groups.items()
                for symbol in members
            ],
            columns=["SectorCode", "SectorName", "Symbol"],
        )
