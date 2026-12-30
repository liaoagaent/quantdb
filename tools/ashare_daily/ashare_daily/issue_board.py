"""Prior-session estimate of the TDX 破发行价 board.

The ten-year horizon, transfer-price fallback and strict 98% comparison
are inferred from historical observations. Unpriced names remain unknown.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .common import partition_path
from .extreme_boards import _adjust, _distributions, _stocks
from .listing_boards import ListingBoards
from backend.shared.stock_utils import StockCodeUtil

ISSUE_BOARD = {"破发行价": "880891.SH"}


class IssueBoard:
    """Reuse dated listing evidence and corporate actions from a listing batch."""

    def __init__(
        self,
        root: Path,
        days: Iterable[str],
        tushare: Path,
        *,
        listings: ListingBoards | None = None,
    ):
        self.root = Path(root)
        self.tushare = Path(tushare)
        days = set(days)
        self._listings = listings if listings is not None else ListingBoards(root, days)
        if self.root.resolve() != self._listings._market.root.resolve():
            raise ValueError("Inconsistent data roots for issue and listing boards")
        if not days.issubset(self._listings._windows):
            raise ValueError("Missing session in shared listing board batch")
        self._windows = {day: self._listings._windows[day] for day in days}
        self._quotes = {}
        self._prices = {}
        self._events = {}
        self.missing_prices: dict[str, tuple[str, ...]] = {}

    def _listing_reference(self, symbol: str, start: str) -> float:
        """Use only the listing session's published reference price."""
        if start not in self._quotes:
            path = (
                self.tushare
                / "daily"
                / f"year={start[:4]}"
                / f"month={start[4:6]}"
                / "data.parquet"
            )
            quotes = {}
            if path.is_file():
                frame = pq.read_table(
                    path,
                    columns=["ts_code", "pre_close"],
                    filters=[("trade_date", "==", start)],
                    partitioning=None,
                    use_threads=False,
                ).to_pandas()
                codes = frame.ts_code.map(StockCodeUtil.normalize)
                if codes.duplicated().any():
                    raise ValueError(f"Duplicate listing quotes on {start} in {path}")
                values = pd.to_numeric(frame.pre_close, errors="coerce").to_numpy(
                    dtype=float, na_value=np.nan
                )
                quotes = dict(zip(codes, values, strict=True))
            self._quotes[start] = quotes
        return self._quotes[start].get(symbol, np.nan)

    def _actions(self, symbol):
        if symbol not in self._events:
            market = self._listings._market
            events = self._listings._events.get(symbol, market._events.get(symbol))
            if events is None:
                events = _distributions(market._dividends / f"{symbol}.parquet")
            self._events[symbol] = events
        return self._events[symbol]

    def _adjusted_prices(self, prior, listed):
        history = self._listings._market._history
        stamp = max(s for s in history if s <= prior)
        if stamp not in self._prices:
            raw = _stocks(history[stamp], "Symbol", ["IPO_Price"]).IPO_Price
            self._prices[stamp] = pd.to_numeric(raw, errors="coerce")
        prices = self._prices[stamp].reindex(listed.index).to_numpy(float, copy=True)
        for i, (symbol, start) in enumerate(listed.dt.strftime("%Y%m%d").items()):
            events = self._actions(symbol)
            # For transfers to Shanghai or Shenzhen, the old market's issue
            # price can be on a different basis from the first local quote.
            beijing = symbol.endswith(".BJ")
            transfer = not beijing and any(date < start for date, _ in events)
            if transfer or not np.isfinite(prices[i]) or prices[i] <= 0:
                prices[i] = self._listing_reference(symbol, start)
            if not np.isfinite(prices[i]) or prices[i] <= 0:
                prices[i] = np.nan
                continue
            # Beijing includes distributions before the exchange listing.
            for date, amounts in events:
                if date <= prior and (beijing or date > start):
                    _adjust(prices[i : i + 1], amounts, symbol, date)
        return pd.Series(prices, index=listed.index).round(2)

    def estimate(self, day: str) -> pd.DataFrame:
        if day not in self._windows:
            raise ValueError(f"Unrequested trading session {day}")
        dates = self._windows[day]
        prior = dates[-1]
        listed = self._listings._listings(dates)
        listed = listed[listed.ge(pd.Timestamp(prior) - pd.DateOffset(years=10))]
        basis = self._adjusted_prices(prior, listed)
        self.missing_prices[day] = tuple(basis.index[basis.isna()])
        path = partition_path(self.root, "1_kline_data/daily_unadjusted", prior)
        close = _stocks(path, "symbol", ["close"]).close.reindex(listed.index)
        if not (np.isfinite(close) & close.gt(0)).all():
            raise ValueError(f"Invalid closing prices in {path}")
        members = listed.index[close.lt(basis * 0.98)]
        return pd.DataFrame(
            {
                "SectorCode": ISSUE_BOARD["破发行价"],
                "SectorName": "破发行价",
                "Symbol": members,
            }
        )
