"""Estimate TDX 高融资盘 from the second preceding session's balances.

Use the reported float, then apply dated share changes in the current
quarter. The two-session lag, float selection and tie order are inferred
from the observed sample, which does not cover a quarter transition.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .common import partition_path
from .style_boards import StyleBoards, _date, _stocks
from .turnover_board import _changes
from backend.shared.stock_utils import StockCodeUtil

MARGIN_BOARD = {"高融资盘": "880779.SH"}
_GP = np.dtype([("kind", "u1"), ("day", "<u4"), ("x", "<f4"), ("y", "<f4")])


def _previous_quarter_end(day):
    start = pd.Timestamp(day).to_period("Q").start_time
    return (start - pd.Timedelta(days=1)).strftime("%Y%m%d")


def _margin_records(path: Path):
    """TDX local type 3 stores the dated margin balance in ten thousand yuan."""
    if not path.is_file():
        return {}
    if path.stat().st_size % _GP.itemsize:
        raise ValueError(f"Incomplete TDX stock history {path}")
    data = np.fromfile(path, dtype=_GP)
    balances = {}
    for record in data[data["kind"] == 3]:
        day = str(record["day"])
        if day in balances:
            raise ValueError(f"Duplicate TDX margin balance on {day} in {path}")
        balances[day] = float(record["x"])
    return balances


def _float_as_of(day, stocks, valuation, events):
    total = stocks.J_zgb.astype(float)
    active = stocks.ActiveCapital.astype(float)
    reported = valuation.total_capital
    # A changed total indicates the instrument archive already reflects a
    # different capital structure. Keep the reported float otherwise.
    changed = (total - reported).abs() > np.maximum(200, total * 1e-6)
    shares = valuation.circulating_capital.where(~changed, active).fillna(active)
    start = _previous_quarter_end(day)
    for date, symbol, record in events:
        if start < date <= day and symbol in shares.index:
            after = record.songgu_qianzongguben * 10000
            if np.isfinite(after) and after > 0:
                shares.at[symbol] = after
    return shares


class MarginBoard:
    def __init__(
        self, root: Path, days: Iterable[str], *, tdx_root: Path, tushare: Path
    ):
        self.root = Path(root)
        self._tdx = Path(tdx_root)
        self._style = StyleBoards(root, tushare)
        base = self.root / "2_base_sector"
        calendar = pd.read_parquet(
            base / "trading_calendar/trading_days.parquet",
            columns=["TradingDate", "IsTradingDay"],
        )
        sessions = calendar.loc[calendar.IsTradingDay.eq(1), "TradingDate"].astype(str)
        if not sessions.is_unique:
            raise ValueError("Duplicate trading session in calendar")
        sessions = sorted(sessions)
        self._dates = {}
        for day in days:
            pos = bisect_left(sessions, _date(day))
            if pos == len(sessions) or sessions[pos] != day or pos < 2:
                raise ValueError(f"Need a trading day and two prior sessions for {day}")
            self._dates[day] = sessions[pos - 2]
        self._history = {
            path.stem.removeprefix("dt="): path
            for path in (base / "instrument_detail/history").glob("dt=????????.parquet")
        }
        self._snapshots = {}
        self._events = None
        self._balances = {}
        self.missing_balances: dict[str, tuple[str, ...]] = {}

    def _snapshot(self, day):
        stamp = max((s for s in self._history if s <= day), default=None)
        if stamp is None:
            raise ValueError(f"No dated instrument snapshot on or before {day}")
        if stamp not in self._snapshots:
            path = self._history[stamp]
            fields = ["ActiveCapital", "J_zgb", "IsSTGP", "BelongRZRQ"]
            if "HqDate" in pq.read_schema(path).names:
                fields.append("HqDate")
            stocks = _stocks(path, "Symbol", fields)
            if "HqDate" in fields and not stocks.HqDate.astype(str).eq(stamp).all():
                raise ValueError(f"Instrument HqDate disagrees with snapshot {path}")
            for key in ["IsSTGP", "BelongRZRQ"]:
                if not stocks[key].astype(str).isin(["0", "1"]).all():
                    raise ValueError(f"Invalid {key} in {path}")
            self._snapshots[stamp] = stocks
        return self._snapshots[stamp]

    def _daily(self, source, day, fields):
        path = partition_path(self.root, source, day)
        if "time" in pq.read_schema(path).names:
            fields = [*fields, "time"]
        frame = _stocks(path, "symbol", fields)
        if (
            "time" in frame
            and not pd.to_datetime(frame.time).eq(pd.Timestamp(day)).all()
        ):
            raise ValueError(f"Daily date disagrees with partition {path}")
        return frame

    def _funding(self, day, stocks):
        data = self._daily("2_base_sector/margin_trading", day, ["finance_balance"])
        balance = data.finance_balance.reindex(stocks.index).astype(float)
        eligible = stocks.BelongRZRQ.astype(str).eq("1")
        for symbol in stocks.index[eligible & balance.isna()]:
            if symbol not in self._balances:
                file = f"gp{StockCodeUtil.to_qlib(symbol)}.dat"
                self._balances[symbol] = _margin_records(self._tdx / "vipdoc/cw" / file)
            balance.at[symbol] = self._balances[symbol].get(day, np.nan)
        self.missing_balances[day] = tuple(stocks.index[eligible & balance.isna()])
        return balance

    def estimate(self, day: str) -> pd.DataFrame:
        if day not in self._dates:
            raise ValueError(f"Unrequested trading session {day}")
        as_of = self._dates[day]
        snapshot = self._snapshot(as_of)
        bars = self._daily("1_kline_data/daily_unadjusted", as_of, ["close"])
        close = bars.close.loc[~bars.index.str.endswith(".BJ")]
        if not (np.isfinite(close) & close.gt(0)).all():
            raise ValueError(f"Invalid margin board close on {as_of}")
        stocks = snapshot.reindex(close.index)
        valuation = self._daily(
            "5_technical_derived/valuation",
            as_of,
            ["circulating_capital", "total_capital"],
        ).reindex(close.index)
        if self._events is None:
            self._events = _changes(
                self._tdx / "T0002/hq_cache/gbbq",
                _previous_quarter_end(min(self._dates.values())),
                max(self._dates.values()),
            )
        shares = _float_as_of(as_of, stocks, valuation, self._events)
        cash = self._funding(as_of, stocks)
        risk = self._style._stock_flags(as_of, stocks)
        percent = (cash * 1e6 / (shares.where(shares.gt(0)) * close)).round(2)
        # Do not fill to 100 when fewer names clear the threshold.
        valid = ~risk & np.isfinite(percent) & percent.ge(10)
        top = percent[valid].sort_index().sort_values(kind="stable").tail(100)
        return pd.DataFrame(
            {
                "SectorCode": MARGIN_BOARD["高融资盘"],
                "SectorName": "高融资盘",
                "Symbol": top.index.sort_values(),
            }
        )
