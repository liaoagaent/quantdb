"""Prior-session estimates of TDX 最近多板 and 最近情绪指数.

Use confirmed U/D events, excluding failed seals and suspended carryovers.
The recent five sessions include the latest close. A qualifying up-limit in
that window must have another in its preceding four sessions for 最近多板.
The resulting nine-session window can straddle a month or year boundary.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterable
from pathlib import Path
from struct import Struct

import pandas as pd
import pyarrow.parquet as pq

from .common import partition_path
from .extreme_boards import _stocks
from .fin_schema import is_a_share
from .momentum_boards import _prices
from .style_boards import StyleBoards, _date, _read, _symbols
from backend.shared.stock_utils import StockCodeUtil

RECENT_LIMIT_BOARDS = {"最近多板": "880785.SH", "最近情绪指数": "880699.SH"}
_PROFILE = Struct("<B7s9sI43x")
_MARKETS = {0: "SZ", 1: "SH", 2: "BJ"}


def _renamed(path: Path, sessions: set[str]) -> dict[str, set[str]]:
    """Read only the previous name and effective date. Never read a later name."""
    data = path.read_bytes()
    if not data or len(data) % _PROFILE.size:
        raise ValueError(f"Invalid TDX name history length in {path}")
    result = {day: set() for day in sessions}
    for market, raw_code, raw_name, effective in _PROFILE.iter_unpack(data):
        day = str(effective)
        if day not in result:
            continue
        code = raw_code.rstrip(b"\0")
        if market not in _MARKETS or len(code) != 6 or not code.isdigit():
            raise ValueError(f"Invalid TDX profile code in {path} on {day}")
        symbol = StockCodeUtil.normalize(f"{code.decode('ascii')}.{_MARKETS[market]}")
        if not is_a_share(symbol):
            continue
        old_name = raw_name.rstrip(b"\0").decode("gb18030").strip()
        if not old_name:
            raise ValueError(f"Missing previous name for {symbol} on {day}")
        if "ST" not in old_name and "退" not in old_name:
            result[day].add(symbol)
    return result


class RecentLimitBoards:
    """Read dated name flags and trade confirmations once per batch."""

    def __init__(
        self, root: Path, days: Iterable[str], *, tushare: Path, tdx_root: Path
    ):
        self._style = StyleBoards(root, tushare)
        base = Path(root) / "2_base_sector"
        cal = pd.read_parquet(
            base / "trading_calendar/trading_days.parquet",
            columns=["TradingDate", "IsTradingDay"],
        )
        active = cal.loc[cal.IsTradingDay.eq(1), "TradingDate"].astype(str)
        if not active.is_unique:
            raise ValueError("Duplicate trading session in calendar")
        sessions = sorted(active)
        self._windows = {}
        for day in days:
            pos = bisect_left(sessions, _date(day))
            if pos == len(sessions) or sessions[pos] != day:
                raise ValueError(f"Unknown trading session {day}")
            if pos < 9:
                raise ValueError(f"Need nine prior sessions for {day}")
            self._windows[day] = sessions[pos - 9 : pos]
        self._history = {
            p.stem.removeprefix("dt="): p
            for p in (base / "instrument_detail/history").glob("dt=????????.parquet")
        }
        self._names = _renamed(
            Path(tdx_root) / "T0002/hq_cache/profile.dat",
            {dates[-1] for dates in self._windows.values()},
        )
        self._snapshots = {}
        self._bars = {}
        self._limits = {}

    def _snapshot(self, prior: str) -> pd.DataFrame:
        stamp = max((s for s in self._history if s <= prior), default=None)
        if stamp is None:
            raise ValueError(f"No dated instrument snapshot on or before {prior}")
        if stamp not in self._snapshots:
            path = self._history[_date(stamp)]
            fields = ["IsSTGP"]
            if "HqDate" in pq.read_schema(path).names:
                fields.append("HqDate")
            stocks = _stocks(path, "Symbol", fields)
            if "HqDate" in stocks and not stocks.HqDate.astype(str).eq(stamp).all():
                raise ValueError(f"Instrument HqDate disagrees with snapshot {path}")
            if not stocks.IsSTGP.astype(str).isin(["0", "1"]).all():
                raise ValueError(f"Invalid ST flags in {path}")
            self._snapshots[stamp] = stocks
        return self._snapshots[stamp]

    def _daily(self, day: str) -> pd.DataFrame:
        if day not in self._bars:
            path = partition_path(
                self._style.root, "1_kline_data/daily_unadjusted", day
            )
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

    def _confirmed(self, day: str) -> tuple[set[str], set[str]]:
        if day not in self._limits:
            path = (
                self._style.tushare
                / "limit_list_d"
                / f"year={day[:4]}/month={day[4:6]}/data.parquet"
            )
            events = _read(path, ["ts_code", "limit"], session=day)
            codes = _symbols(events.ts_code, path)
            if codes.duplicated().any() or not events.limit.isin(["U", "D", "Z"]).all():
                raise ValueError(f"Invalid limit events for {day} in {path}")
            bars = self._daily(day)
            if not codes.isin(bars.index).all():
                raise ValueError(f"Missing daily bar for a limit event on {day}")
            live = codes.map(bars.volume).gt(0)
            self._limits[day] = (
                set(codes[live & events.limit.eq("U")]),
                set(codes[live & events.limit.eq("D")]),
            )
        return self._limits[day]

    def _risk(self, dates: list[str]) -> set[str]:
        prior = dates[-1]
        stocks = self._snapshot(prior)
        flags = self._style._stock_flags(prior, stocks)
        risk = set(stocks.index[flags])
        # KPL can carry the old name for one session. A name change from an
        # ordinary name with a single-price down session is a risk proxy.
        # profile.dat contains the old name, not the new ST designation.
        bars = self._daily(prior)
        previous = self._daily(dates[-2])
        for symbol in self._names[prior]:
            if symbol not in bars.index or symbol not in previous.index:
                continue
            row = bars.loc[symbol]
            if (
                row.volume > 0
                and row.high == row.low
                and row.close < previous.at[symbol, "close"]
            ):
                risk.add(symbol)
        return risk

    def estimate(self, day: str) -> pd.DataFrame:
        if day not in self._windows:
            raise ValueError(f"Unrequested trading session {day}")
        dates = self._windows[day]
        events = [self._confirmed(date) for date in dates]
        risk = self._risk(dates)
        multiple, sentiment = set(), set()
        for i in range(4, 9):
            up, down = events[i]
            earlier = set().union(*(pair[0] for pair in events[i - 4 : i]))
            multiple.update(up & earlier)
            sentiment.update(up | down)
        groups = {"最近多板": multiple - risk, "最近情绪指数": sentiment - risk}
        return pd.DataFrame(
            [
                (RECENT_LIMIT_BOARDS[name], name, symbol)
                for name, members in groups.items()
                for symbol in sorted(members)
            ],
            columns=["SectorCode", "SectorName", "Symbol"],
        )
