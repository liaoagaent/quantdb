"""Prior-session estimates of TDX recent high and low memberships.

Compare the last three sessions with a 250-session window on the same share
basis. Listing age and the choice of unrounded prices are inferred rules.
"""

from __future__ import annotations

import sys
from bisect import bisect_left
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .common import REPO_ROOT, partition_path
from .fin_schema import is_a_share

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.shared.stock_utils import StockCodeUtil  # noqa: E402

EXTREME_BOARDS = {"近期新高": "880865.SH", "近期新低": "880866.SH"}
_LOOKBACK = 250
_RECENT = 3
_LISTING_AGE = pd.Timedelta(days=60)
_DISTRIBUTION_FIELDS = ["interest", "allotPrice", "allotment", "stockBonus"]


@lru_cache(maxsize=16384)
def _symbol(value: str) -> str:
    code = StockCodeUtil.normalize(value)
    if not is_a_share(code):
        raise ValueError(f"Invalid A-share symbol {value!r}")
    return code


def _stocks(path: Path, key: str, fields: list[str]) -> pd.DataFrame:
    frame = pq.read_table(
        path, columns=[key, *fields], partitioning=None, use_threads=False
    ).to_pandas()
    if frame.empty or frame[key].isna().any():
        raise ValueError(f"Missing stocks in {path}")
    frame.index = frame.pop(key).map(_symbol)
    if not frame.index.is_unique:
        raise ValueError(f"Duplicate stock in {path}")
    return frame


def _distributions(path: Path):
    """Read once. Interpret amounts only when an event is in the as-of window."""
    if not path.is_file():
        return []
    fields = ["time", "type", *_DISTRIBUTION_FIELDS]
    table = pq.ParquetFile(path).read(columns=fields, use_threads=False)
    if not set(fields).issubset(table.column_names):
        raise ValueError(f"Missing distribution fields in {path}")
    events = []
    for row in table.to_pylist():
        if str(row["type"]) != "1":
            continue
        if pd.isna(row["time"]):
            raise ValueError(f"Missing ex-date in {path}")
        day = pd.Timestamp(row["time"]).strftime("%Y%m%d")
        events.append((day, tuple(row[k] for k in _DISTRIBUTION_FIELDS)))
    return sorted(events, key=lambda event: event[0])


def _adjust(prices, amounts, symbol, day):
    """Forward-adjust pre-event bars using per-ten-share distribution amounts."""
    cash, price, rights, bonus = [
        0.0 if pd.isna(value) else float(value) for value in amounts
    ]
    ratio = 1 + (bonus + rights) / 10
    offset = (price * rights - cash) / 10
    if ratio <= 0 or not np.isfinite([ratio, offset]).all():
        raise ValueError(f"Invalid distribution for {symbol} on {day}")
    prices += offset
    prices /= ratio


class ExtremeBoards:
    """Cache raw daily bars and corporate actions across a batch of target days."""

    def __init__(self, root: Path, days: Iterable[str]):
        self.root = Path(root)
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
            pos = bisect_left(sessions, day)
            if pos == len(sessions) or sessions[pos] != day:
                raise ValueError(f"Unknown trading session {day}")
            if pos < _LOOKBACK:
                raise ValueError(f"Need {_LOOKBACK} prior sessions for {day}")
            self._windows[day] = sessions[pos - _LOOKBACK : pos]
        self._history = {
            p.stem.removeprefix("dt="): p
            for p in (base / "instrument_detail/history").glob("dt=????????.parquet")
        }
        self._dividends = self.root / "3_financial_data/dividend_factors"
        if not self._dividends.is_dir():
            raise FileNotFoundError(self._dividends)
        self._listings = {}
        self._daily = {}
        self._events = {}

    def _eligible(self, prior: str) -> pd.Series:
        stamp = max((s for s in self._history if s <= prior), default=None)
        if stamp is None:
            raise ValueError(f"No dated instrument snapshot on or before {prior}")
        if stamp not in self._listings:
            path = self._history[stamp]
            fields = ["J_start"]
            if "HqDate" in pq.read_schema(path).names:
                fields.append("HqDate")
            snapshot = _stocks(path, "Symbol", fields)
            if "HqDate" in fields and not snapshot.HqDate.astype(str).eq(stamp).all():
                raise ValueError(f"Instrument HqDate disagrees with snapshot {path}")
            # Unlisted instruments can have J_start=0 and quoted placeholder bars.
            birth = pd.to_datetime(
                snapshot.J_start.astype(str), format="%Y%m%d", errors="coerce"
            )
            self._listings[stamp] = birth[~birth.index.str.endswith(".BJ")].dropna()
        listed = self._listings[stamp]
        return listed[listed <= pd.Timestamp(prior) - _LISTING_AGE].sort_index()

    def _bars(self, day: str) -> pd.DataFrame:
        if day not in self._daily:
            path = partition_path(self.root, "1_kline_data/daily_unadjusted", day)
            fields = ["high", "low", "volume"]
            if "time" in pq.read_schema(path).names:
                fields.append("time")
            frame = _stocks(path, "symbol", fields)
            if "time" in frame:
                dates = pd.to_datetime(frame.pop("time"))
                if not dates.eq(pd.Timestamp(day)).all():
                    raise ValueError(f"Daily bar date disagrees with partition {path}")
            self._daily[day] = frame
        return self._daily[day]

    def estimate(self, day: str) -> pd.DataFrame:
        if day not in self._windows:
            raise ValueError(f"Unrequested trading session {day}")
        dates = self._windows[day]
        prior = dates[-1]
        birth = self._eligible(prior)
        active = self._bars(prior).volume.reindex(birth.index).gt(0)
        birth = birth[active]
        symbols = birth.index
        # Stack copies the raw bars so adjustments cannot affect other as-of dates.
        panel = np.stack(
            [self._bars(d).reindex(symbols).to_numpy(dtype=float) for d in dates]
        )
        pre_ipo = pd.to_datetime(dates).to_numpy()[:, None] < birth.to_numpy()[None, :]
        panel[pre_ipo] = np.nan
        for i, symbol in enumerate(symbols):
            if symbol not in self._events:
                self._events[symbol] = _distributions(
                    self._dividends / f"{symbol}.parquet"
                )
            for ex_date, amounts in self._events[symbol]:
                if dates[0] < ex_date <= prior:
                    # The ex-date bar already trades on its new basis.
                    prices = panel[: bisect_left(dates, ex_date), i, :2]
                    _adjust(prices, amounts, symbol, ex_date)

        rows = []
        for name, axis, sign in (("近期新高", 0, 1), ("近期新低", 1, -1)):
            values = panel[:, :, axis] * sign
            # fmax ignores missing bars. A tie with an older extreme qualifies.
            recent = np.fmax.reduce(values[-_RECENT:], axis=0)
            match = recent == np.fmax.reduce(values, axis=0)
            rows.extend((EXTREME_BOARDS[name], name, s) for s in symbols[match])
        return pd.DataFrame(rows, columns=["SectorCode", "SectorName", "Symbol"])
