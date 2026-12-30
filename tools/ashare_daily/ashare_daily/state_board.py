"""Research estimate of TDX 活跃小盘国企 from prior-session information.

The TDX concept labels are one snapshot. Their modification time is a
provenance bound, not an effective date for each member. Looking ahead to
that snapshot requires an explicit retrospective run. Float releases and
the solvency screen are empirical proxies. See activity_limits.md.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterable
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .common import partition_path
from .extreme_boards import _stocks
from .fin_schema import is_a_share
from .momentum_boards import _prices
from .recent_limit_boards import _renamed
from .style_boards import _date, _last_report, _read
from .turnover_board import _changes
from backend.shared.stock_utils import StockCodeUtil

STATE_BOARD = {"活跃小盘国企": "880694.SH"}
_SIZE = 300
_MARKETS = {"0": "SZ", "1": "SH", "2": "BJ"}
_EQUITY = ("total_equity", "tot_liab_shrhldr_eqy")
_FLOAT = ["ActiveCapital", "FreeLtgb", "J_zgb"]


def _state_labels(path: Path) -> set[str]:
    labels = set()
    for line in path.read_text(encoding="gb18030").splitlines():
        row = line.split("|")
        if len(row) < 4 or row[2] != "10001" or "国企改革" not in row[3].split(","):
            continue
        if row[0] not in _MARKETS or len(row[1]) != 6 or not row[1].isdigit():
            raise ValueError(f"Invalid state concept symbol in {path}")
        code = StockCodeUtil.normalize(f"{row[1]}.{_MARKETS[row[0]]}")
        if is_a_share(code):
            if code in labels:
                raise ValueError(f"Duplicate state concept symbol {code}")
            labels.add(code)
    if len(labels) < _SIZE:
        raise ValueError(f"Insufficient state concept labels in {path}")
    return labels


def _locked(holders: pd.DataFrame, symbol: str, day: str) -> float:
    """Large disclosed holders without prior tradable holdings."""
    rows = holders.loc[
        holders.ts_code.eq(symbol) & holders.ann_date.le(day) & holders.end_date.le(day)
    ]
    if rows.empty:
        return 0.0
    latest = rows[rows.end_date.eq(rows.end_date.max())]
    latest = latest[latest.ann_date.eq(latest.ann_date.max())]
    if latest.holder_name.duplicated().any():
        raise ValueError(f"Duplicate shareholder for {symbol} on {day}")
    return latest.loc[
        latest.hold_ratio.gt(5) & latest.hold_float_ratio.eq(0), "hold_amount"
    ].sum()


def _apply_event(capital, symbol, event, holders, day):
    """Apply a matched category-5 transition to float and estimated free float."""
    before = event.hongli_panqianliutong * 10000
    after = event.songgu_qianzongguben * 10000
    if not np.isfinite([before, after]).all() or min(before, after) <= 0:
        return
    if abs(capital.at[symbol, "ActiveCapital"] - before) >= max(200, before * 1e-6):
        return
    delta = after - before
    total = capital.at[symbol, "J_zgb"]
    # Full unlocks can include controlling shareholders. A partial release
    # cannot establish which holder was unlocked.
    if delta > 0 and abs(after - total) < max(200, total * 1e-6):
        delta -= min(_locked(holders, symbol, day), delta)
    capital.at[symbol, "ActiveCapital"] = after
    capital.at[symbol, "FreeLtgb"] = min(after, capital.at[symbol, "FreeLtgb"] + delta)


class StateBoard:
    def __init__(
        self,
        root: Path,
        days: Iterable[str],
        *,
        tdx_root: Path,
        tushare: Path,
        allow_retrospective: bool = False,
    ):
        self.root = Path(root)
        tdx = Path(tdx_root) / "T0002"
        self.label_source = tdx / "signals/extern_sys.txt"
        self.label_timestamp = datetime.fromtimestamp(
            self.label_source.stat().st_mtime, timezone(timedelta(hours=8))
        )
        self.label_date = self.label_timestamp.strftime("%Y%m%d")
        self._labels = _state_labels(self.label_source)
        base = self.root / "2_base_sector"
        cal = _read(
            base / "trading_calendar/trading_days.parquet",
            ["TradingDate", "IsTradingDay"],
        )
        dates = cal.loc[cal.IsTradingDay.eq(1), "TradingDate"].astype(str)
        if not dates.is_unique:
            raise ValueError("Duplicate trading session in calendar")
        self._sessions = sorted(dates)
        history = {
            p.stem.removeprefix("dt="): p
            for p in (base / "instrument_detail/history").glob("dt=????????.parquet")
        }
        self._dates = {}
        self._snapshots = {}
        self._bars = {}
        self._capital = {}
        self.retrospective_days = set()
        for day in set(days):
            pos = bisect_left(self._sessions, _date(day))
            if pos == len(dates) or self._sessions[pos] != day:
                raise ValueError(f"Unknown trading session {day}")
            if pos < 4:
                raise ValueError(f"Need four prior sessions for {day}")
            prior = self._sessions[pos - 1]
            if self.label_date > prior:
                if not allow_retrospective:
                    raise ValueError(
                        f"State labels dated {self.label_date} are later than {prior}"
                    )
                self.retrospective_days.add(day)
            stamp = max((s for s in history if s <= prior), default=None)
            if not stamp or stamp not in self._sessions:
                raise ValueError(f"No dated instrument snapshot through {prior}")
            if stamp not in self._snapshots:
                self._snapshots[stamp] = self._snapshot(history[stamp], stamp)
            self._dates[day] = stamp, prior, pos
        if not self._dates:
            raise ValueError("No requested trading sessions")
        first = min(self._snapshots)
        last = max(prior for _, prior, _ in self._dates.values())
        self._names = _renamed(
            tdx / "hq_cache/profile.dat", {d for d in dates if first < d <= last}
        )
        self._events = _changes(tdx / "hq_cache/gbbq", first, last)
        self._holders = _read(
            Path(tushare) / "top10_holders/top10_holders.parquet",
            [
                "ts_code",
                "ann_date",
                "end_date",
                "holder_name",
                "hold_amount",
                "hold_ratio",
                "hold_float_ratio",
            ],
        )
        self._holders["ts_code"] = self._holders.ts_code.map(StockCodeUtil.normalize)
        for col in ("ann_date", "end_date"):
            self._holders[col] = pd.to_datetime(
                self._holders[col].astype(str), format="%Y%m%d", errors="coerce"
            ).dt.strftime("%Y%m%d")

    def _snapshot(self, path: Path, stamp: str):
        fields = ["J_start", "IsSTGP", *_FLOAT]
        if "HqDate" in pq.read_schema(path).names:
            fields.append("HqDate")
        frame = _stocks(path, "Symbol", fields)
        if "HqDate" in frame and not frame.HqDate.astype(str).eq(stamp).all():
            raise ValueError(f"Instrument HqDate disagrees with snapshot {path}")
        stocks = frame.loc[frame.index.isin(self._labels)].sort_index().copy()
        stocks[_FLOAT] = stocks[_FLOAT].astype(float)
        if (
            len(stocks) < _SIZE
            or not stocks.IsSTGP.astype(str).isin(["0", "1"]).all()
            or not np.isfinite(stocks[_FLOAT].to_numpy()).all()
            or stocks[_FLOAT].lt(0).any().any()
        ):
            raise ValueError(f"Invalid instrument snapshot {path}")
        stocks["listed"] = pd.to_datetime(
            stocks.J_start.astype(str), format="%Y%m%d", errors="coerce"
        )
        return stocks

    def _shares(self, stamp: str, day: str):
        # For a suspended name the last recorded trade can predate the
        # snapshot. Use the snapshot then, still bounded by the prior close.
        day = max(stamp, day)
        if (stamp, day) not in self._capital:
            capital = self._snapshots[stamp][_FLOAT].copy()
            for date, symbol, event in self._events:
                if stamp < date <= day and symbol in capital.index:
                    _apply_event(capital, symbol, event, self._holders, date)
            self._capital[stamp, day] = capital
        return self._capital[stamp, day]

    def _daily(self, day: str):
        if day not in self._bars:
            raw = partition_path(self.root, "1_kline_data/daily_unadjusted", day)
            adj = partition_path(self.root, "1_kline_data/daily_backward", day)
            bars = _prices(raw, day, ["high", "low", "close", "volume", "amount"])
            bars["adjusted"] = _prices(adj, day, ["close"]).close
            if not (
                bars.volume.ge(0)
                & bars.amount.ge(0)
                & bars.adjusted.gt(0)
                & bars.low.gt(0)
                & bars.low.le(bars.close)
                & bars.high.ge(bars.close)
            ).all():
                raise ValueError(f"Invalid daily bars on {day}")
            self._bars[day] = bars
        return self._bars[day]

    def _activity(self, codes, stamp, pos):
        # Accumulate the last four nonzero-volume observations per stock.
        count = np.zeros(len(codes), dtype=int)
        closes = np.empty((4, len(codes)))
        turnover = np.zeros(len(codes))
        for date in reversed(self._sessions[max(0, pos - 35) : pos]):
            idx = np.flatnonzero(count < 4)
            bars = self._daily(date).reindex(codes[idx])
            if bars.isna().any().any():
                raise ValueError(f"Incomplete activity history on {date}")
            live = idx[bars.volume.gt(0).to_numpy()]
            closes[count[live], live] = bars.loc[codes[live], "adjusted"]
            active = live[count[live] < 3]
            part = bars.loc[codes[active]]
            free = self._shares(stamp, date).FreeLtgb.loc[part.index]
            if not free.gt(0).all():
                raise ValueError(f"Invalid free float on {date}")
            turnover[active] += (part.amount * 10000 / part.close / free).to_numpy()
            count[live] += 1
            if (count == 4).all():
                gain = (closes[:-1] / closes[1:] - 1).sum(axis=0)
                return codes[(gain > 0.04 + 1e-12) | (turnover > 0.08)]
        raise ValueError("Need four traded closes within 35 prior sessions")

    def _solvent(self, code: str, prior: str):
        path = self.root / "3_financial_data/balance" / f"{code}.parquet"
        row = _last_report(path, prior, _EQUITY)
        if (
            not row
            or not np.isfinite(np.asarray(row, dtype=float)).all()
            or row[1] <= 0
        ):
            raise ValueError(f"Missing disclosed balance sheet for {code} by {prior}")
        return row[0] / row[1] > 0.02

    def estimate(self, day: str) -> pd.DataFrame:
        if day not in self._dates:
            raise ValueError(f"Unrequested trading session {day}")
        stamp, prior, pos = self._dates[day]
        stocks = self._snapshots[stamp]
        eligible = stocks.listed.le(pd.Timestamp(prior) - pd.Timedelta(days=365))
        eligible &= stocks.IsSTGP.astype(str).eq("0")
        for date, renamed in self._names.items():
            if not stamp < date <= prior:
                continue
            for code in renamed.intersection(stocks.index):
                row = self._daily(date).loc[code]
                previous = self._sessions[bisect_left(self._sessions, date) - 1]
                if (
                    row.volume > 0
                    and row.high == row.low
                    and row.close < self._daily(previous).at[code, "close"]
                ):
                    eligible.at[code] = False
        close = self._daily(prior).close.reindex(stocks.index)
        if close[eligible].isna().any():
            raise ValueError(f"Missing eligible stock on {prior}")
        value = close * self._shares(stamp, prior).ActiveCapital
        codes = stocks.index[eligible & value.ge(8e8)]
        active = self._activity(codes, stamp, pos)
        members = []
        for code in value.loc[active].sort_values(kind="stable").index:
            if self._solvent(code, prior):
                members.append(code)
            if len(members) == _SIZE:
                break
        if len(members) < _SIZE:
            raise ValueError(f"Insufficient eligible state stocks on {prior}")
        return pd.DataFrame(
            {
                "SectorCode": STATE_BOARD["活跃小盘国企"],
                "SectorName": "活跃小盘国企",
                "Symbol": sorted(members),
            }
        )
