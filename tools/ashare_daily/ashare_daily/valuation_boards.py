"""Estimate four equal-size TDX valuation boards using dated observations.

P/E rebalances daily and P/B on the preceding week's final session. The
new-listing eligibility rule and the annual fallback are empirical. Their
behavior across holidays and quarterly report changes remains unverified.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .common import partition_path
from .fin_schema import cache_dir
from .style_boards import StyleBoards, _date, _stocks
from .tdx_fin import load_period_matrix
from .turnover_board import _changes
from backend.shared.stock_utils import StockCodeUtil

VALUATION_BOARDS = {
    "高市盈率": "880824.SH",
    "低市盈率": "880826.SH",
    "高市净率": "880827.SH",
    "低市净率": "880829.SH",
}
_SIZE = 200
_BARS = "1_kline_data/daily_unadjusted"
_QUOTE = {"pe_ttm": "StaticPE_TTM", "pb": "PB_MRQ"}
# TDX professional financial fields, one-based.
_ANNUAL = {"pe_ttm": 96, "pb": 271}


def _monday(day: str) -> str:
    date = pd.Timestamp(day)
    return (date - pd.Timedelta(days=date.weekday())).strftime("%Y%m%d")


class ValuationBoards:
    def __init__(
        self,
        root: Path,
        days: Iterable[str],
        *,
        tdx_root: Path,
        tushare: Path,
        announcements: Path | None = None,
    ):
        self.root = Path(root)
        self._style = StyleBoards(self.root, tushare)
        self._tdx = Path(tdx_root)
        self._announcements = (
            Path(announcements)
            if announcements
            else cache_dir() / "announcements.parquet"
        )
        base = self.root / "2_base_sector"
        calendar = pd.read_parquet(
            base / "trading_calendar/trading_days.parquet",
            columns=["TradingDate", "IsTradingDay"],
        )
        trading = calendar.loc[calendar.IsTradingDay.eq(1), "TradingDate"].astype(str)
        if not trading.is_unique:
            raise ValueError("Duplicate trading session in calendar")
        self._sessions = sorted(trading)
        self._dates = {}
        for day in days:
            if _date(day) not in self._sessions:
                raise ValueError(f"Unknown trading session {day}")
            self._dates[day] = self._before(day), self._before(_monday(day))
        self._history = {
            p.stem.removeprefix("dt="): p
            for p in (base / "instrument_detail/history").glob("dt=????????.parquet")
        }
        self._events = None
        self._snapshots = {}
        self._prices = {}
        self._basis = {}
        self._annual = {}
        self._groups = {}
        self.missing_reports: dict[tuple[str, str], tuple[str, ...]] = {}

    def _before(self, day: str) -> str:
        pos = bisect_left(self._sessions, day)
        if not pos:
            raise ValueError(f"No prior session before {day}")
        return self._sessions[pos - 1]

    def _close(self, day):
        if day not in self._prices:
            path = partition_path(self.root, _BARS, day)
            fields = ["close"]
            if "time" in pq.read_schema(path).names:
                fields.append("time")
            frame = _stocks(path, "symbol", fields)
            if (
                "time" in frame
                and not pd.to_datetime(frame.time).eq(pd.Timestamp(day)).all()
            ):
                raise ValueError(f"Daily bar date disagrees with partition {path}")
            if not (np.isfinite(frame.close) & frame.close.gt(0)).all():
                raise ValueError(f"Invalid close in {path}")
            self._prices[day] = frame.close
        return self._prices[day]

    def _snapshot(self, as_of):
        stamp = max((s for s in self._history if s <= as_of), default=None)
        if stamp is None:
            raise ValueError(f"No dated instrument snapshot on or before {as_of}")
        if stamp not in self._snapshots:
            path = self._history[stamp]
            fields = ["J_zgb", "IsSTGP", *_QUOTE.values()]
            if "HqDate" in pq.read_schema(path).names:
                fields.append("HqDate")
            stocks = _stocks(path, "Symbol", fields)
            if "HqDate" in fields and not stocks.HqDate.astype(str).eq(stamp).all():
                raise ValueError(f"Instrument HqDate disagrees with snapshot {path}")
            if not stocks.IsSTGP.astype(str).isin(["0", "1"]).all():
                raise ValueError(f"Invalid ST flags in {path}")
            stocks["J_zgb"] = pd.to_numeric(stocks.J_zgb).astype(float)
            self._snapshots[stamp] = stocks
        return stamp, self._snapshots[stamp]

    def _inverse(self, stamp, stocks, metric):
        """Infer reciprocal earnings or equity without moving the quoted value."""
        key = (stamp, metric)
        if key not in self._basis:
            # The two quote fields use different closing-price timestamps.
            base = self._before(stamp) if metric == "pe_ttm" else stamp
            path = partition_path(self.root, "5_technical_derived/valuation", base)
            precise = _stocks(path, "symbol", [metric])[metric].reindex(stocks.index)
            quote = pd.to_numeric(stocks[_QUOTE[metric]]).astype(float)
            # Refine only a multiple within the quote's cent-rounding interval.
            multiple = precise.where(precise.sub(quote).abs().le(0.0051), quote)
            shares = stocks.J_zgb.where(stocks.J_zgb.gt(0))
            self._basis[key] = multiple / self._close(base) / shares
        return self._basis[key]

    def _new_issue(self, symbol, as_of, metric):
        """Use only an explicitly disclosed preceding annual report."""
        period = f"{int(as_of[:4]) - 1}1231"
        if period not in self._annual:
            archive = self._tdx / "vipdoc/cw" / f"gpcw{period}.zip"
            reports = {}
            if archive.is_file() and self._announcements.is_file():
                dates = pq.read_table(
                    self._announcements,
                    columns=["Symbol", "m_anntime"],
                    filters=[("m_timetag", "==", period)],
                    use_threads=False,
                    partitioning=None,
                ).to_pandas()
                dates["Symbol"] = dates.Symbol.map(StockCodeUtil.normalize)
                dates["m_anntime"] = pd.to_datetime(
                    dates.m_anntime.astype(str), format="%Y%m%d", errors="coerce"
                ).dt.strftime("%Y%m%d")
                disclosed = dates.dropna().groupby("Symbol").m_anntime.min()
                wanted = {s for _, s, _ in self._events if s in disclosed.index}
                report, codes, rows = load_period_matrix(archive, wanted)
                if codes and report != period:
                    raise ValueError(f"Incorrect report date in {archive}")
                for code, row in zip(codes, rows, strict=True):
                    reports[code] = (
                        disclosed[code],
                        {name: row[fn - 1] for name, fn in _ANNUAL.items()},
                    )
            self._annual[period] = reports
        data = self._annual[period].get(symbol)
        if data is None or not period <= data[0] <= as_of:
            return None
        return data[1][metric]

    def _rank(self, as_of, metric):
        key = (as_of, metric)
        if key in self._groups:
            return self._groups[key]
        stamp, stocks = self._snapshot(as_of)
        if self._events is None:
            self._events = _changes(
                self._tdx / "T0002/hq_cache/gbbq",
                min(self._history),
                max(p for p, _ in self._dates.values()),
            )
        close = self._close(as_of)
        inverse = self._inverse(stamp, stocks, metric).reindex(close.index)
        shares = stocks.J_zgb.reindex(close.index).copy()
        missing = set()
        for date, symbol, event in self._events:
            if not stamp < date <= as_of or symbol not in shares.index:
                continue
            before = event.peigujia_qianzongguben * 10000
            after = event.peigu_houzongguben * 10000
            if not np.isfinite([before, after]).all() or after <= 0:
                continue
            old = shares.at[symbol]
            if old > 0:
                if abs(old - before) < max(200, before * 1e-6):
                    shares.at[symbol] = after
                continue
            # A first positive float supplies the new share count. Weekly P/B
            # membership waits until the first full rebalance week.
            if event.hongli_panqianliutong != 0 or event.songgu_qianzongguben <= 0:
                continue
            if metric == "pb" and date >= _monday(as_of):
                continue
            amount = self._new_issue(symbol, as_of, metric)
            if amount is None or not np.isfinite(amount):
                missing.add(symbol)
            elif amount > 0:
                shares.at[symbol] = after
                inverse.at[symbol] = 1 / amount
        self.missing_reports[key] = tuple(sorted(missing))
        risk = self._style._stock_flags(as_of, stocks.reindex(close.index))
        values = inverse * close * shares
        valid = values.gt(0) & np.isfinite(values) & ~risk
        ordered = values[valid].sort_index().sort_values(kind="stable").index
        if len(ordered) < 2 * _SIZE:
            raise ValueError(f"Insufficient {metric} observations on {as_of}")
        self._groups[key] = ordered[:_SIZE], ordered[-_SIZE:]
        return self._groups[key]

    def estimate(self, day: str) -> pd.DataFrame:
        if day not in self._dates:
            raise ValueError(f"Unrequested trading session {day}")
        prior, weekly = self._dates[day]
        low_pe, high_pe = self._rank(prior, "pe_ttm")
        low_pb, high_pb = self._rank(weekly, "pb")
        groups = {
            "高市盈率": high_pe,
            "低市盈率": low_pe,
            "高市净率": high_pb,
            "低市净率": low_pb,
        }
        return pd.DataFrame(
            [
                (VALUATION_BOARDS[name], name, symbol)
                for name, members in groups.items()
                for symbol in sorted(members)
            ],
            columns=["SectorCode", "SectorName", "Symbol"],
        )
