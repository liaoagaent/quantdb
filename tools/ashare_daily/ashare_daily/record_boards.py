"""Retrospective TDX all-time high/low board audit from raw daily prices.

The installed .day files start in 2016. An older bar can disqualify a
candidate, never create one, so read older histories only for local extremes.
Before 2009 use explicitly collected public TDX daily high/low records.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .common import partition_path
from .extreme_boards import _adjust, _distributions, _stocks
from .style_boards import StyleBoards
from backend.shared.stock_utils import StockCodeUtil

RECORD_BOARDS = {"历史新高": "880640.SH", "历史新低": "880641.SH"}
_LOCAL_START = "20160101"
_EARLY_END = "20090101"
_BAR = np.dtype(
    [
        ("date", "<u4"),
        ("open", "<i4"),
        ("high", "<i4"),
        ("low", "<i4"),
        ("close", "<i4"),
        ("amount", "<f4"),
        ("volume", "<u4"),
        ("reserved", "<u4"),
    ]
)


def _native(tdx, symbol, start, end):
    market, digits = StockCodeUtil.split_prefix(symbol)
    if not market:
        raise ValueError(f"Invalid stock {symbol}")
    path = tdx / "vipdoc" / market.lower() / "lday" / f"{market.lower()}{digits}.day"
    if path.stat().st_size % _BAR.itemsize:
        raise ValueError(f"Truncated daily records in {path}")
    data = np.fromfile(path, dtype=_BAR)
    data = data[
        (data["date"] >= int(start)) & (data["date"] <= int(end)) & (data["volume"] > 0)
    ]
    dates = data["date"].astype(np.int64)
    values = np.column_stack([data["high"], data["low"]]) / 100.0
    if (
        (np.diff(dates) <= 0).any()
        or (values <= 0).any()
        or (values[:, 0] < values[:, 1]).any()
    ):
        raise ValueError(f"Invalid local daily records for {symbol}")
    return dates, values


def _extremes(dates, values, events, symbol, sessions):
    """Carry adjusted historical extremes forward, including exact ties."""
    result = {}
    prior = 0
    event = 0
    # Work on a private copy. On a distribution day only older bars change.
    prices = values.copy()
    for session in sorted(sessions):
        count = dates.searchsorted(int(session), side="right")
        while event < len(events) and events[event][0] <= session:
            ex_date, amounts = events[event]
            cut = dates.searchsorted(int(ex_date))
            if cut > 0:
                _adjust(prices[:cut], amounts, symbol, ex_date)
            event += 1
        if count > prior and dates[count - 1] == int(session):
            recent = prices[:count]
            result[session] = (
                recent[-1, 0] == recent[:, 0].max(),
                recent[-1, 1] == recent[:, 1].min(),
            )
        prior = count
    return result


def _check_early(symbol, birth, table):
    """Reject missing coverage, pre-listing quotes and duplicate dates."""
    source = table[table.trade_date.ge(birth)].sort_values("trade_date")
    if source.empty or not source.ts_code.eq(symbol).all():
        raise ValueError(f"Missing earlier history for {symbol}")
    dates = source.trade_date.to_numpy(dtype=np.int64)
    values = source[["high", "low"]].to_numpy(float)
    # The first print can follow the recorded listing date. Record this gap.
    lag = (pd.Timestamp(str(dates[0])) - pd.Timestamp(birth)).days
    if (
        lag > 31
        or (np.diff(dates) <= 0).any()
        or dates[-1] >= int(_LOCAL_START)
        or not np.isfinite(values).all()
        or (values <= 0).any()
        or (values[:, 0] < values[:, 1]).any()
    ):
        raise ValueError(f"Invalid earlier history for {symbol}")
    return dates, values, lag


def _eligible(listed, prior):
    return (pd.Timestamp(prior) - listed).dt.days.gt(365)


class RecordBoards:
    def __init__(self, root, days, *, tdx_root, tushare, early):
        self.early = Path(early)
        self.tushare = Path(tushare)
        self.first_print_lag = {}
        self._result = {}
        engine = StyleBoards(root, tushare)
        cal = pd.read_parquet(
            root / "2_base_sector/trading_calendar/trading_days.parquet"
        )
        dates = cal.loc[cal.IsTradingDay.eq(1), "TradingDate"].astype(str)
        if not days or not dates.is_monotonic_increasing or not dates.is_unique:
            raise ValueError("Missing sessions or invalid calendar")
        self.previous = {}
        by_symbol = {}
        for day in days:
            if day not in set(dates) or not dates.lt(day).any():
                raise ValueError(f"Unknown trading day {day}")
            p = dates[dates.lt(day)].iloc[-1]
            self.previous[day] = p
            stamp, stocks = engine._snapshot(p)
            listing = _stocks(
                root
                / "2_base_sector/instrument_detail/history"
                / f"dt={stamp}.parquet",
                "Symbol",
                ["J_start"],
            )
            listed = pd.to_datetime(
                listing.J_start.astype(str), format="%Y%m%d", errors="coerce"
            )
            eligible = _eligible(listed, p) & ~engine._stock_flags(p, stocks).reindex(
                listed.index, fill_value=True
            )
            raw = _stocks(
                partition_path(root, "1_kline_data/daily_unadjusted", p),
                "symbol",
                ["volume"],
            )
            eligible &= raw.volume.reindex(listed.index).gt(0)
            for symbol, birth in listing.J_start[eligible].astype(str).items():
                by_symbol.setdefault((symbol, birth), []).append(p)
            self._result[p] = []
        self.pending = {}
        distributions = root / "3_financial_data/dividend_factors"
        if not distributions.is_dir():
            raise FileNotFoundError(distributions)
        for (symbol, birth), sessions in by_symbol.items():
            dates, values = _native(
                tdx_root, symbol, max(birth, _LOCAL_START), max(sessions)
            )
            if not np.isin(np.array(sessions, dtype=np.int64), dates).all():
                raise ValueError(f"Missing prior session in local history for {symbol}")
            events = _distributions(distributions / f"{symbol}.parquet")
            candidate = _extremes(dates, values, events, symbol, sessions)
            keep = [p for p, pair in candidate.items() if any(pair)]
            if not keep:
                continue
            if birth < _LOCAL_START:
                self.pending[symbol, birth] = (dates, values, events, keep)
            else:
                self._store(symbol, candidate)

    def _store(self, symbol, hits):
        for p, flags in hits.items():
            for (name, code), hit in zip(RECORD_BOARDS.items(), flags, strict=True):
                if hit:
                    self._result[p].append((code, name, symbol))

    def _finish(self):
        codes = sorted({s for s, _ in self.pending})
        cached = pd.read_parquet(
            self.tushare / "daily",
            columns=["ts_code", "trade_date", "high", "low"],
            filters=[
                ("trade_date", ">=", _EARLY_END),
                ("trade_date", "<", _LOCAL_START),
                ("ts_code", "in", codes),
            ],
        )
        by_stock = dict(tuple(cached.groupby("ts_code")))
        results = []
        for (symbol, birth), (dates, values, events, sessions) in self.pending.items():
            if symbol not in by_stock:
                raise ValueError(f"Missing earlier prices for {symbol}")
            older = by_stock[symbol]
            if birth < _EARLY_END:
                path = self.early / f"{symbol}.tsv"
                extra = pd.read_csv(path, sep="\t", dtype={"trade_date": str})
                if extra.empty or not extra.trade_date.lt(_EARLY_END).all():
                    raise ValueError(f"Invalid early price file {path}")
                older = pd.concat([extra, older], ignore_index=True)
            d, x, gap = _check_early(symbol, birth, older)
            if gap:
                self.first_print_lag[symbol] = gap
            hits = _extremes(
                np.concatenate([d, dates]),
                np.vstack([x, values]),
                events,
                symbol,
                sessions,
            )
            results.append((symbol, hits))
        for symbol, hits in results:
            self._store(symbol, hits)
        self.pending.clear()

    def estimate(self, day):
        if self.pending:
            self._finish()
        return pd.DataFrame(
            sorted(self._result[self.previous[day]]),
            columns=["SectorCode", "SectorName", "Symbol"],
        )
