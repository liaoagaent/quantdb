"""Reconstruct four TDX style boards from the previous session's information.

These are candidate memberships, not archived constituents. The dated instrument
snapshot supplies the share counts and quoted P/B. Never use the live instrument
list or later announcements to fill a gap in that snapshot.
"""

from __future__ import annotations

import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .common import REPO_ROOT, partition_path
from .fin_schema import is_a_share

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.shared.stock_utils import StockCodeUtil  # noqa: E402

STYLE_BOARDS = {
    "微盘股": "880823.SH",
    "微小盘股": "880712.SH",
    "大盘股": "880821.SH",
    "破净资产": "880846.SH",
}
_BARS = "1_kline_data/daily_unadjusted"
_PB_CUTOFF = 0.98
_CAPITAL = (
    "circulating_h_shares",
    "total_capital",
    "restrict_circulating_capital",
    "circulating_capital",
)
_EQUITY = ("tot_shrhldr_eqy_excl_min_int", "other_equity_instruments")


def _date(value) -> str:
    day = str(value)
    if len(day) != 8 or not day.isdigit():
        raise ValueError(f"Expected YYYYMMDD, got {value!r}")
    datetime.strptime(day, "%Y%m%d")
    return day


def _read(path: Path, columns, *, session=None):
    if not path.is_file():
        raise FileNotFoundError(f"Missing style board input: {path}")
    try:
        # Disable hive inference: monthly Tushare files already contain year.
        frame = pq.read_table(
            path,
            columns=columns,
            filters=[("trade_date", "==", session)] if session else None,
            partitioning=None,
            use_threads=False,
        ).to_pandas()
    except (ValueError, TypeError, KeyError, OSError, NotImplementedError) as exc:
        raise ValueError(f"Invalid style board input {path}: {exc}") from exc
    if frame.empty:
        raise ValueError(f"Empty style board input {path} for {session or 'snapshot'}")
    return frame


def _symbols(series, path):
    if not pd.api.types.is_string_dtype(series) or series.isna().any():
        raise ValueError(f"Invalid A-share symbol in {path}")
    codes = series.map(StockCodeUtil.normalize)
    if not codes.map(is_a_share).all():
        raise ValueError(f"Invalid A-share symbol in {path}")
    return codes


def _stocks(path, key, columns):
    frame = _read(path, [key, *columns])
    frame[key] = _symbols(frame[key], path)
    if frame[key].duplicated().any():
        raise ValueError(f"Duplicate stock in {path}")
    return frame.set_index(key)


def _last_report(path, stamp, fields):
    """Select an explicitly disclosed field as of the snapshot, regardless of row order."""
    if not path.is_file():
        return None
    data = (
        pq.ParquetFile(path)
        .read(columns=["m_timetag", "m_anntime", *fields], use_threads=False)
        .to_pydict()
    )
    if not set(fields).union({"m_timetag", "m_anntime"}).issubset(data):
        raise ValueError(f"Missing disclosure fields in {path}")
    candidates = (
        (str(period), str(announced), i)
        for i, (period, announced) in enumerate(
            zip(data["m_timetag"], data["m_anntime"], strict=True)
        )
        if period
        and announced
        and pd.notna(data[fields[0]][i])
        and str(period) <= stamp
        and str(announced) <= stamp
    )
    for period, announced, i in sorted(candidates, reverse=True):
        try:
            _date(period)
            _date(announced)
        except ValueError:
            # Missing and malformed dates cannot establish availability.
            continue
        return [data[key][i] for key in fields]
    return None


class StyleBoards:
    """Read-only estimator. Share one instance across a batch of sessions."""

    def __init__(self, root: Path, tushare: Path):
        self.root = Path(root)
        self.tushare = Path(tushare)
        self._h_shares = {}
        self._stamp = None

    def _previous(self, day):
        path = self.root / "2_base_sector/trading_calendar/trading_days.parquet"
        table = _read(path, ["TradingDate", "IsTradingDay"])
        sessions = table.loc[table.IsTradingDay.eq(1), "TradingDate"].astype(str)
        if day not in set(sessions):
            raise ValueError(f"Unknown trading session {day}")
        earlier = sessions[sessions < day]
        if earlier.empty:
            raise ValueError(f"No previous trading session for {day}")
        return _date(earlier.max())

    def _close(self, day):
        path = partition_path(self.root, _BARS, day)
        close = pd.to_numeric(_stocks(path, "symbol", ["close"]).close)
        if close.isna().any() or not (np.isfinite(close) & close.gt(0)).all():
            raise ValueError(f"Invalid close in {path}")
        return close

    def _snapshot(self, prior):
        history = self.root / "2_base_sector/instrument_detail/history"
        stamps = {
            p.stem.removeprefix("dt="): p for p in history.glob("dt=????????.parquet")
        }
        stamp = max((s for s in stamps if s <= prior), default=None)
        if stamp is None:
            raise ValueError(f"No dated instrument snapshot on or before {prior}")
        if self._stamp != stamp:
            _date(stamp)
            path = stamps[stamp]
            fields = ["J_zgb", "ActiveCapital", "PB_MRQ"]
            columns = ["IsSTGP", *fields]
            if "HqDate" in pq.read_schema(path).names:
                columns.append("HqDate")
            frame = _stocks(path, "Symbol", columns)
            if "HqDate" in frame and not frame.HqDate.astype(str).eq(stamp).all():
                raise ValueError(f"Instrument HqDate disagrees with snapshot {path}")
            frame[fields] = frame[fields].apply(pd.to_numeric, errors="coerce")
            if (
                not frame.IsSTGP.astype(str).isin(["0", "1"]).all()
                or not np.isfinite(frame[fields].to_numpy(dtype=float)).all()
            ):
                raise ValueError(f"Invalid instrument snapshot {path}")
            frame["base_close"] = self._close(stamp)
            self._instruments = frame
            self._stamp = stamp
            self._h_shares.clear()
        return stamp, self._instruments

    @staticmethod
    def _name_flags(path, prior, stocks, code, name, *, mixed=False):
        names = _read(path, [code, name], session=prior)
        if (
            names.isna().any().any()
            or not pd.api.types.is_string_dtype(names[name])
            or names[name].str.strip().eq("").any()
        ):
            raise ValueError(f"Invalid ST names in {path} for {prior}")
        if mixed:
            # Top lists also contain B shares and convertible bonds.
            if not pd.api.types.is_string_dtype(names[code]):
                raise ValueError(f"Invalid security code in {path}")
            symbols = names[code].map(StockCodeUtil.normalize)
            if not symbols.str.fullmatch(r"\d{6}\.(SH|SZ|BJ)").all():
                raise ValueError(f"Invalid security code in {path}")
            names = names.loc[symbols.map(is_a_share)]
        symbols = _symbols(names[code], path)
        if not symbols.isin(stocks.index).any():
            raise ValueError(f"No matching ST names in {path} for {prior}")
        flags = names[name].str.contains("ST|退")
        grouped = flags.groupby(symbols)
        if grouped.nunique().gt(1).any():
            raise ValueError(f"Conflicting ST names in {path} for {prior}")
        return grouped.first().reindex(stocks.index)

    def _stock_flags(self, prior, stocks):
        month = Path(f"year={prior[:4]}") / f"month={prior[4:6]}" / "data.parquet"
        concepts = self.tushare / "kpl_concept_cons" / month
        # KPL covers only a subset. The snapshot flag applies to other stocks.
        flags = self._name_flags(concepts, prior, stocks, "con_code", "con_name")
        result = flags.combine_first(stocks.IsSTGP.astype(str).eq("1")).astype(bool)
        # The prior session's top list can reflect a new ST name before KPL.
        # A missing monthly feed is optional. A present but unusable one is an error.
        top = self.tushare / "top_list" / month
        if not top.exists():
            return result
        return result | self._name_flags(
            top, prior, stocks, "ts_code", "name", mixed=True
        ).eq(True)

    def _foreign(self, symbol, stamp):
        if symbol not in self._h_shares:
            path = self.root / "3_financial_data/capital" / f"{symbol}.parquet"
            row = _last_report(path, stamp, _CAPITAL)
            # Do not infer H shares from a residual alone: B shares and
            # incomplete disclosures can also create a gap.
            shares = 0
            if row and row[0] > 0:
                shares, total, restricted, circulating = row
                if all(pd.notna(x) for x in row):
                    shares = max(shares, total - restricted - circulating)
            self._h_shares[symbol] = shares
        return self._h_shares[symbol]

    def _below_book(self, stocks, stamp, prior):
        ratio = stocks.close / stocks.base_close
        pb = stocks.PB_MRQ * ratio
        # A two-decimal quote only needs refinement when its rounding interval
        # straddles the cutoff. Retain the quote if the filing cannot explain it.
        distance = (stocks.PB_MRQ - _PB_CUTOFF / ratio).abs()
        edge = distance.le(0.005 + 1e-12) & stocks.PB_MRQ.gt(0)
        if edge.any():
            path = partition_path(self.root, "5_technical_derived/valuation", prior)
            total = _stocks(path, "symbol", ["total_capital"]).total_capital
            for symbol in stocks.index[edge]:
                path = self.root / "3_financial_data/balance" / f"{symbol}.parquet"
                row = _last_report(path, stamp, _EQUITY)
                if not row:
                    continue
                net = row[0] - (row[1] or 0)
                if net <= 0:
                    continue
                multiple = total.get(symbol, math.nan) / net
                if (
                    pd.notna(multiple)
                    and round(stocks.at[symbol, "base_close"] * multiple, 2)
                    == stocks.at[symbol, "PB_MRQ"]
                ):
                    pb.at[symbol] = stocks.at[symbol, "close"] * multiple
        return stocks.index[pb.gt(0) & pb.lt(_PB_CUTOFF)]

    def estimate(self, day: str) -> pd.DataFrame:
        """Use the immediately preceding session, never a later or nearest bar."""
        prior = self._previous(_date(day))
        stamp, snapshot = self._snapshot(prior)
        stocks = self._close(prior).to_frame().join(snapshot, how="inner")
        flagged = self._stock_flags(prior, stocks)
        eligible = stocks.loc[
            ~flagged & ~stocks.index.str.endswith(".BJ") & stocks.J_zgb.gt(0)
        ]
        if len(eligible) < 1200:
            raise ValueError(
                f"Insufficient eligible stocks for style boards on {prior}"
            )
        shares = eligible.J_zgb.astype(float)
        for symbol in eligible.index[eligible.ActiveCapital < eligible.J_zgb]:
            shares.at[symbol] -= self._foreign(symbol, stamp)
        if not shares.gt(0).all():
            raise ValueError(f"Invalid domestic share count in snapshot {stamp}")
        order = (eligible.close * shares).sort_index().sort_values(kind="stable").index
        groups = {
            "微盘股": order[:400],
            "微小盘股": order[400:1000],
            "大盘股": order[-200:],
            "破净资产": self._below_book(stocks, stamp, prior),
        }
        return pd.DataFrame(
            [
                (STYLE_BOARDS[name], name, s)
                for name, members in groups.items()
                for s in members
            ],
            columns=["SectorCode", "SectorName", "Symbol"],
        )
