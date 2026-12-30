"""Estimate TDX 昨高换手 using the prior session and dated float changes.

The listing age, turnover rounding and Beijing threshold are hypotheses.
The calibration sample cannot distinguish ages 28–35 or exact percentage
ties, and has only two qualifying Beijing observations.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .common import partition_path
from .fin_schema import is_a_share
from .style_boards import StyleBoards, _date, _stocks
from .tdx_dividend import DEFAULT_GBBQ_PATH
from backend.shared.stock_utils import StockCodeUtil

TURNOVER_BOARD = {"昨高换手": "880867.SH"}
_MARKET = {0: "SZ", 1: "SH", 2: "BJ"}


def _records(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing TDX capital history {path}")
    from eltdx.offline import read_gbbq

    return read_gbbq(path)


def _changes(path: Path, start: str, end: str):
    changes = []
    for record in _records(path):
        # Only category 5 stores pre- and post-event float in units of 10,000.
        if record.category != 5 or not start < str(record.datetime) <= end:
            continue
        suffix = _MARKET.get(record.market)
        if suffix is None:
            continue
        symbol = StockCodeUtil.normalize(f"{record.code}.{suffix}")
        if is_a_share(symbol):
            changes.append((_date(record.datetime), symbol, record))
    return sorted(changes, key=lambda row: row[0])


def _float_as_of(capital, changes, stamp, prior):
    result = capital.astype(float).copy()
    for date, symbol, event in changes:
        if not stamp < date <= prior or symbol not in result.index:
            continue
        before = event.hongli_panqianliutong * 10000
        after = event.songgu_qianzongguben * 10000
        if not np.isfinite([before, after]).all() or min(before, after) <= 0:
            continue
        # The dated snapshot reports hundreds of shares, and the event uses
        # float32. Only apply a transition whose previous float matches.
        if abs(result.at[symbol] - before) < max(200, before * 1e-6):
            result.at[symbol] = after
    return result


class TurnoverBoard:
    """One local TDX share-history read per batch. No target-day bars are used."""

    def __init__(
        self,
        root: Path,
        days: Iterable[str],
        tushare: Path,
        *,
        gbbq_path: Path = DEFAULT_GBBQ_PATH,
    ):
        self._style = StyleBoards(root, tushare)
        self._prior = {day: self._style._previous(_date(day)) for day in set(days)}
        self._history = {
            path.stem.removeprefix("dt="): path
            for path in (Path(root) / "2_base_sector/instrument_detail/history").glob(
                "dt=????????.parquet"
            )
        }
        self._snapshots = {}
        self._path = Path(gbbq_path)
        self._events = None

    def _snapshot(self, prior):
        stamp = max((s for s in self._history if s <= prior), default=None)
        if stamp is None:
            raise ValueError(f"No dated instrument snapshot on or before {prior}")
        if stamp not in self._snapshots:
            path = self._history[stamp]
            fields = ["J_start", "IsSTGP", "ActiveCapital"]
            if "HqDate" in pq.read_schema(path).names:
                fields.append("HqDate")
            frame = _stocks(path, "Symbol", fields)
            if "HqDate" in frame and not frame.HqDate.astype(str).eq(stamp).all():
                raise ValueError(f"Instrument HqDate disagrees with snapshot {path}")
            if not frame.IsSTGP.astype(str).isin(["0", "1"]).all():
                raise ValueError(f"Invalid ST flags in {path}")
            self._snapshots[stamp] = frame
        return stamp, self._snapshots[stamp]

    def estimate(self, day: str) -> pd.DataFrame:
        if day not in self._prior:
            raise ValueError(f"Unrequested trading session {day}")
        prior = self._prior[day]
        stamp, stocks = self._snapshot(prior)
        if self._events is None:
            self._events = _changes(
                self._path, min(self._history), max(self._prior.values())
            )
        shares = _float_as_of(stocks.ActiveCapital, self._events, stamp, prior)
        path = partition_path(self._style.root, "1_kline_data/daily_unadjusted", prior)
        fields = ["volume"]
        if "time" in pq.read_schema(path).names:
            fields.append("time")
        bars = _stocks(path, "symbol", fields)
        if (
            "time" in bars
            and not pd.to_datetime(bars.time).eq(pd.Timestamp(prior)).all()
        ):
            raise ValueError(f"Daily bar date disagrees with partition {path}")
        volume = bars.volume.reindex(stocks.index)
        risk = self._style._stock_flags(prior, stocks)
        listed = pd.to_datetime(
            stocks.J_start.astype(str), format="%Y%m%d", errors="coerce"
        )
        mature = listed.le(pd.Timestamp(prior) - pd.Timedelta(days=30))
        eligible = ~risk & mature & shares.gt(0) & volume.gt(0)
        codes = stocks.index
        cutoff = np.select(
            [codes.str.endswith(".BJ"), codes.str.startswith(("30", "68"))],
            [30, 20],
            15,
        )
        percent = (volume / shares.where(shares.gt(0)) * 100).round(2)
        members = codes[eligible & percent.gt(cutoff)].sort_values()
        return pd.DataFrame(
            {
                "SectorCode": TURNOVER_BOARD["昨高换手"],
                "SectorName": "昨高换手",
                "Symbol": members,
            }
        )
