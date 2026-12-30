"""Collect only pre-2009 daily high/low inputs for the TDX record-board audit.

An explicit, read-only market query. Never fetch automatically during replay.
"""

import argparse
import csv
import time
from pathlib import Path

from ashare_daily.common import data_dir
from ashare_daily.index_update import _tdx_code
from ashare_daily.record_boards import RecordBoards, _EARLY_END
from backend.shared.stock_utils import StockCodeUtil


def history(client, symbol):
    if StockCodeUtil.normalize(symbol) != symbol or not symbol.endswith((".SH", ".SZ")):
        raise ValueError(f"Not a supported early A-share code: {symbol}")
    bars = {}
    # Start at the latest bar. Suspension lengths vary by stock.
    for start in range(0, 12800, 800):
        page = client.bars.get(_tdx_code(symbol), period="day", start=start, count=800)
        for b in page.bars:
            date = b.time.strftime("%Y%m%d")
            if date >= _EARLY_END:
                continue
            if date in bars or not b.high >= b.low > 0:
                raise ValueError(f"Invalid public history: {symbol} {date}")
            bars[date] = (b.high, b.low)
        time.sleep(0.16)
        if len(page.bars) < 800:
            break
    else:
        raise ValueError(f"History page limit for {symbol}")
    if not bars:
        raise ValueError(f"No pre-2009 prices for {symbol}")
    return [(symbol, day, *bars[day]) for day in sorted(bars)]


def main():
    from eltdx import TdxClient

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=data_dir())
    p.add_argument("--days", nargs="+", required=True)
    p.add_argument("--tdx-root", type=Path, required=True)
    p.add_argument("--tushare", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    obj = RecordBoards(
        a.data_dir, a.days, tdx_root=a.tdx_root, tushare=a.tushare, early=a.output
    )
    codes = sorted({s for s, birth in obj.pending if birth < _EARLY_END})
    a.output.mkdir(parents=True, exist_ok=True)
    missing = [s for s in codes if not (a.output / f"{s}.tsv").exists()]
    if missing:
        with TdxClient(timeout=6) as client:
            for symbol in missing:
                rows = history(client, symbol)
                with (a.output / f"{symbol}.tsv").open(
                    "x", newline="", encoding="ascii"
                ) as f:
                    out = csv.writer(f, delimiter="\t", lineterminator="\n")
                    out.writerow(["ts_code", "trade_date", "high", "low"])
                    out.writerows(rows)
    for day in a.days:
        print(day, obj.estimate(day).groupby("SectorName").size().to_dict())
    print("First print lag in days", obj.first_print_lag)


if __name__ == "__main__":
    main()
