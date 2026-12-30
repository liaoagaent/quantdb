"""Freeze a same-day A-share universe and inventory independent raw L2 feeds.

Use --prepare once before collection. The inventory is a presence check,
not an assertion about the integrity or equality of any two sources.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ashare_daily.common import partition_path  # noqa: E402
from ashare_daily.fin_schema import is_a_share  # noqa: E402
from backend.shared.stock_utils import StockCodeUtil  # noqa: E402
from capture_today_ths import EVENTS  # noqa: E402


def prepare(day, folder, daily, l1):
    quotes = pd.read_parquet(
        partition_path(daily, "1_kline_data/daily_unadjusted", day)
    )
    factors = pd.read_parquet(
        partition_path(l1, "6_ml_datasets/l1_factors", day), columns=["symbol", "date"]
    )
    for frame, col in [(quotes, "time"), (factors, "date")]:
        if (
            frame.empty
            or frame.symbol.isna().any()
            or not frame.symbol.is_unique
            or not frame.symbol.map(is_a_share).all()
            or not pd.to_datetime(frame[col]).eq(pd.Timestamp(day)).all()
        ):
            raise ValueError(f"Invalid {day} {col} or universe")
    if set(factors.symbol) - set(quotes.symbol):
        raise ValueError("L1 symbols missing from same-day universe")
    if quotes.volume.isna().any() or (quotes.volume < 0).any():
        raise ValueError("Invalid daily volume")
    quotes["factor_pool"] = quotes.symbol.isin(factors.symbol)
    quotes["active"] = quotes.volume.gt(0)
    quotes = quotes.sort_values(
        ["factor_pool", "active", "amount"], ascending=False, kind="stable"
    )
    bj = quotes.symbol.map(StockCodeUtil.exchange).eq("BJ")
    folder.mkdir(parents=True, exist_ok=True)
    groups = {"all": quotes, "hs": quotes[~bj], "bj": quotes[bj]}
    files = [folder / "universe.csv", *(folder / f"{k}.txt" for k in groups)]
    if any(p.exists() for p in files):
        raise FileExistsError("Refusing to change a frozen universe")
    quotes.to_csv(files[0], mode="x", index=False)
    for group, frame in groups.items():
        with (folder / f"{group}.txt").open("x", encoding="utf8") as stream:
            stream.writelines(f"{s}\n" for s in frame.symbol)


def statuses(folder, day):
    """A later empty default-market request cannot invalidate a valid response."""
    states = {}
    for path in folder.glob("manifest*.jsonl"):
        with path.open(encoding="utf8") as stream:
            for line in stream:
                if not line.endswith("\n"):
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if entry["date"] != day:
                    raise ValueError(f"Wrong date in {path.name}")
                key = entry["symbol"], entry["period"]
                if key not in states or entry["status"] == "ok":
                    states[key] = entry["status"]
    return states


def inventory(day, base, raw, wind=None):
    frame = pd.read_csv(base / "universe.csv")
    if (
        frame.empty
        or not frame.symbol.is_unique
        or not frame.symbol.map(is_a_share).all()
        or not pd.to_datetime(frame.time).eq(pd.Timestamp(day)).all()
    ):
        raise ValueError("Invalid input inventory")
    stocks = frame[["symbol", "factor_pool", "active"]].copy()
    stocks["market"] = frame.symbol.map(StockCodeUtil.exchange)
    stocks["stocks"] = 1
    dt = f"dt={day}"
    for kind in ("tck", "img"):
        names = {
            p.name.removesuffix(".bin.gz") for p in (raw / dt / kind).glob("*.bin.gz")
        }
        stocks["hishf_" + kind] = stocks.symbol.isin(names)
    direct = base / "tdx7719" / dt / "symbols"
    stocks["direct_7719"] = stocks.symbol.isin(
        {p.parent.name for p in direct.glob("*/meta.json")}
    )
    main = base / "ths" / dt
    for label, folder in [("ths", main), ("tail", main / "after_1505")]:
        entries = statuses(folder, day)
        keys = []
        for period in (*EVENTS, 4096):
            key = f"{label}_{period}"
            keys.append(key)
            names = {
                p.name.removesuffix(".hd1.zst")
                for p in (folder / str(period)).glob("*.hd1.zst")
            }
            stocks[key + "_status"] = [
                entries.get((s, period), "not_queried") for s in stocks.symbol
            ]
            done = stocks[key + "_status"].eq("ok")
            stocks[key] = done & stocks.symbol.isin(names)
            stocks.loc[done & ~stocks[key], key + "_status"] = "missing_file"
        stocks[label + "_all_streams"] = stocks[keys].all(axis=1)
        stocks[label + "_all_responses"] = (
            stocks[[k + "_status" for k in keys]].isin(["ok", "empty"]).all(axis=1)
        )
    if wind:
        for name, kind in [
            ("行情", "book"),
            ("逐笔成交", "trade"),
            ("逐笔委托", "order"),
        ]:
            stocks["wind_" + kind] = [
                (wind / s / f"{name}.csv").is_file() for s in stocks.symbol
            ]
    return stocks


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--date", required=True)
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--base", type=Path)
    ap.add_argument("--daily", type=Path, default=ROOT / "data/quantdb")
    ap.add_argument("--l1", type=Path, default=ROOT / "data/ashare_build/daily")
    ap.add_argument("--raw", type=Path, default=ROOT / "data/ashare_l2_raw")
    ap.add_argument("--wind-dir", type=Path)
    args = ap.parse_args()
    if datetime.strptime(args.date, "%Y%m%d").strftime("%Y%m%d") != args.date:
        ap.error("Expected YYYYMMDD")
    folder = args.base or ROOT / "data/l2_compare" / args.date
    if args.prepare:
        prepare(args.date, folder, args.daily, args.l1)
        return
    df = inventory(args.date, folder, args.raw, args.wind_dir)
    out = folder / "coverage" / datetime.now().strftime("%H%M%S_%f")
    out.mkdir(parents=True)
    df.to_csv(out / "symbols.csv", index=False)
    report = df.groupby(["market", "active", "factor_pool"]).sum(numeric_only=True)
    report.to_csv(out / "summary.csv")
    print(out)
    print(report.to_string())


if __name__ == "__main__":
    main()
