"""Audit yesterday's two limit-down boards without reading any factor values.

Use previous-session final IMG when present. A missing file falls back to the
D tag or ten minute closes at the floor. That proxy is tested against all
available IMG books. Its counts are per session, repeated on both board rows.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from ashare_daily.common import data_dir, partition_path
from ashare_daily.l2_io import read_colbin
from audit_concept_bars import concept_rows, inspect_bars
from audit_dynamic_boards import events, records

BOARDS = {"880751.SH": "昨日跌停", "880752.SH": "昨曾跌停"}


def prices(root, day):
    frame = pd.read_parquet(
        partition_path(root, "1_kline_data/daily_unadjusted", day),
        columns=["symbol", "time", "open", "high", "low", "close", "volume", "amount"],
    ).set_index("symbol")
    if (
        frame.empty
        or not frame.index.is_unique
        or frame.index.hasnans
        or not frame.time.dt.strftime("%Y%m%d").eq(day).all()
        or not np.isfinite(frame.drop(columns="time")).all().all()
    ):
        raise ValueError(f"Missing, duplicate or wrong-date stock bars for {day}")
    return frame


def minute_proxy(root, day, floors, tags):
    if floors.empty:
        return pd.Series(index=floors.index, dtype=bool)
    data = pd.read_parquet(
        partition_path(root, "1_kline_data/min1_kline", day),
        columns=["symbol", "time", "close"],
        filters=[("symbol", "in", floors.index.tolist())],
    )
    start = pd.Timestamp(day) + pd.Timedelta(hours=14, minutes=51)
    grid = pd.date_range(start, periods=10, freq="min")
    tail = data.loc[data.time.between(grid[0], grid[-1])]
    table = tail.pivot(index="symbol", columns="time", values="close")
    if (
        not table.columns.equals(grid)
        or set(table.index) != set(floors.index)
        or not np.isfinite(table).all().all()
        or (table <= 0).any().any()
    ):
        raise ValueError(f"Need all ten minute closes for every candidate on {day}")
    flat = np.rint(table * 100).eq(np.rint(floors * 100), axis=0).all(axis=1)
    return flat | tags.reindex(flat.index).eq("D")


def img_lock(path, floor):
    # read_colbin checks the date, symbol and kind against the partition path.
    header, book = read_colbin(path)
    if header["version"] != 2 or not header["record_count"]:
        raise ValueError(f"Expected nonempty IMG v2 file {path}")
    times = book["time_ms"]
    stamp = int(times[-1])
    bid = book["bid_shares"][-1, 0]
    ask_px = book["ask_px"][-1, 0]
    if not (
        150000000 <= stamp <= 235959999
        and stamp // 100000 % 100 < 60
        and stamp // 1000 % 100 < 60
        # Final static frames can drop the subsecond part of the prior quote.
        and stamp // 1000 == int(times.max()) // 1000
        and book["bid_shares_valid"][-1, 0] == 1
        and book["ask_shares_valid"][-1, 0] == 1
        and book["last"][-1] == book["limit_down"][-1] == floor
        and book["ask_shares"][-1, 0] > 0
        and book["bid_px"][-1, 0] == (floor if bid else 0)
        and np.isfinite(ask_px)
        and (ask_px > floor if bid else ask_px == floor)
    ):
        raise ValueError(f"Inconsistent closing IMG book {path}")
    return bid == 0


def predict(
    root,
    raw,
    tushare,
    day,
    sessions,
    *,
    extra_img=None,
    require_img=False,
    evidence=None,
):
    prior = sorted(d for d in sessions if d < day)
    if day not in sessions or len(prior) < 2:
        raise ValueError(f"Need a trading session and two preceding sessions for {day}")
    p = prior[-1]
    bars, prev = prices(root, p), prices(root, prior[-2])
    tags = records(tushare, "limit_list_d", p).set_index("ts_code").limit
    up = events(bars, prev, tags)[0]
    cents = np.rint(prev.close.reindex(bars.index) * 100)
    bj = bars.index.str.endswith(".BJ")
    pct = np.select([bj, bars.index.str.startswith(("30", "68"))], [30, 20], default=10)
    floor = ((cents * (100 - pct) + np.where(bj, 99, 50)) // 100) / 100
    active = bars.volume.gt(0)
    at = active & bars.close.eq(floor)
    locked = minute_proxy(root, p, floor[at], tags)
    errors = []
    checked = 0
    for symbol in locked.index:
        relative = Path(f"dt={p}/img/{symbol}.bin.gz")
        path = raw / relative
        source = "primary"
        # A malformed primary must fail validation, never trigger a fallback.
        if not path.exists() and extra_img is not None:
            path = extra_img / relative
            source = "supplement"
        proxy = bool(locked.loc[symbol])
        if path.exists():
            sealed = img_lock(path, floor.loc[symbol])
            checked += 1
            if sealed != proxy:
                errors.append(symbol)
            locked.loc[symbol] = sealed
        elif require_img:
            raise FileNotFoundError(f"Missing closing book: {relative}")
        else:
            source = "proxy"
        if evidence is not None:
            evidence.append(
                {
                    "day": day,
                    "source_day": p,
                    "symbol": symbol,
                    "source": source,
                    "proxy": proxy,
                    "observed": None if source == "proxy" else bool(locked.loc[symbol]),
                    "img_sha256": ""
                    if source == "proxy"
                    else hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
    sealed = locked.reindex(bars.index, fill_value=False)
    touched = active & bars.low.eq(floor) & bars.close.gt(floor)
    opened = (touched | (at & ~sealed)) & (~up | bars.open.eq(floor))
    groups = {
        code: set(bars.index[mask])
        for code, mask in zip(BOARDS, (sealed, opened), strict=True)
    }
    counts = {
        "source_day": p,
        "img_checked": checked,
        "proxy_used": len(locked) - checked,
        "proxy_errors": len(errors),
        "proxy_error_symbols": ",".join(sorted(errors)),
    }
    return groups, counts


def score(groups, stocks, quotes, archive=None):
    members = pd.DataFrame(
        [(k, BOARDS[k], s) for k, names in groups.items() for s in sorted(names)],
        columns=["SectorCode", "SectorName", "Symbol"],
    )
    if not members.Symbol.isin(stocks.index).all():
        raise ValueError("Missing daily price for a predicted member")
    stats = inspect_bars(members, stocks, quotes).reindex(BOARDS)
    stats["sector"] = list(BOARDS.values())
    stats["members"] = stats.members.fillna(0).astype(int)
    stats["aggregate_ok"] = stats.amount_relative.abs().lt(
        1e-6
    ) & stats.volume_relative.abs().lt(1e-6)
    if archive is not None:
        known = concept_rows(pd.read_parquet(archive))
        actual = known.groupby("SectorCode").Symbol.agg(set)
        if not set(BOARDS).issubset(actual.index):
            raise ValueError(f"Incomplete archived board coverage in {archive}")
        stats["member_diff"] = [len(groups[k] ^ actual[k]) for k in BOARDS]
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=data_dir())
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument(
        "--extra-img", type=Path, help="Second raw directory for missing books only"
    )
    parser.add_argument(
        "--require-img", action="store_true", help="Reject proxy-only stocks"
    )
    parser.add_argument(
        "--book-report",
        type=Path,
        help="Per-stock source, proxy result and input digest",
    )
    parser.add_argument("--tushare", type=Path, required=True)
    parser.add_argument("--bars", type=Path, required=True)
    parser.add_argument("--days", nargs="+", required=True)
    parser.add_argument(
        "--archive", nargs=2, action="append", default=[], metavar=("DAY", "PARQUET")
    )
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    archives = dict(a.archive)
    if (
        len(archives) != len(a.archive)
        or len(set(a.days)) != len(a.days)
        or not set(archives).issubset(a.days)
    ):
        parser.error("Duplicate or unused archive/session")
    if (
        not a.raw_root.is_dir()
        or (a.extra_img and not a.extra_img.is_dir())
        or (
            a.book_report
            and (
                a.book_report.suffix != ".tsv"
                or a.book_report.resolve() in (a.output.resolve(), a.bars.resolve())
            )
        )
        or a.output.suffix != ".tsv"
        or a.output.resolve() == a.bars.resolve()
    ):
        parser.error("Expected existing raw root and separate TSV output")
    cal = pd.read_parquet(
        a.data_dir / "2_base_sector/trading_calendar/trading_days.parquet"
    )
    sessions = set(cal.loc[cal.IsTradingDay.eq(1), "TradingDate"].astype(str))
    evidence = [] if a.book_report else None
    estimates = {
        d: predict(
            a.data_dir,
            a.raw_root,
            a.tushare,
            d,
            sessions,
            extra_img=a.extra_img,
            require_img=a.require_img,
            evidence=evidence,
        )
        for d in a.days
    }
    bars = pd.read_csv(a.bars, sep="\t", dtype={"day": str})
    rows = []
    for day, (groups, counts) in estimates.items():
        quotes = bars.loc[bars.day.eq(day)].set_index("code")
        if not set(BOARDS).issubset(quotes.index):
            raise ValueError(f"Missing board quotes for {day}")
        result = score(groups, prices(a.data_dir, day), quotes, archives.get(day))
        rows.append(result.assign(day=day, **counts))
    table = pd.concat(rows)
    if a.book_report:
        pd.DataFrame(
            evidence,
            columns=[
                "day",
                "source_day",
                "symbol",
                "source",
                "proxy",
                "observed",
                "img_sha256",
            ],
        ).to_csv(a.book_report, sep="\t", index=False)
    table.to_csv(a.output, sep="\t", index_label="code")
    print(
        table.groupby("day").agg(
            {
                "aggregate_ok": "sum",
                "img_checked": "first",
                "proxy_used": "first",
                "proxy_errors": "first",
            }
        )
    )
    return int(
        not table.aggregate_ok.all()
        or ("member_diff" in table and table.member_diff.fillna(0).ne(0).any())
    )


if __name__ == "__main__":
    raise SystemExit(main())
