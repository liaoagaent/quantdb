"""Test prior-session TDX board hypotheses without publishing memberships."""

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ashare_daily.common import data_dir, partition_path
from audit_concept_bars import concept_rows, inspect_bars, replay
from audit_l1_l2 import _read_reference, compare
from backend.shared.stock_utils import StockCodeUtil

BOARDS = {
    "昨日涨停": "880863.SH",
    "昨曾涨停": "880874.SH",
    "昨日首板": "880774.SH",
    "昨日连板": "880812.SH",
    "昨ST首板": "880665.SH",
    "昨ST连板": "880556.SH",
    "百元股": "880878.SH",
    "低价股": "880879.SH",
    "昨成交20": "880789.SH",
    "昨日上榜": "880770.SH",
}


def events(bars, previous, limit):
    """Empirical board labels, not price-limit checks for order submission."""
    if (
        limit.empty
        or not limit.index.is_unique
        or not limit.isin(["U", "D", "Z"]).all()
    ):
        raise ValueError("Missing or invalid daily limit records")
    tags = limit.reindex(bars.index).fillna("")
    cents = np.rint(previous.close.reindex(bars.index) * 100)
    bj = bars.index.str.endswith(".BJ")
    pct = np.select([bj, bars.index.str.startswith(("30", "68"))], [30, 20], default=10)
    upper = ((cents * (100 + pct) + np.where(bj, 0, 50)) // 100) / 100
    lower = ((cents * (100 - pct) + np.where(bj, 99, 50)) // 100) / 100
    active = bars.volume.gt(0)
    sealed = active & bars.close.eq(upper) & ~tags.eq("Z")
    touched = (
        active & (bars.high.eq(upper) | tags.eq("Z")) & ~sealed & ~bars.close.eq(lower)
    )
    return sealed, touched, tags.eq("U")


def estimate(daily, limits, top):
    """Use the last six completed trading sessions, newest first."""
    if len(daily) != 6 or len(limits) != 5 or top.empty:
        raise ValueError("Incomplete session history")
    if any(frame.empty or not frame.index.is_unique for frame in daily):
        raise ValueError("Missing daily bars or duplicate symbols")
    f = daily[0]
    statuses = [events(daily[i], daily[i + 1], limit) for i, limit in enumerate(limits)]
    sealed, touched, ordinary = statuses[0]
    prior = [x[0].reindex(f.index, fill_value=False) for x in statuses[1:]]
    first = sealed & ~np.logical_or.reduce(prior)
    chain = sealed & prior[0]
    peak = pd.concat([x.high.reindex(f.index) for x in daily[:5]], axis=1).max(axis=1)
    listed = top.loc[~top.name.str.contains("ST", na=False), "ts_code"]
    # The complement of the vendor U list is a proxy, not a historical ST flag.
    masks = {
        "昨日涨停": sealed,
        "昨曾涨停": touched,
        "昨日首板": first & ordinary,
        "昨日连板": chain & ordinary,
        "昨ST首板": first & ~ordinary,
        "昨ST连板": chain & ~ordinary,
        "百元股": peak.ge(100) & f.close.gt(90),
        "低价股": f.close.le(3),
        "昨成交20": f.amount.rank(ascending=False).le(20),
        "昨日上榜": f.index.isin(listed) & f.index.isin(daily[1].index),
    }
    return pd.DataFrame(
        [
            (BOARDS[name], name, symbol)
            for name, mask in masks.items()
            for symbol in f.index[mask]
        ],
        columns=["SectorCode", "SectorName", "Symbol"],
    )


@lru_cache(maxsize=10)
def daily(root, day):
    path = partition_path(root, "1_kline_data/daily_unadjusted", day)
    return pd.read_parquet(
        path, columns=["symbol", "close", "high", "volume", "amount"]
    ).set_index("symbol")


@lru_cache(maxsize=10)
def records(root, dataset, day):
    path = root / dataset / f"year={day[:4]}" / f"month={day[4:6]}" / "data.parquet"
    col = "limit" if dataset == "limit_list_d" else "name"
    table = pd.read_parquet(
        path, columns=["ts_code", col], filters=[("trade_date", "==", day)]
    )
    table["ts_code"] = table.ts_code.map(StockCodeUtil.normalize)
    return table


def prior_members(root, tushare, day, sessions):
    if day not in sessions:
        raise ValueError(f"Unknown session {day}")
    preceding = sorted([s for s in sessions if s < day], reverse=True)[:6]
    if len(preceding) != 6:
        raise ValueError("Need six previous sessions")
    return estimate(
        [daily(root, d) for d in preceding],
        [
            records(tushare, "limit_list_d", d).set_index("ts_code").limit
            for d in preceding[:5]
        ],
        records(tushare, "top_list", preceding[0]),
    )


def check_members(candidate, archive, prices, boards):
    stats = inspect_bars(candidate, prices, boards).reindex(list(BOARDS.values()))
    stats["sector"] = list(BOARDS)
    stats["members"] = stats.members.fillna(0).astype(int)
    stats["has_bar"] = stats.index.isin(boards.index)
    # Only a screen on rounded board quotes. No tolerance in membership or factor counts.
    stats["aggregate_ok"] = (
        stats.volume_relative.abs().lt(1e-6) & stats.amount_relative.abs().lt(1e-6)
    ).where(stats.has_bar)
    if archive is not None:

        def names(frame):
            return frame.groupby("SectorCode").Symbol.agg(set).to_dict()

        a, b = names(candidate), names(archive)
        stats["member_diff"] = [
            len(a.get(k, set()) ^ b.get(k, set())) for k in stats.index
        ]
    return stats


def replace_boards(base, candidate):
    """An empty predicted board also replaces all old members of that board."""
    if not candidate.SectorCode.isin(BOARDS.values()).all():
        raise ValueError("Unexpected board code")
    unchanged = base.loc[~base.SectorCode.isin(BOARDS.values())]
    return pd.concat([unchanged, candidate], ignore_index=True)


def score_diversity(root, day, base, revised):
    """Score only after both hypothetical member sets are frozen."""
    field = "concept_diversity"
    values = [
        rows.groupby("Symbol").SectorCode.nunique().astype(float).rename(field)
        for rows in (base, revised)
    ]
    path = partition_path(root, "6_ml_datasets/l1_l2_factors", day)
    reference = _read_reference(path).set_index("symbol")
    if not reference.date.eq(pd.Timestamp(day)).all() or reference.empty:
        raise ValueError("Wrong session or empty reference")
    results = []
    for value in values:
        v = value.reindex(reference.index, fill_value=0.0).to_frame()
        check = compare(v, reference[[field]])
        if check.dtype_diff.any() or check.signed_zero_diff.any():
            raise ValueError("Unexpected dtype or signed zero")
        results.append(v[field].ne(reference[field]))
    old, new = results
    return {
        "day": day,
        "rows": len(old),
        "before": old.sum(),
        "after": new.sum(),
        "fixed": (old & ~new).sum(),
        "introduced": (new & ~old).sum(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=data_dir())
    p.add_argument("--tushare", type=Path, required=True)
    p.add_argument("--days", required=True, nargs="+")
    p.add_argument("--bars", type=Path, required=True)
    p.add_argument(
        "--archive", nargs=2, action="append", default=[], metavar=("DAY", "PARQUET")
    )
    p.add_argument(
        "--compare-base",
        type=Path,
        help="Optional fixed membership for retrospective attribution",
    )
    p.add_argument("--raw-root", type=Path, help="Replay ten concept factors using TCK")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.workers < 1 or (args.raw_root and not args.compare_base):
        p.error("Positive workers required. Supply --compare-base for TCK replay")
    archives = dict(args.archive)
    if len(archives) != len(args.archive) or len(set(args.days)) != len(args.days):
        p.error("Duplicate archive or date")
    calendar = pd.read_parquet(
        args.data_dir / "2_base_sector/trading_calendar/trading_days.parquet"
    )
    sessions = set(calendar.loc[calendar.IsTradingDay.eq(1), "TradingDate"].astype(str))
    quotes = pd.read_csv(args.bars, sep="\t", dtype={"day": str})
    base = (
        concept_rows(pd.read_parquet(args.compare_base)) if args.compare_base else None
    )
    rows, scores, factors = [], [], []
    for day in args.days:
        predicted = prior_members(args.data_dir, args.tushare, day, sessions)
        bars = quotes.loc[quotes.day.eq(day)].set_index("code")
        if bars.empty:
            raise ValueError(f"No board bars for {day}")
        archive = (
            concept_rows(pd.read_parquet(archives[day])) if day in archives else None
        )
        stats = check_members(predicted, archive, daily(args.data_dir, day), bars)
        rows.append(stats.assign(day=day))
        if base is not None:
            revised = replace_boards(base, predicted)
            if args.raw_root:
                changes = replay(
                    args.data_dir, args.raw_root, day, revised, args.workers
                )
                factors.append(changes.assign(day=day))
                print(day, changes.different.sum(), flush=True)
            scores.append(score_diversity(args.data_dir, day, base, revised))
    args.output.mkdir(parents=True, exist_ok=True)
    result = pd.concat(rows)
    result.to_csv(args.output / "boards.tsv", sep="\t", index_label="code")
    if scores:
        pd.DataFrame(scores).to_csv(
            args.output / "diversity.tsv", sep="\t", index=False
        )
    if factors:
        pd.concat(factors).to_csv(
            args.output / "factors.tsv", sep="\t", index_label="field"
        )
    print(result.groupby("day")[["has_bar", "aggregate_ok"]].sum().to_string())


if __name__ == "__main__":
    main()
