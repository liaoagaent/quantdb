"""Retrospective diagnostic for TDX concept vintages, independent of target factors.

Select one whole snapshot by board data only. A later snapshot is intentionally
allowed for investigation and explicitly flagged, never archived or published.
"""

import argparse
import csv
import hashlib
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ashare_daily import l1
from ashare_daily.common import data_dir, list_partition_dates, partition_path
from ashare_daily.index_update import _tdx_code
from ashare_daily.sector_concept import build_sector_members
from audit_concept_bars import concept_rows, fill_missing, inspect_bars, rebuild
from audit_dynamic_boards import BOARDS, prior_members
from audit_l1_l2 import _read_reference, compare

RATIO = "concept_volume_ratio"


def input_dates(archive, tdx_root):
    """File stamps can disqualify causal use, but cannot prove contemporaneity."""

    def stamp(path):
        return datetime.fromtimestamp(
            path.stat().st_mtime, timezone(timedelta(hours=8))
        ).strftime("%Y%m%d")

    hq = tdx_root / "T0002/hq_cache"
    local = max(
        stamp(hq / name)
        for name in (
            "tdxzs3.cfg",
            "specgpext.txt",
            "infoharbor_block.dat",
            "spblock.dat",
        )
    )
    return {
        "local": local,
        "supplemented": max(
            local, stamp(archive), stamp(tdx_root / "T0002/signals/extern_sys.txt")
        ),
    }


def fetch_intraday(path, codes, days):
    """Collect five-minute board data only, from the same standard feed as the daily bars."""
    from eltdx import TdxClient

    if (
        not codes
        or len(codes) > 500
        or not all(
            len(k) == 9
            and k.startswith("880")
            and k[:6].isdigit()
            and k.endswith(".SH")
            for k in codes
        )
    ):
        raise ValueError("Expected TDX board symbols")
    with (
        TdxClient(timeout=6) as client,
        path.open("x", newline="", encoding="utf8") as out,
    ):
        w = csv.writer(out, delimiter="\t", lineterminator="\n")
        w.writerow(["code", "day", "time", "volume", "amount", "up", "down"])
        for code in sorted(codes):
            page = client.bars.get(
                _tdx_code(code), period="5m", count=680, bar_time="start"
            )
            w.writerows(
                (
                    code,
                    b.time.strftime("%Y%m%d"),
                    b.time.strftime("%H%M"),
                    b.volume_wire_value,
                    b.amount,
                    b.up_count,
                    b.down_count,
                )
                for b in page.bars
                if b.time.strftime("%Y%m%d") in days
            )
            time.sleep(0.18)


def load_bars(root, day, *, close_only=False):
    def close(date, source):
        return (
            pd.read_parquet(
                partition_path(root, "1_kline_data/" + source, date),
                columns=["symbol", "close"],
            )
            .set_index("symbol")
            .close
        )

    calendar = pd.read_parquet(
        root / "2_base_sector/trading_calendar/trading_days.parquet"
    )
    sessions = calendar.loc[calendar.IsTradingDay.eq(1), "TradingDate"].astype(str)
    if day not in set(sessions) or not sessions.lt(day).any():
        raise ValueError(f"Missing trading session {day}")
    previous = sessions[sessions.lt(day)].max()
    stock = pd.read_parquet(
        partition_path(root, "1_kline_data/daily_backward", day)
    ).set_index("symbol")
    unadjusted = close(day, "daily_unadjusted")
    prev = (close(previous, "daily_backward") * unadjusted / stock.close).round(2)
    five = pd.read_parquet(
        partition_path(root, "1_kline_data/min5_kline", day),
        columns=["symbol", "time", "close"],
    )
    if not five.time.dt.normalize().eq(pd.Timestamp(day)).all():
        raise ValueError("Wrong intraday partition date")
    stamp = five.time.dt.hour * 100 + five.time.dt.minute
    px = five.assign(slot=stamp).pivot(index="symbol", columns="slot", values="close")
    if 1500 not in px or (not close_only and len(px.columns) != 48):
        raise ValueError("Incomplete 5-minute stock clock")
    if close_only:
        # A close-only audit must not infer a last price from an earlier slot.
        px = px[[1500]]
    # Restrict to the stock panel. No price change is claimed for unavailable prices.
    change = (
        px.reindex(stock.index)
        .ffill(axis=1)
        .round(2)
        .sub(prev.reindex(stock.index), axis=0)
    )
    return stock, change


def check_snapshot(members, stock, change, bars, intra):
    if members.duplicated(["SectorCode", "Symbol"]).any():
        raise ValueError("Duplicate concept membership")
    if intra.duplicated(["code", "time"]).any() or not change.index.is_unique:
        raise ValueError("Duplicate price or breadth observations")
    if (
        not change.index.equals(stock.index)
        or not change.columns.is_unique
        or 1500 not in change
        or intra.empty
    ):
        raise ValueError("Mismatch in stock panel or missing closing slot")
    if not set(intra.code).issubset(bars.index):
        raise ValueError("Intraday board missing from the daily feed")
    nslots = intra.groupby("code").time.nunique()
    if not nslots.eq(len(change.columns)).all() or set(intra.time) != set(
        change.columns
    ):
        raise ValueError("Incomplete board bars")
    counts = intra[["up", "down"]].to_numpy(dtype=float)
    if (
        not np.isfinite(counts).all()
        or (counts < 0).any()
        or (counts != np.floor(counts)).any()
    ):
        raise ValueError("Invalid board breadth")
    overview = inspect_bars(members, stock, bars)
    ok = overview.volume_relative.abs().lt(1e-6) & overview.amount_relative.abs().lt(
        1e-6
    )
    comparable = overview.traded.gt(0) & overview.index.isin(intra.code)
    matches = []
    for side, flags in (("up", change.gt(0)), ("down", change.lt(0))):
        actual = (
            flags.reindex(members.Symbol, fill_value=False)
            .groupby(members.SectorCode.values)
            .sum()
        )
        expected = intra.pivot(index="code", columns="time", values=side)
        matches.append(actual.eq(expected.reindex_like(actual)))
    both = matches[0] & matches[1]
    report = overview[
        ["sector", "members", "traded", "volume_relative", "amount_relative"]
    ].copy()
    report["comparable"] = comparable
    report["daily_ok"] = ok & comparable
    report["close_ok"] = both[1500] & comparable
    report["matching_slots"] = both.sum(axis=1).where(comparable)
    report["verified_totals"] = report.daily_ok & report.close_ok
    return report


def select_snapshot(scores):
    """Use neither the factor table nor any per-stock error to select a vintage."""
    if not scores or max(scores.values()) <= 0:
        raise ValueError("No independent board support")
    choices = [k for k, v in scores.items() if v == max(scores.values())]
    if len(choices) != 1:
        raise ValueError("Ambiguous board snapshot")
    return choices[0]


def market_totals(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or not x.size or np.isinf(x).any():
        raise ValueError("Expected daily stock turnover")
    # Experimental only. Preserve the final short block and the original NaN positions.
    return {
        "flat": np.nansum(x),
        "blocks48": np.sum([np.nansum(x[j : j + 48]) for j in range(0, len(x), 48)]),
    }


def ratios(amounts, members):
    if not amounts.index.is_unique:
        raise ValueError("Duplicate amount symbols")
    amounts = amounts.sort_index()
    groups, ids = l1._concept_groups(members, amounts.index)
    x = amounts.to_numpy(dtype=float)
    g = np.array([np.nansum(x[idx]) for idx in groups])
    result = {}
    for method, total in market_totals(x).items():
        values = g / (total if total > 0 else 1.0)
        s = pd.Series(
            [np.nanmean(values[idx]) if idx else 0.0 for idx in ids],
            index=amounts.index,
        )
        result[method] = s.clip(*s.quantile([0.01, 0.99]))
    return result


def compare_day(root, raw, day, workers, members, stock):
    factors, flow = rebuild(root, raw, day, members, workers)
    factors = factors.loc[:, ["amount", *factors.filter(regex="^concept_").columns]]
    extra = l1._opening_placeholders(root, day, stock.reset_index())
    amounts = pd.concat([factors.amount, extra.set_index("symbol").amount])
    calc = ratios(amounts, members)
    if not factors[RATIO].equals(calc["flat"].reindex(factors.index)):
        raise ValueError("Independent amount replay disagrees with the L1 baseline")
    factors = factors.drop(columns="amount")
    trial = factors.assign(**{RATIO: calc["blocks48"].reindex(factors.index)})
    # Do not open the reference until both complete predictions are frozen.
    path = partition_path(root, "6_ml_datasets/l1_l2_factors", day)
    target = _read_reference(path).set_index("symbol")
    if (
        not target.date.eq(pd.Timestamp(day)).all()
        or not target.index.is_unique
        or sorted(target.index) != sorted(flow.index)
    ):
        raise ValueError("Unexpected merged reference universe")
    ref = target[factors.columns]
    if len(ref.columns) != 10:
        raise ValueError("Expected all ten concept columns")
    base = compare(factors.loc[ref.index, ref.columns], ref)
    result = compare(trial.loc[ref.index, ref.columns], ref)
    result["flat_different"] = base.different
    result["exact"] = (
        result.different.eq(0) & result.signed_zero_diff.eq(0) & ~result.dtype_diff
    )
    result["reference_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def held_out_amount(root, day, sources):
    """Fix both member snapshots independently, changing only the reduction order.

    This daily-only control excludes unmatched universes. It does not supply
    historical constituents or cause any choice in the six-session trial.
    """
    stock = pd.read_parquet(
        partition_path(root, "1_kline_data/daily_backward", day),
        columns=["symbol", "amount"],
    ).set_index("symbol")
    x = stock.loc[stock.index.str.endswith((".SH", ".SZ")), "amount"].sort_index()
    ref = (
        pd.read_parquet(
            partition_path(root, "6_ml_datasets/l1_factors", day),
            columns=["symbol", RATIO],
        )
        .set_index("symbol")[RATIO]
        .sort_index()
    )
    stats = {"day": day, "daily_rows": len(x), "reference_rows": len(ref)}
    if not x.index.is_unique or not ref.index.is_unique:
        raise ValueError("Duplicate stock in historical check")
    if not x.index.equals(ref.index):
        yield dict(**stats, status="unmatched_universe")
        return
    for source, members in sources.items():
        trial = ratios(x, members)
        base = trial["flat"].ne(ref)
        new = trial["blocks48"].ne(ref)
        if any(
            a.dtype != ref.dtype
            or ((a == 0) & (ref == 0) & (np.signbit(a) != np.signbit(ref))).any()
            for a in trial.values()
        ):
            raise ValueError("Dtype or signed zero disagreement")
        yield dict(
            **stats,
            status="scored",
            source=source,
            flat=base.sum(),
            blocks48=new.sum(),
            fixed=(base & ~new).sum(),
            introduced=(~base & new).sum(),
        )


def compare_vintages(root, days, sources, proposals):
    """Score all candidate dates, including placebo dates. Never choose one for replay."""
    if not proposals:
        raise ValueError("Empty vintage panel")
    counts = {}
    for candidate, rows in proposals.items():
        if not rows.SectorCode.isin(BOARDS.values()).all():
            raise ValueError("Unexpected dynamic board")
        counts[candidate] = rows.groupby("Symbol").SectorCode.nunique()
    predictions = {}
    for name, rows in sources.items():
        other = rows.loc[~rows.SectorCode.isin(BOARDS.values())]
        fixed = other.groupby("Symbol").SectorCode.nunique()
        for candidate, values in counts.items():
            predictions[name, candidate] = fixed.add(values, fill_value=0)
    for day in days:
        ref = _read_reference(partition_path(root, "6_ml_datasets/l1_l2_factors", day))
        if (
            ref.empty
            or not ref.date.eq(pd.Timestamp(day)).all()
            or ref.symbol.duplicated().any()
        ):
            raise ValueError("Unexpected reference date or universe")
        target = ref.set_index("symbol").concept_diversity
        if not np.isfinite(target).all():
            raise ValueError("Missing diversity")
        for (source, candidate), values in predictions.items():
            delta = values.reindex(target.index, fill_value=0) - target
            yield {
                "day": day,
                "source": source,
                "candidate": candidate,
                "future_candidate": candidate > day,
                "rows": len(target),
                "different": int(delta.ne(0).sum()),
                "absolute_error": float(delta.abs().sum()),
            }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=data_dir())
    p.add_argument("--tdx-root", type=Path, required=True)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--days", nargs="+", required=True)
    p.add_argument("--bars", type=Path, required=True)
    p.add_argument("--intraday", type=Path, required=True)
    p.add_argument("--fetch", action="store_true")
    p.add_argument(
        "--holdout-start",
        help="Check both fixed vintages against earlier standalone L1 sessions",
    )
    p.add_argument("--raw-root", type=Path)
    p.add_argument("--tushare", type=Path)
    p.add_argument(
        "--vintage-start",
        help="Score dynamic-board dates separately, never select by factor errors",
    )
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if bool(args.vintage_start) != bool(args.tushare):
        p.error("Supply both --tushare and --vintage-start for vintage scoring")
    if (
        len(set(args.days)) != len(args.days)
        or args.workers < 1
        or args.intraday.suffix != ".tsv"
    ):
        p.error("Use distinct days, a positive worker count and a TSV cache")
    for day in args.days:
        if datetime.strptime(day, "%Y%m%d").strftime("%Y%m%d") != day:
            p.error("Invalid date")
    local = concept_rows(build_sector_members(tdx_root=args.tdx_root))
    backup = concept_rows(pd.read_parquet(args.archive))
    sources = {
        "supplemented": fill_missing(backup, local, args.tdx_root),
        "local": local,
    }
    source_stamps = input_dates(args.archive, args.tdx_root)
    codes = set().union(*(set(m.SectorCode) for m in sources.values()))
    daily = pd.read_csv(args.bars, sep="\t", dtype={"day": str})
    if args.fetch:
        fetch_intraday(args.intraday, codes, args.days)
    intra = pd.read_csv(args.intraday, sep="\t", dtype={"day": str})
    if set(intra.code) != codes or not set(args.days) <= set(intra.day):
        p.error("Incomplete board cache")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.holdout_start:
        dates = [
            s
            for s in list_partition_dates(args.data_dir, "6_ml_datasets/l1_factors")
            if args.holdout_start <= s < min(args.days)
        ]
        if not dates:
            p.error("No earlier control sessions")
        control = pd.DataFrame(
            row for d in dates for row in held_out_amount(args.data_dir, d, sources)
        )
        for col in ("flat", "blocks48", "fixed", "introduced"):
            if col in control:
                control[col] = control[col].astype("Int64")
        control.to_csv(args.output / "holdout.tsv", sep="\t", index=False)
    details = []
    chosen = []
    trials = []
    for day in args.days:
        stock, change = load_bars(args.data_dir, day)
        ref = daily[daily.day.eq(day)].set_index("code")
        five = intra[intra.day.eq(day)]
        if not set(ref.index) == set(five.code) or not ref.index.is_unique:
            raise ValueError("Mismatch between daily and intraday board names")
        scores = {}
        for source, members in sources.items():
            stats = check_snapshot(members, stock, change, ref, five)
            scores[source] = int(stats.verified_totals.sum())
            details.append(stats.assign(day=day, source=source))
        source = select_snapshot(scores)
        selected = sources[source]
        canonical = selected[["SectorCode", "Symbol"]].sort_values(
            ["SectorCode", "Symbol"]
        )
        digest = hashlib.sha256(
            canonical.to_csv(index=False, lineterminator="\n").encode()
        ).hexdigest()
        chosen.append(
            dict(
                day=day,
                **scores,
                source=source,
                membership_sha256=digest,
                newest_input=source_stamps[source],
                later_input=source_stamps[source] > day,
            )
        )
        print(day, scores, source, flush=True)
        if args.raw_root:
            result = compare_day(
                args.data_dir, args.raw_root, day, args.workers, selected, stock
            )
            trials.append(result.assign(day=day, source=source))
            print(
                day,
                "flat",
                result.flat_different.sum(),
                "blocks48",
                result.different.sum(),
                "exact",
                result.exact.sum(),
                flush=True,
            )
    pd.concat(details).to_csv(args.output / "boards.tsv", sep="\t", index_label="code")
    pd.DataFrame(chosen).to_csv(args.output / "selection.tsv", sep="\t", index=False)
    if args.vintage_start:
        calendar = pd.read_parquet(
            args.data_dir / "2_base_sector/trading_calendar/trading_days.parquet"
        )
        sessions = set(
            calendar.loc[calendar.IsTradingDay.eq(1), "TradingDate"].astype(str)
        )
        proposals = {
            d: prior_members(args.data_dir, args.tushare, d, sessions)
            for d in sorted(sessions)
            if args.vintage_start <= d <= max(args.days)
        }
        scores = pd.DataFrame(
            compare_vintages(args.data_dir, args.days, sources, proposals)
        )
        scores.to_csv(args.output / "vintages.tsv", sep="\t", index=False)
    if trials:
        combined = pd.concat(trials)
        combined.to_csv(args.output / "factors.tsv", sep="\t", index_label="field")
        return int(not combined.exact.all())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
