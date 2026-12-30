"""Validate strength, range, recent extreme and new listing boards.

The fixed local baseline may postdate a test day. Never publish these estimates.
"""

import argparse
import hashlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ashare_daily import l1
from ashare_daily.board_changes import estimate_changes
from ashare_daily.common import data_dir, partition_path
from ashare_daily.extreme_boards import EXTREME_BOARDS, ExtremeBoards
from ashare_daily.issue_board import ISSUE_BOARD, IssueBoard
from ashare_daily.listing_boards import LISTING_BOARDS, ListingBoards
from ashare_daily.margin_board import MARGIN_BOARD, MarginBoard
from ashare_daily.momentum_boards import MOMENTUM_BOARDS, WEAK_BOARD, MomentumBoards
from ashare_daily.movement_boards import MOVEMENT_BOARDS, movement_members
from ashare_daily.recent_limit_boards import RECENT_LIMIT_BOARDS, RecentLimitBoards
from ashare_daily.record_boards import RECORD_BOARDS, RecordBoards
from ashare_daily.sector_concept import build_sector_members
from ashare_daily.state_board import STATE_BOARD, StateBoard
from ashare_daily.style_boards import STYLE_BOARDS, StyleBoards
from ashare_daily.turnover_board import TURNOVER_BOARD, TurnoverBoard
from ashare_daily.valuation_boards import VALUATION_BOARDS, ValuationBoards
from ashare_daily.weekly_boards import WEEKLY_BOARDS, WeeklyBoards
from audit_concept_bars import concept_rows, fill_missing, raw_flow
from audit_concept_history import (
    RATIO,
    check_snapshot,
    input_dates,
    load_bars,
    ratios,
    select_snapshot,
)
from audit_dynamic_boards import (
    BOARDS,
    events,
    prior_members,
    records,
    replace_boards,
    score_diversity,
)
from audit_l1_l2 import _read_reference
from audit_limit_down_boards import prices, predict
from audit_style_boards import paired, replace_styles, with_limit_down


def estimates(engine, day, sessions, down):
    earlier = sorted(d for d in sessions if d < day)
    if day not in sessions or len(earlier) < 6:
        raise ValueError("Need six earlier sessions")
    root = engine.root
    p = earlier[-1]
    bars, prev = prices(root, p), prices(root, earlier[-2])
    idx = bars.index
    listed = pd.Series(idx.isin(prices(root, earlier[-6]).index), index=idx)
    tags = records(engine.tushare, "limit_list_d", p).set_index("ts_code").limit
    sealed = events(bars, prev, tags)[0] | idx.isin(down["880751.SH"])
    stamp, stocks = engine._snapshot(p)
    risk = engine._stock_flags(p, stocks).reindex(idx, fill_value=False)

    def backward(date):
        frame = pd.read_parquet(
            partition_path(root, "1_kline_data/daily_backward", date),
            columns=["symbol", "time", "close"],
        ).set_index("symbol")
        if not frame.time.eq(pd.Timestamp(date)).all() or not frame.index.is_unique:
            raise ValueError("Invalid adjusted bars")
        return frame.close.reindex(idx)

    ref = backward(earlier[-2]) * bars.close / backward(p)
    bases = {"ex_rights": ref, "raw_close": prev.close.reindex(idx)}
    return stamp, {
        key: movement_members(bars, basis, listed, risk, sealed)
        for key, basis in bases.items()
    }


def assess(members, stock, changes, bars, intra, archive, codes):
    if set(members.SectorCode) != codes or not codes.issubset(intra.code):
        raise ValueError("Incomplete movement board coverage")
    result = check_snapshot(
        members, stock, changes, bars.loc[sorted(codes)], intra[intra.code.isin(codes)]
    )
    if archive is not None:
        actual = archive.groupby("SectorCode").Symbol.agg(set)
        trial = members.groupby("SectorCode").Symbol.agg(set)
        if not codes.issubset(actual.index):
            raise ValueError("Incomplete archived groups")
        result["missing"] = [len(actual[c] - trial[c]) for c in result.index]
        result["extra"] = [len(trial[c] - actual[c]) for c in result.index]
    return result


def extend(base, updates, codes=MOVEMENT_BOARDS):
    codes = set(codes)
    if (
        not codes.issubset(base.SectorCode)
        or set(updates.SectorCode) != codes
        or updates.duplicated(["SectorCode", "Symbol"]).any()
        or updates.Symbol.isna().any()
    ):
        raise ValueError("Invalid movement board replacement")
    return pd.concat([base[~base.SectorCode.isin(codes)], updates], ignore_index=True)


BROKEN_BOARD = {"昨日断板": "880963.SH"}


def broken_members(today, yesterday, earlier):
    """A prior ordinary two-session streak followed by a non-sealed close."""
    sealed = today[0]
    eligible = ~sealed
    for flag in (yesterday[0], yesterday[2], earlier[0]):
        if not flag.index.is_unique:
            raise ValueError("Duplicate symbol in streak history")
        eligible &= flag.reindex(sealed.index, fill_value=False)
    return pd.DataFrame(
        {
            "SectorCode": BROKEN_BOARD["昨日断板"],
            "SectorName": "昨日断板",
            "Symbol": sealed.index[eligible],
        }
    )


def broken_streak(root, tushare, day, sessions):
    prior = sorted((d for d in sessions if d < day), reverse=True)[:4]
    if len(prior) != 4:
        raise ValueError("Missing streak history")
    history = [prices(root, date) for date in prior]
    return broken_members(
        *[
            events(
                history[i],
                history[i + 1],
                records(tushare, "limit_list_d", date).set_index("ts_code").limit,
            )
            for i, date in enumerate(prior[:3])
        ]
    )


def additional_groups(tests):
    """Keep the nested trial order fixed across the two baseline snapshots."""
    groups = (
        ("listings", LISTING_BOARDS),
        ("turnover", TURNOVER_BOARD),
        ("momentum", MOMENTUM_BOARDS),
        ("issue", ISSUE_BOARD),
        ("recent_limits", RECENT_LIMIT_BOARDS),
        ("weekly", WEEKLY_BOARDS),
        ("valuation", VALUATION_BOARDS),
        ("broken", BROKEN_BOARD),
        ("margin", MARGIN_BOARD),
        ("records", RECORD_BOARDS),
        ("state", STATE_BOARD),
        ("weak", WEAK_BOARD),
    )
    return [(key, tests[key], codes.values()) for key, codes in groups if key in tests]


def panel(root, day):
    """Use the same raw bar validity and listing placeholders as the full L1 run."""
    fields = ["open", "high", "low", "close", "volume", "amount"]
    history = l1.load_daily_range(
        root,
        "1_kline_data/daily_backward",
        day,
        lookback=320,
        columns=["symbol", "time", *fields],
    )
    extras = l1._opening_placeholders(root, day, history)
    names = {s for s in l1.universe_symbols(root, day) if not s.startswith("920")}
    if not extras.empty:
        history = pd.concat([history, extras], ignore_index=True)
        names.update(extras.symbol)
    mats = l1._pivot(history, fields, sorted(names), day)
    bars = l1._compact_history([mats[k] for k in fields], size=21)
    close, amount = bars[3], bars[5]
    if len(close) != 21 or close.index[-1] != pd.Timestamp(day):
        raise ValueError("Incomplete stock history")
    return close, amount.iloc[-1], extras.symbol


def replay(
    root,
    day,
    raw,
    workers,
    base,
    revised,
    extremes=None,
    *,
    local=None,
    vintage=None,
    groups=(),
    quote_update=None,
):
    if groups and extremes is None:
        raise ValueError("Additional groups require recent extremes")
    if vintage is not None and (local is None or extremes is None):
        raise ValueError(
            "Vintage comparison needs both local and recent extreme groups"
        )
    flow = raw_flow(raw, day, workers)
    close, amount, extra = panel(root, day)
    cols = close.columns
    if not flow.index.isin(cols).all() or flow.index.isin(extra).any():
        raise ValueError("Unexpected active universe")
    today = close.iloc[-1]
    args = (
        cols,
        (today / close.iloc[-6] - 1).to_numpy(),
        (today / close.iloc[-21] - 1).to_numpy(),
        amount.to_numpy(),
        flow.reindex(cols).to_numpy(dtype=float),
    )

    def compute(members):
        data = pd.DataFrame(l1._concept_factors(members, *args))
        if data.shape[1] != 10:
            raise ValueError("Incomplete concept columns")
        data = data.loc[today.notna()].copy()
        l1._clip_cross_section(data)
        return data.loc[flow.index]

    before, after = compute(base), compute(revised)
    trials = [(before, after, "add_movement")]
    if extremes is not None:
        members = extend(revised, extremes, EXTREME_BOARDS.values())
        full = compute(members)
        trials.append((after, full, "add_extremes"))
        trials.append((before, full, "add_seven"))
        for key, updates, codes in groups:
            members = extend(members, updates, codes)
            extended = compute(members)
            trials.append((full, extended, f"add_{key}"))
            full = extended
        if local is not None:
            original = compute(local)
            trials.append((original, full, "all_local"))
    if vintage is not None:

        def blocked(members):
            result = compute(members)
            r = ratios(amount, members)
            if not result[RATIO].equals(r["flat"].reindex(flow.index)):
                raise ValueError("Incompatible concept amount replay")
            result[RATIO] = r["blocks48"].reindex(flow.index)
            return result

        initial, updated, future = vintage
        raw_snapshot = blocked(initial)
        refreshed = blocked(updated)
        proposed = refreshed if future else raw_snapshot
        trials.append((raw_snapshot, refreshed, "all_selected"))
        trials.append((raw_snapshot, proposed, "future_only"))
        if quote_update is not None:
            inferred = blocked(quote_update)
            trials.append((refreshed, inferred, "changes_unconditional"))
            selected = inferred if future else raw_snapshot
            trials.append((proposed, selected, "add_changes"))
            proposed = selected
        trials.append((original, proposed, "vs_local"))
    path = partition_path(root, "6_ml_datasets/l1_l2_factors", day)
    reference = _read_reference(path).set_index("symbol")
    if not reference.date.eq(pd.Timestamp(day)).all() or sorted(
        reference.index
    ) != sorted(flow.index):
        raise ValueError("Wrong factor reference")
    target = reference.loc[flow.index, before.columns]
    return pd.concat(
        [paired(old, new, target).assign(trial=label) for old, new, label in trials]
    ).assign(day=day, reference_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=data_dir())
    p.add_argument("--tushare", type=Path, required=True)
    p.add_argument("--days", nargs="+", required=True)
    p.add_argument("--bars", type=Path, required=True)
    p.add_argument("--intraday", type=Path, required=True)
    p.add_argument("--archive", nargs=2, action="append", default=[])
    p.add_argument("--down-img", type=Path, required=True)
    p.add_argument(
        "--listings", action="store_true", help="Also test five new listing groups"
    )
    p.add_argument(
        "--activity", action="store_true", help="Add turnover and momentum groups"
    )
    p.add_argument(
        "--issue", action="store_true", help="Also test adjusted issue prices"
    )
    p.add_argument(
        "--recent-limits", action="store_true", help="Add two recent limit groups"
    )
    p.add_argument(
        "--infer-changes",
        action="store_true",
        help="Test small changes inferred from same-day TDX board quotes",
    )
    p.add_argument(
        "--triples",
        action="store_true",
        help="Try three changes when no smaller change fits",
    )
    p.add_argument("--extra-img", type=Path)
    p.add_argument(
        "--extremes", action="store_true", help="Also test 250-session high/low groups"
    )
    p.add_argument(
        "--close-only", action="store_true", help="Check only the 15:00 slot"
    )
    p.add_argument("--raw-root", type=Path, help="Also replay all ten concept factors")
    p.add_argument("--tdx-root", type=Path)
    p.add_argument(
        "--vintages",
        action="store_true",
        help="Test refreshing only postdated core snapshots. Retrospective only.",
    )
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--extended", action="store_true", help="Test weekly activity and PE/PB groups"
    )
    p.add_argument(
        "--early-bars",
        type=Path,
        help="TDX pre-2009 cache. Also test broken streaks, margin and record groups",
    )
    p.add_argument(
        "--retrospective-state",
        action="store_true",
        help="Allow later state labels and test the weak group with quote inference",
    )
    a = p.parse_args()
    archives = dict(a.archive)
    if a.listings and not a.extremes:
        p.error("Use --extremes when testing --listings")
    if a.activity and not (a.listings and a.tdx_root):
        p.error("Use --listings and --tdx-root when testing --activity")
    if a.issue and not a.activity:
        p.error("Use --activity when testing --issue")
    if a.recent_limits and not a.activity:
        p.error("Use --activity when testing --recent-limits")
    if a.extended and not a.activity:
        p.error("Use --activity when testing --extended")
    if a.early_bars and not (a.extended and a.early_bars.is_dir()):
        p.error("Require --extended and a pre-2009 daily bar directory")
    if a.retrospective_state and not (a.early_bars and a.infer_changes):
        p.error(
            "Require --early-bars and --infer-changes for retrospective state labels"
        )
    if a.infer_changes and not (a.activity and a.vintages):
        p.error("Use --activity and --vintages when testing --infer-changes")
    if a.triples and not a.infer_changes:
        p.error("Use --infer-changes when testing --triples")
    if (
        len(archives) != len(a.archive)
        or len(set(a.days)) != len(a.days)
        or not set(archives).issubset(a.days)
    ):
        p.error("Duplicate or unused day")
    if a.raw_root and (not a.tdx_root or a.workers < 1):
        p.error("Replay requires --tdx-root and positive workers")
    if a.vintages and not (a.tdx_root and a.extremes and len(archives) == 2):
        p.error(
            "Vintage comparison requires --tdx-root, --extremes and two dated archives"
        )
    if not a.down_img.is_dir() or (a.extra_img and not a.extra_img.is_dir()):
        p.error("Missing raw IMG directory")
    root = a.data_dir
    engine = StyleBoards(root, a.tushare)
    extremes = ExtremeBoards(root, a.days) if a.extremes else None
    listings = ListingBoards(root, a.days, extreme=extremes) if a.listings else None
    if a.activity:
        turnover = TurnoverBoard(
            root, a.days, a.tushare, gbbq_path=a.tdx_root / "T0002/hq_cache/gbbq"
        )
        momentum = MomentumBoards(
            root,
            a.days,
            tushare=a.tushare,
            gbbq_path=a.tdx_root / "T0002/hq_cache/gbbq",
        )
    issues = IssueBoard(root, a.days, a.tushare, listings=listings) if a.issue else None
    if a.recent_limits:
        recent = RecentLimitBoards(root, a.days, tushare=a.tushare, tdx_root=a.tdx_root)
    if a.extended:
        weekly = WeeklyBoards(root, a.days, tdx_root=a.tdx_root, tushare=a.tushare)
        valuation = ValuationBoards(
            root, a.days, tdx_root=a.tdx_root, tushare=a.tushare
        )
    if a.early_bars:
        margin = MarginBoard(root, a.days, tdx_root=a.tdx_root, tushare=a.tushare)
        record = RecordBoards(
            root, a.days, tdx_root=a.tdx_root, tushare=a.tushare, early=a.early_bars
        )
    if a.retrospective_state:
        state = StateBoard(
            root,
            a.days,
            tdx_root=a.tdx_root,
            tushare=a.tushare,
            allow_retrospective=True,
        )
    group_codes = {
        "ex_rights": set(MOVEMENT_BOARDS),
        "raw_close": set(MOVEMENT_BOARDS),
        "extremes": set(EXTREME_BOARDS.values()),
        "listings": set(LISTING_BOARDS.values()),
        "turnover": set(TURNOVER_BOARD.values()),
        "momentum": set(MOMENTUM_BOARDS.values()),
        "issue": set(ISSUE_BOARD.values()),
        "recent_limits": set(RECENT_LIMIT_BOARDS.values()),
        "weekly": set(WEEKLY_BOARDS.values()),
        "valuation": set(VALUATION_BOARDS.values()),
        "broken": set(BROKEN_BOARD.values()),
        "margin": set(MARGIN_BOARD.values()),
        "records": set(RECORD_BOARDS.values()),
        "state": set(STATE_BOARD.values()),
        "weak": set(WEAK_BOARD.values()),
    }
    cal = pd.read_parquet(root / "2_base_sector/trading_calendar/trading_days.parquet")
    sessions = set(cal.loc[cal.IsTradingDay.eq(1), "TradingDate"].astype(str))
    daily = pd.read_csv(a.bars, sep="\t", dtype={"day": str})
    intra = pd.read_csv(a.intraday, sep="\t", dtype={"day": str})
    if a.raw_root or a.vintages:
        local = concept_rows(build_sector_members(tdx_root=a.tdx_root))
    if a.vintages:
        older, newer = sorted(archives)
        first = Path(archives[older])
        sources = {
            "supplemented": fill_missing(
                concept_rows(pd.read_parquet(first)), local, a.tdx_root
            ),
            "local": local,
        }
        stamps = {"supplemented": older, "local": newer}
        input_stamps = input_dates(first, a.tdx_root)
        # The latest archive is for checking the seven reconstructed groups.
        # The local trial uses the original TDX files, not the merged archive.
        backup_stamp = datetime.fromtimestamp(
            first.stat().st_mtime, timezone(timedelta(hours=8))
        ).strftime("%Y%m%d")
        if backup_stamp != older or input_stamps["local"] != newer:
            raise ValueError("Core source date disagrees with the board files")
    diagnostics, inferred = [], []
    reports, factors = [], []
    for day in a.days:
        down, counts = predict(
            root,
            a.down_img,
            a.tushare,
            day,
            sessions,
            extra_img=a.extra_img,
            require_img=True,
        )
        stamp, tests = estimates(engine, day, sessions, down)
        if extremes is not None:
            tests["extremes"] = extremes.estimate(day)
        if listings is not None:
            tests["listings"] = listings.estimate(day)
        if a.activity:
            tests["turnover"] = turnover.estimate(day)
            tests["momentum"] = momentum.estimate(day)
        if issues is not None:
            tests["issue"] = issues.estimate(day)
        if a.recent_limits:
            tests["recent_limits"] = recent.estimate(day)
        if a.extended:
            tests["weekly"] = weekly.estimate(day)
            tests["valuation"] = valuation.estimate(day)
        if a.early_bars:
            tests["broken"] = broken_streak(root, a.tushare, day, sessions)
            tests["margin"] = margin.estimate(day)
            tests["records"] = record.estimate(day)
        if a.retrospective_state:
            tests["state"] = state.estimate(day)
            tests["weak"] = momentum.weak(day)
        groups = additional_groups(tests)
        stock, changes = load_bars(root, day, close_only=a.close_only)
        archive = (
            concept_rows(pd.read_parquet(archives[day])) if day in archives else None
        )
        for key, members in tests.items():
            result = assess(
                members,
                stock,
                changes,
                daily[daily.day.eq(day)].set_index("code"),
                intra[intra.day.eq(day) & intra.time.isin(changes.columns)],
                archive,
                group_codes[key],
            )
            if key == "issue":
                result["missing_prices"] = ",".join(issues.missing_prices[day])
            if key == "valuation":
                prior, weekly_close = valuation._dates[day]
                pe = result.sector.str.endswith("市盈率")
                result["valuation_day"] = np.where(pe, prior, weekly_close)
                result["missing_reports"] = np.where(
                    pe,
                    ",".join(valuation.missing_reports[prior, "pe_ttm"]),
                    ",".join(valuation.missing_reports[weekly_close, "pb"]),
                )
            if key == "margin":
                balance_day = sorted(d for d in sessions if d < day)[-2]
                result["missing_balances"] = ",".join(
                    margin.missing_balances[balance_day]
                )
            if key == "state":
                result["state_label_time"] = state.label_timestamp.isoformat()
                result["state_later"] = day in state.retrospective_days
            reports.append(
                result.assign(
                    day=day,
                    basis=key,
                    stock_snapshot=stamp,
                    source_day=counts["source_day"],
                    slots_checked=len(changes.columns),
                )
            )
            print(
                day,
                key,
                int(result.verified_totals.sum()),
                int(result.matching_slots.sum()),
                flush=True,
            )
        if a.raw_root or a.vintages:
            update = prior_members(root, a.tushare, day, sessions)
            styles = engine.estimate(day)
            base = with_limit_down(
                replace_styles(replace_boards(local, update), styles), down
            )
            revised = extend(base, tests["ex_rights"])
        vintage = quote_update = None
        if a.vintages:
            bars = daily[daily.day.eq(day)].set_index("code")
            close = intra[intra.day.eq(day) & intra.time.eq(1500)]
            if set(close.code) != set(bars.index):
                raise ValueError("Incomplete board quote universe")
            votes = {
                key: int(
                    check_snapshot(
                        frame, stock, changes[[1500]], bars, close
                    ).verified_totals.sum()
                )
                for key, frame in sources.items()
            }
            source = select_snapshot(votes)
            chosen = sources[source]
            current = with_limit_down(
                replace_styles(replace_boards(chosen, update), styles), down
            )
            updated = extend(
                extend(current, tests["ex_rights"]),
                tests["extremes"],
                EXTREME_BOARDS.values(),
            )
            for _, updates, codes in groups:
                updated = extend(updated, updates, codes)
            future = stamps[source] > day
            vintage = chosen, updated, future
            if a.infer_changes:
                protected = (
                    set(BOARDS.values()) | set(STYLE_BOARDS.values()) | set(down)
                )
                protected.update(set().union(*(group_codes[k] for k in tests)))
                # The weak rule is provisional. Keep both its unmodified result
                # and any independently inferred correction in the audit.
                if "weak" in tests:
                    protected.difference_update(group_codes["weak"])
                quote_update, details = estimate_changes(
                    updated,
                    stock,
                    changes,
                    bars,
                    close.set_index("code").loc[bars.index],
                    protected=protected,
                    triples=a.triples,
                )
                if not details.empty:
                    observed = intra[
                        intra.day.eq(day) & intra.time.isin(changes.columns)
                    ]
                    for label, rows in (("old", updated), ("new", quote_update)):
                        check = check_snapshot(
                            rows, stock, changes, bars, observed
                        ).loc[details.code]
                        if label == "new" and not check.verified_totals.all():
                            raise ValueError(
                                "Inferred members fail independent board check"
                            )
                        details[label + "_slots"] = check.matching_slots.to_numpy(int)
                    inferred.append(details.assign(day=day, applied=future))
            info = {
                "day": day,
                **votes,
                "source": source,
                "core_day": stamps[source],
                "refresh": future,
                "later_input": input_stamps[source] > day,
            }
            if not a.raw_root:
                candidate = updated if quote_update is None else quote_update
                info.update(score_diversity(root, day, chosen, candidate))
            diagnostics.append(info)
        if a.raw_root:
            result = replay(
                root,
                day,
                a.raw_root,
                a.workers,
                base,
                revised,
                tests.get("extremes"),
                local=local,
                vintage=vintage,
                groups=groups,
                quote_update=quote_update,
            )
            print(
                day,
                result.groupby("trial")[["before", "different", "fixed", "introduced"]]
                .sum()
                .to_string(),
                flush=True,
            )
            factors.append(result)
    a.output.mkdir(parents=True, exist_ok=True)
    table = pd.concat(reports)
    for name in ("missing", "extra"):
        if name in table:
            table[name] = table[name].astype("Int64")
    table.to_csv(a.output / "boards.tsv", sep="\t", index_label="code")
    if diagnostics:
        pd.DataFrame(diagnostics).to_csv(
            a.output / "vintages.tsv", sep="\t", index=False
        )
    if inferred:
        pd.concat(inferred).to_csv(a.output / "changes.tsv", sep="\t", index=False)
    if factors:
        table = pd.concat(factors)
        table.to_csv(a.output / "factors.tsv", sep="\t", index_label="field")
        return int(table.different.any())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
