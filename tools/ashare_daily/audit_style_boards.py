"""Audit prior-session style boards and isolate their effect on concept factors.

The rest of each membership snapshot may postdate the session. Never publish
these historical trials or select memberships by factor agreement.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from ashare_daily import l1
from ashare_daily.common import data_dir, partition_path
from ashare_daily.sector_concept import build_sector_members
from ashare_daily.style_boards import STYLE_BOARDS, StyleBoards
from audit_concept_bars import concept_rows, fill_missing, rebuild
from audit_concept_history import (
    RATIO,
    check_snapshot,
    input_dates,
    load_bars,
    ratios,
    select_snapshot,
)
from audit_dynamic_boards import prior_members, replace_boards, score_diversity
from audit_l1_l2 import _read_reference, compare
from audit_limit_down_boards import BOARDS as DOWN_BOARDS
from audit_limit_down_boards import predict as predict_down


def verify_styles(predicted, archive, stock, change, bars, intra):
    codes = set(STYLE_BOARDS.values())
    if (
        set(predicted.SectorCode) != codes
        or not codes.issubset(bars.index)
        or not codes.issubset(intra.code)
    ):
        raise ValueError("Incomplete style board coverage")
    result = check_snapshot(
        predicted,
        stock,
        change,
        bars.loc[bars.index.isin(codes)],
        intra.loc[intra.code.isin(codes)],
    )
    if archive is not None:
        if not codes.issubset(archive.SectorCode):
            raise ValueError("Incomplete style archive")
        target = archive.groupby("SectorCode").Symbol.agg(set)
        trial = predicted.groupby("SectorCode").Symbol.agg(set)
        result["missing"] = [len(target[c] - trial[c]) for c in result.index]
        result["extra"] = [len(trial[c] - target[c]) for c in result.index]
    return result


def replace_styles(base, styles):
    codes = set(STYLE_BOARDS.values())
    if (
        set(styles.SectorCode) != codes
        or not codes.issubset(base.SectorCode)
        or styles.duplicated(["SectorCode", "Symbol"]).any()
        or styles.Symbol.isna().any()
    ):
        raise ValueError("Invalid style membership")
    return pd.concat([base[~base.SectorCode.isin(codes)], styles], ignore_index=True)


def compare_clocks(current, previous, stock, change, bars, five):
    """Measure the raw feed's evidence for stale constituents. Never select by it."""

    def names(rows):
        return rows.groupby("SectorCode").Symbol.agg(set).to_dict()

    a, b = names(current), names(previous)
    different = {c for c in a.keys() | b.keys() if a.get(c) != b.get(c)}
    codes = sorted(different.intersection(five.code))
    if not codes or not codes == sorted(different.intersection(bars.index)):
        raise ValueError("No changed boards or inconsistent bar dates")
    intra = five.loc[five.code.isin(codes)]
    observed = {
        k: intra.pivot(index="code", columns="time", values=k).reindex(codes)
        for k in ("up", "down")
    }
    result = pd.DataFrame(index=change.columns)
    result["boards"] = len(codes)
    result["no_bar"] = len(different) - len(codes)
    for key, frame in (("current", current), ("previous", previous)):
        members = frame[frame.SectorCode.isin(codes)]
        stats = check_snapshot(members, stock, change, bars, intra)
        result[key + "_daily"] = int(stats.daily_ok.sum())
        errors = 0
        for side, flags in (("up", change.gt(0)), ("down", change.lt(0))):
            actual = (
                flags.reindex(members.Symbol, fill_value=False)
                .groupby(members.SectorCode.values)
                .sum()
                .reindex(codes, fill_value=0)
            )
            errors += (actual - observed[side]).abs().sum(axis=0)
        result[key + "_breadth_error"] = errors
    return result


def with_limit_down(base, groups):
    if set(groups) != set(DOWN_BOARDS) or set.intersection(*map(set, groups.values())):
        raise ValueError("Missing or overlapping limit-down boards")
    revised = pd.DataFrame(
        [
            (code, DOWN_BOARDS[code], symbol)
            for code, symbols in groups.items()
            for symbol in sorted(symbols)
        ],
        columns=["SectorCode", "SectorName", "Symbol"],
    )
    return pd.concat(
        [base[~base.SectorCode.isin(DOWN_BOARDS)], revised], ignore_index=True
    )


def paired(before, after, target):
    baseline = compare(before, target)
    result = compare(after, target)
    for summary in (baseline, result):
        if summary.dtype_diff.any() or summary.signed_zero_diff.any():
            raise ValueError("Unexpected type or zero sign")

    def mismatches(frame):
        return (frame.isna() != target.isna()) | (
            frame.ne(target).fillna(False) & target.notna()
        )

    old, new = mismatches(before), mismatches(after)
    result["before"] = baseline.different
    result["fixed"] = (old & ~new).sum()
    result["introduced"] = (~old & new).sum()
    return result[
        [
            "rows",
            "before",
            "different",
            "fixed",
            "introduced",
            "max_abs",
            "one_sided_null",
            "signed_zero_diff",
            "dtype_diff",
        ]
    ]


def trial_day(
    root, raw, day, workers, stock, local, selected, dynamic, styles, down=None
):
    ten = replace_boards(local, dynamic)
    proposals = {
        "ten": ten,
        "fourteen": replace_styles(ten, styles),
        "original": selected,
        "revised": replace_styles(replace_boards(selected, dynamic), styles),
    }
    comparisons = [
        ("ten", "fourteen", "add_four"),
        ("original", "revised", "refresh_all"),
    ]
    if down is not None:
        proposals["sixteen"] = with_limit_down(proposals["fourteen"], down)
        comparisons.append(("fourteen", "sixteen", "add_down"))
    extra = l1._opening_placeholders(root, day, stock.reset_index())
    flow = None
    cache = {}
    frozen = {}
    for key, members in proposals.items():
        pairs = ["SectorCode", "Symbol"]
        digest = hashlib.sha256(
            members[pairs]
            .sort_values(pairs)
            .to_csv(index=False, lineterminator="\n")
            .encode()
        ).hexdigest()
        if digest not in cache:
            if flow is None:
                factors, flow = rebuild(root, raw, day, members, workers)
            else:
                factors = l1.compute_l1_factors(
                    root,
                    day,
                    sector_concept=members,
                    l2_flow_net=flow,
                    prev_l1=pd.DataFrame(columns=["symbol", "fun_np_growth"]),
                ).set_index("symbol")
            amounts = pd.concat([factors.amount, extra.set_index("symbol").amount])
            calc = ratios(amounts, members)
            if not factors[RATIO].equals(calc["flat"].reindex(factors.index)):
                raise ValueError("Disagreement with independent amount replay")
            cache[digest] = (factors.filter(regex="^concept_"), calc["blocks48"])
        computed, block_ratio = cache[digest]
        if (
            computed.shape[1] != 10
            or not computed.index.is_unique
            or not flow.index.isin(computed.index).all()
        ):
            raise ValueError("Incomplete L1 output")
        prediction = computed.loc[flow.index].copy()
        if key in ("original", "revised"):
            prediction[RATIO] = block_ratio.reindex(flow.index)
        frozen[key] = prediction

    # No factor input is used to choose a board, a date or a reduction.
    path = partition_path(root, "6_ml_datasets/l1_l2_factors", day)
    reference = _read_reference(path).set_index("symbol")
    if (
        not reference.date.eq(pd.Timestamp(day)).all()
        or not reference.index.is_unique
        or sorted(reference.index) != sorted(flow.index)
    ):
        raise ValueError("Mismatched merged reference")
    target = reference.loc[flow.index, frozen["ten"].columns]
    return pd.concat(
        [
            paired(frozen[before], frozen[after], target).assign(trial=label)
            for before, after, label in comparisons
        ]
    ).assign(day=day, reference_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=data_dir())
    p.add_argument("--tushare", type=Path, required=True)
    p.add_argument("--days", nargs="+", required=True)
    p.add_argument("--bars", type=Path, required=True)
    p.add_argument("--intraday", type=Path, required=True)
    p.add_argument(
        "--archive", nargs=2, action="append", default=[], metavar=("DAY", "PARQUET")
    )
    p.add_argument("--raw-root", type=Path)
    p.add_argument("--extra-img", type=Path, help="Only for missing --down-img books")
    p.add_argument(
        "--require-img", action="store_true", help="Reject any downside minute proxy"
    )
    p.add_argument("--tdx-root", type=Path)
    p.add_argument("--base-archive", type=Path)
    p.add_argument(
        "--down-img",
        type=Path,
        help="Test two downside boards on diversity and, with --raw-root, all ten factors",
    )
    p.add_argument(
        "--check-lag",
        action="store_true",
        help="Compare the two latest reconstructions with five-minute breadth",
    )
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    archives = dict(args.archive)
    if len(archives) != len(args.archive) or len(set(args.days)) != len(args.days):
        p.error("Duplicate date or archive")
    if args.raw_root and not (args.tdx_root and args.base_archive and args.workers > 0):
        p.error("Replay needs --tdx-root, --base-archive and positive workers")
    if (args.extra_img or args.require_img) and not args.down_img:
        p.error("Use --down-img for supplementary or required IMG coverage")
    if args.extra_img and not args.extra_img.is_dir():
        p.error("Missing supplementary IMG directory")
    if args.down_img and not (args.tdx_root and args.down_img.is_dir()):
        p.error(
            "Diversity comparison needs --tdx-root and an existing --down-img directory"
        )
    root = args.data_dir
    estimator = StyleBoards(root, args.tushare)
    estimates = {day: estimator.estimate(day) for day in args.days}
    if args.raw_root or args.check_lag or args.down_img:
        calendar = pd.read_parquet(
            root / "2_base_sector/trading_calendar/trading_days.parquet"
        )
        sessions = set(
            calendar.loc[calendar.IsTradingDay.eq(1), "TradingDate"].astype(str)
        )
        updates = {d: prior_members(root, args.tushare, d, sessions) for d in args.days}
    if args.check_lag:
        previous = {d: max(s for s in sessions if s < d) for d in args.days}
        combined = {
            d: pd.concat(
                [
                    estimates[d] if d in estimates else estimator.estimate(d),
                    updates[d]
                    if d in updates
                    else prior_members(root, args.tushare, d, sessions),
                ],
                ignore_index=True,
            )
            for d in sorted(set(args.days) | set(previous.values()))
        }
    if args.raw_root or args.down_img:
        local = concept_rows(build_sector_members(tdx_root=args.tdx_root))
    if args.down_img:
        down = {
            d: predict_down(
                root,
                args.down_img,
                args.tushare,
                d,
                sessions,
                extra_img=args.extra_img,
                require_img=args.require_img,
            )
            for d in args.days
        }
    if args.raw_root:
        backup = concept_rows(pd.read_parquet(args.base_archive))
        sources = {
            "local": local,
            "supplemented": fill_missing(backup, local, args.tdx_root),
        }
        stamps = input_dates(args.base_archive, args.tdx_root)
    daily = pd.read_csv(args.bars, sep="\t", dtype={"day": str})
    intra = pd.read_csv(args.intraday, sep="\t", dtype={"day": str})
    details = []
    results = []
    clocks = []
    diversity = []
    for day, predicted in estimates.items():
        stock, change = load_bars(
            root, day, close_only=not (args.raw_root or args.check_lag)
        )
        bars = daily[daily.day.eq(day)].set_index("code")
        five = intra[intra.day.eq(day)]
        archive = (
            concept_rows(pd.read_parquet(archives[day])) if day in archives else None
        )
        stats = verify_styles(
            predicted, archive, stock, change[[1500]], bars, five[five.time.eq(1500)]
        )
        details.append(stats.assign(day=day))
        print(day, "verified", stats.verified_totals.sum(), flush=True)
        if args.down_img and not args.raw_root:
            fourteen = replace_styles(replace_boards(local, updates[day]), predicted)
            groups, coverage = down[day]
            sixteen = with_limit_down(fourteen, groups)
            diversity.append(
                {**score_diversity(root, day, fourteen, sixteen), **coverage}
            )
        if args.check_lag:
            lag = previous[day]
            comparison = compare_clocks(
                combined[day], combined[lag], stock, change, bars, five
            )
            clocks.append(comparison.assign(day=day, previous_day=lag))
        if args.raw_root:
            codes = set().union(*(set(x.SectorCode) for x in sources.values()))
            # Empty boards can lack both bars on a session. Never mix horizons.
            if set(intra.code) != codes or set(bars.index) != set(five.code):
                raise ValueError("Incomplete comparison universe")
            source = select_snapshot(
                {
                    name: int(
                        check_snapshot(
                            m, stock, change, bars, five
                        ).verified_totals.sum()
                    )
                    for name, m in sources.items()
                }
            )
            trial = trial_day(
                root,
                args.raw_root,
                day,
                args.workers,
                stock,
                local,
                sources[source],
                updates[day],
                predicted,
                down[day][0] if args.down_img else None,
            )
            if args.down_img:
                row = trial[trial.trial.eq("add_down")].loc["concept_diversity"]
                diversity.append(
                    {
                        "day": day,
                        "rows": row.rows,
                        "before": row.before,
                        "after": row.different,
                        "fixed": row.fixed,
                        "introduced": row.introduced,
                        **down[day][1],
                    }
                )
            trial["source"] = np.where(trial.trial.eq("refresh_all"), source, "local")
            trial["later_input"] = trial.source.map(stamps).gt(day)
            results.append(trial)
            print(
                day,
                trial.groupby("trial")[["before", "different", "fixed", "introduced"]]
                .sum()
                .to_string(),
                flush=True,
            )
    args.output.mkdir(parents=True, exist_ok=True)
    boards = pd.concat(details)
    for field in ("missing", "extra"):
        if field in boards:
            boards[field] = boards[field].astype("Int64")
    boards.to_csv(args.output / "boards.tsv", sep="\t", index_label="code")
    if diversity:
        pd.DataFrame(diversity).to_csv(
            args.output / "diversity.tsv", sep="\t", index=False
        )
    if clocks:
        pd.concat(clocks).to_csv(
            args.output / "clocks.tsv", sep="\t", index_label="slot"
        )
    if results:
        factors = pd.concat(results)
        factors.to_csv(args.output / "factors.tsv", sep="\t", index_label="field")
        return int(factors.different.any())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
