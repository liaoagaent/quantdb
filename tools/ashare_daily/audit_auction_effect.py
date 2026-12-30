"""Paired experiment with a few time-only Wind probes and all other inputs TDX."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ashare_daily import l2, tdx_clock, tdx_only
from ashare_daily.common import data_dir, partition_path
from ashare_daily.l2_ref.moments import POWER_RUNTIME
from audit_auction_sample import (
    END,
    START,
    calibrate,
    load_clocks,
    read_wait,
    sample_static,
)
from audit_idle_effect import adjust, needs_replay, open_sample, read_first
from audit_idle_sample import calibrate_idle, read_idle
from audit_l1_l2 import _read_reference, compare


def _worker(task):
    root, clock, evidence, wait, slots = task
    day, symbol, at = clock.day, clock.symbol, clock.slot
    tape, img = tdx_only.load_active(root, day, symbol, require_v2=True)
    frame, trades, orders, _, _ = tdx_clock.factor_frames(tape, img, symbol, evidence)
    observed = frame.seconds[(frame.seconds >= START) & (frame.seconds < END)]
    if (
        frame.attrs["tdx_phase"] != clock.phase
        or frame.attrs["tdx_offset_ms"] != clock.offset_ms
        or frame.attrs["tdx_delayed"] != clock.delayed
        or tuple(observed) != clock.grid
    ):
        raise ValueError(f"{day} {symbol}: stale TDX timing inventory")
    trial = sample_static(frame, at if wait else None)
    source = "unchanged"
    if trial is not frame:
        source = frame.loc[frame.seconds == at, "_row_source"].item()

    def evaluate(q):
        return l2.compute_frames(q.drop(columns="_row_source"), trades, orders, symbol)

    base = evaluate(frame)
    auction = evaluate(trial) if trial is not frame else base
    combined, info = adjust(trial, slots, img, clock) if slots else (trial, {})
    final = evaluate(combined) if combined is not trial else auction
    return symbol, source, base, auction, final, info


def score(before, after, ref, meta):
    if (
        set(before) != set(after)
        or set(before) != set(meta.index)
        or not meta.index.is_unique
    ):
        raise ValueError("Mismatched samples")
    ref = ref.loc[meta.index, l2.L2_COLUMNS]

    def mismatches(values):
        x = pd.DataFrame.from_dict(values, orient="index").loc[
            meta.index, l2.L2_COLUMNS
        ]
        l2.align_count_types(x)
        if compare(x, ref).dtype_diff.any():
            raise ValueError("Factor dtype differs")
        nulls = x.isna() != ref.isna()
        zero = (
            x.eq(0)
            & ref.eq(0)
            & (np.signbit(x.astype(float)) != np.signbit(ref.astype(float)))
        )
        return nulls | (x.ne(ref).fillna(False) & ref.notna()) | zero.fillna(False)

    old, new = mismatches(before), mismatches(after)
    metrics = {
        "tdx_diff": old,
        "trial_diff": new,
        "introduced": new & ~old,
        "fixed": old & ~new,
    }
    stocks = meta.assign(**{k: v.sum(axis=1) for k, v in metrics.items()})
    fields = pd.concat(
        [
            pd.DataFrame(
                {k: v.loc[meta.anchor == a].sum() for k, v in metrics.items()}
            ).assign(anchor=a)
            for a in (False, True)
        ]
    )
    return stocks, fields


def run(args, day, pool):
    names = sorted(
        p.name.removesuffix(".bin.gz")
        for p in (args.raw_root / f"dt={day}" / "tck").glob("*.bin.gz")
    )
    clocks = load_clocks(args.inputs_dir / f"inputs_{day}.tsv", day)
    if sorted(c.symbol for c in clocks) != names:
        raise ValueError("Inconsistent TDX coverage")
    result = calibrate(clocks, lambda s: read_wait(args.wind_root / day / day, day, s))
    print(
        day,
        len(names),
        result.status,
        len(result.anchors),
        len(result.omissions),
        flush=True,
    )
    if result.status != "gap":
        raise ValueError(f"Gap not established for {day}: {result.reason}")
    wind = args.wind_root / day / day
    slots = {}
    anchors = result.anchors
    if args.idle:
        opened = open_sample(clocks, lambda s: read_first(wind, day, s))
        idle = calibrate_idle(clocks, lambda s: read_idle(wind, day, s))
        if idle.reason:
            raise ValueError(f"{day} idle clock: {idle.reason}")
        anchors = anchors | opened.anchors | idle.anchors
        slots = {s: idle.slots[s] | opened.slots.get(s, {}) for s in names}
        print(
            day, len(anchors), idle.bounds, "uncertain", len(idle.uncertain), flush=True
        )
    evidence = tdx_clock.session_clocks(args.raw_root, day, names)
    tasks = []
    for clock in clocks:
        s = clock.symbol
        vote = evidence.get(s)
        proposed = slots.get(s, {})
        wait = s in result.omissions
        if wait or (proposed and needs_replay(clock, proposed, vote)):
            tasks.append((args.raw_root, clock, vote, wait, proposed))
    print(day, "paired replays", len(tasks), flush=True)
    before, after, meta, combined, details = {}, {}, {}, {}, {}
    for sym, source, original, trial, final, info in pool.map(
        _worker, tasks, chunksize=2
    ):
        if sym in result.omissions:
            after[sym] = trial
            meta[sym] = {
                "anchor": sym in result.anchors,
                "source": source,
                "second": result.omissions[sym],
            }
        before[sym] = original
        combined[sym] = final
        details[sym] = {"anchor": sym in anchors, "wait_source": source, **info}
    ref = _read_reference(
        partition_path(data_dir(), "6_ml_datasets/l1_l2_factors", day)
    )
    if sorted(ref.symbol) != names or not ref.date.eq(pd.Timestamp(day)).all():
        raise ValueError("Inconsistent reference identities")

    def report_pair(name, values, metadata, sample):
        stocks, fields = score(
            {s: before[s] for s in values},
            values,
            ref.set_index("symbol"),
            pd.DataFrame.from_dict(metadata, orient="index").fillna(0),
        )
        for label, report in [("symbol", stocks), ("field", fields)]:
            path = args.output / f"{name}_{label}_{day}.tsv"
            report.assign(
                day=day,
                n_stocks=len(names),
                n_anchors=len(sample),
                power_runtime=POWER_RUNTIME,
            ).to_csv(path, sep="\t", index_label=label)
        print(
            name,
            stocks.groupby("anchor")[
                ["tdx_diff", "trial_diff", "introduced", "fixed"]
            ].sum(),
            flush=True,
        )

    report_pair("auction", after, meta, result.anchors)
    if args.idle:
        report_pair("combined", combined, details, anchors)


def summarize_trials(baseline, days, output):
    """Carry forward unchanged symbols only after both paired trials are frozen."""

    def validate_counts(counts):
        if (
            counts.isna().any().any()
            or not all(pd.api.types.is_integer_dtype(t) for t in counts.dtypes)
            or counts.lt(0).any().any()
        ):
            raise ValueError("Expected nonnegative integer counts")

    reference = pd.read_csv(baseline, sep="\t", index_col="field")
    reference = reference.loc[reference.source.eq("L2")]
    if sorted(reference.index) != sorted(l2.L2_COLUMNS):
        raise ValueError("Expected all L2 fields exactly once")
    if not days or len(set(days)) != len(days):
        raise ValueError("Expected distinct trial dates")
    validate_counts(reference[days])
    rows = []
    for day in days:
        table = reference[[day]].rename(columns={day: "base"})
        for label in ("auction", "combined"):
            frame = pd.read_csv(
                output / f"{label}_field_{day}.tsv", sep="\t", dtype={"day": str}
            )
            if (
                not frame.day.eq(day).all()
                or frame.duplicated(["field", "anchor"]).any()
            ):
                raise ValueError("Wrong date or duplicate comparison rows")
            if (
                len(frame) != 2 * len(l2.L2_COLUMNS)
                or frame.field.isna().any()
                or frame.anchor.dtype != bool
                or any(
                    sorted(frame.loc[frame.anchor.eq(k), "field"])
                    != sorted(l2.L2_COLUMNS)
                    for k in (True, False)
                )
            ):
                raise ValueError("Incomplete anchor or held-out comparison")
            cols = ["tdx_diff", "trial_diff", "fixed", "introduced"]
            validate_counts(frame[cols])
            if (
                (frame.fixed > frame.tdx_diff).any()
                or (frame.introduced > frame.trial_diff).any()
                or not (frame.tdx_diff - frame.fixed)
                .eq(frame.trial_diff - frame.introduced)
                .all()
            ):
                raise ValueError("Invalid paired counts")
            metrics = frame.groupby("field")[cols].sum().reindex(table.index)
            if (metrics.tdx_diff > table.base).any():
                raise ValueError("Base counts inconsistent with trial")
            table[label] = table.base - metrics.fixed + metrics.introduced
            table[label + "_introduced"] = metrics.introduced
        rows.append(table.assign(day=day))
    return pd.concat(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("raw-root", "inputs-dir", "wind-root", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--days", required=True, nargs="+")
    p.add_argument(
        "--idle",
        action="store_true",
        help="Also probe the pre-open, lunch and post-close clocks",
    )
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--baseline", type=Path, help="Optional frozen 329-field TSV for --idle totals"
    )
    args = p.parse_args()
    if args.baseline and not args.idle:
        p.error("--baseline requires --idle")
    if not all(day.isdigit() and len(day) == 8 for day in args.days):
        p.error("Expected YYYYMMDD")
    if args.workers < 1 or len(set(args.days)) != len(args.days):
        p.error("Expected distinct dates and positive worker count")
    args.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for day in args.days:
            run(args, day, pool)
    if args.baseline:
        summary = summarize_trials(args.baseline, args.days, args.output)
        summary.to_csv(args.output / "clock_fields.tsv", sep="\t", index_label="field")
        print(summary.groupby("day")[["base", "auction", "combined"]].sum().to_string())


if __name__ == "__main__":
    main()
