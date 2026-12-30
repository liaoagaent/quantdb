"""Does one deterministic 12:53 decision suffice for identical TDX timing evidence?

Replay *both* arms for the entire phase cohort before opening any reference.
The lower bound applies only to a binary decision with these timing features
and the remainder of the clock fixed. No inferred stock-level fixes are used.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from ashare_daily.common import data_dir, partition_path
from ashare_daily.snapshot_clock import _lunch_grid
from audit_auction_effect import score
from audit_idle_sample import read_idle
from audit_l1_l2 import _read_reference
from audit_midday_1253 import AT, _manifest, evaluate
from audit_tdx_only import _digest
from audit_tdx_phase_resolution import raw_record

FEATURES = [
    "day",
    "channel",
    "offset_ms",
    "wait_phase",
    "delayed",
    "first_ms",
    "last_ms",
    "native_1253",
    "sub_10ms_events",
    "lunch_events",
    "cadence",
]


def replay(job):
    raw, c, row = job
    item = raw_record(raw, c, row)
    if item["status"] != "matched" or item["offset_errors"] or item["lunch_events"]:
        raise ValueError("Cannot establish idle phase")
    keep = AT in _lunch_grid(c.step, c.phase, c.offset_ms, delayed=c.delayed)
    info, base, other = evaluate(
        (raw, c, keep, row.img_sha256, row.tck_sha256, row.clock_sha256, None)
    )
    if "reason" in info or info["slot"] != AT or info["native"] != item["native_1253"]:
        raise ValueError("Different source clocks")
    item.update(anchor=False, wait_phase=c.wait_phase, delayed=c.delayed)
    return (item, base, other) if keep else (item, other, base)


def conflicts(table):
    """Only count opposing exact arms, never classify a pair of failed arms."""
    if table.empty or table.duplicated(["day", "symbol"]).any():
        raise ValueError("Empty or repeated stock-day")
    if (
        table[FEATURES].isna().any().any()
        or not table.wind_1253.isin([0, 1]).all()
        or not table[["keep_diff", "omit_diff"]].isin(range(212)).all().all()
    ):
        raise ValueError("Invalid timing or comparison record")
    keep = table.keep_diff.eq(0) & table.omit_diff.gt(0)
    omit = table.omit_diff.eq(0) & table.keep_diff.gt(0)
    support = table.assign(
        exact_keep_only=keep,
        exact_omit_only=omit,
        both_exact=table.keep_diff.eq(0) & table.omit_diff.eq(0),
        neither_exact=table.keep_diff.gt(0) & table.omit_diff.gt(0),
    )
    result = support.groupby(FEATURES, as_index=False).agg(
        rows=("symbol", "size"),
        keep_only=("exact_keep_only", "sum"),
        omit_only=("exact_omit_only", "sum"),
        both=("both_exact", "sum"),
        neither=("neither_exact", "sum"),
        wind_present=("wind_1253", "sum"),
    )
    result["opposing_cases"] = result[["keep_only", "omit_only"]].min(axis=1)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--days", nargs="+", required=True)
    p.add_argument("--inputs-dir", type=Path, required=True)
    p.add_argument("--wind-root", type=Path, required=True)
    p.add_argument("--raw-root", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=data_dir())
    p.add_argument("--offset-ms", type=int, required=True)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.workers < 1 or a.days != sorted(set(a.days)) or not 0 <= a.offset_ms < 3000:
        p.error("Need positive workers, ordered unique dates and a valid offset")
    jobs = []
    for day in a.days:
        clocks, info = _manifest(a.inputs_dir, day)
        selected = [
            (a.raw_root, c, info.loc[c.symbol])
            for c in clocks
            if c.step == 60 and c.phase == 0 and c.offset_ms == a.offset_ms
        ]
        if not selected:
            raise ValueError(f"No matching Shenzhen clocks on {day}")
        jobs.extend(selected)
    with ProcessPoolExecutor(a.workers) as pool:
        data = list(pool.map(replay, jobs, chunksize=3))
    stocks, fields = [], []
    for day in a.days:
        batch = [r for r in data if r[0]["day"] == day]
        meta = pd.DataFrame([r[0] for r in batch]).set_index("symbol")
        keep = {r["symbol"]: v for r, v, _ in batch}
        omit = {r["symbol"]: v for r, _, v in batch}
        path = partition_path(a.data_dir, "6_ml_datasets/l1_l2_factors", day)
        target = _read_reference(path).set_index("symbol")
        if not target.date.eq(pd.Timestamp(day)).all() or not target.index.is_unique:
            raise ValueError("Invalid reference")
        s, f = score(keep, omit, target, meta)
        s["wind_1253"] = [
            int(AT in read_idle(a.wind_root / day / day, day, sym))
            for sym in meta.index
        ]
        stocks.append(s.drop(columns="anchor").reset_index())
        fields.append(
            f[~f.anchor]
            .drop(columns="anchor")
            .assign(day=day, reference_sha256=_digest(path))
        )

    def names(rows):
        return pd.concat(rows).rename(
            columns={
                "tdx_diff": "keep_diff",
                "trial_diff": "omit_diff",
                "introduced": "only_omit_diff",
                "fixed": "only_keep_diff",
            }
        )

    rows = names(stocks)
    groups = conflicts(rows)
    a.output.mkdir(parents=True, exist_ok=True)
    groups.to_csv(a.output / "groups.tsv", sep="\t", index=False)
    rows.to_csv(a.output / "pairs.tsv", sep="\t", index=False)
    names(fields).to_csv(a.output / "paired_fields.tsv", sep="\t", index_label="field")
    print(
        groups.groupby("day")[
            [
                "rows",
                "keep_only",
                "omit_only",
                "both",
                "neither",
                "wind_present",
                "opposing_cases",
            ]
        ]
        .sum()
        .to_string()
    )


if __name__ == "__main__":
    main()
