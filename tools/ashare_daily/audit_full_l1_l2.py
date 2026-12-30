"""Rebuild all 329 columns in memory from raw inputs, then open the reference."""

from __future__ import annotations

import argparse
import hashlib
from datetime import datetime
from pathlib import Path

import pandas as pd

from ashare_daily import l2
from ashare_daily.common import data_dir, partition_path
from ashare_daily.l2_ref.moments import POWER_RUNTIME
from audit_l1_formulas import independent_l1
from audit_l1_l2 import _read_reference, compare
from audit_tdx_only import replay
from build_l2_daily import L1_L2_COLUMNS


def assemble(first, second, inactive):
    """Only confirmed zero-volume L1 rows may disappear from the combined set."""
    if not first.index.is_unique or not second.index.is_unique or second.empty:
        raise ValueError("Empty replay or duplicate symbols")
    extra = first.index.difference(second.index)
    if (
        not second.index.isin(first.index).all()
        or not extra.isin(inactive).all()
        or not first.loc[extra, "volume"].fillna(-1).eq(0).all()
    ):
        raise ValueError("L1 and active TDX universes differ")
    first = first.loc[second.index].drop(columns="time").rename_axis("symbol")
    # Compact the formula columns before adding the index as a key column.
    data = pd.concat(
        [first.copy().reset_index(), second.reset_index(drop=True)], axis=1
    )
    return data[L1_L2_COLUMNS]


def check_all(actual, reference, day):
    if len(L1_L2_COLUMNS) != 329 or len(set(L1_L2_COLUMNS)) != 329:
        raise ValueError("Expected 329 unique columns")
    for frame in (actual, reference):
        if frame.empty or list(frame) != L1_L2_COLUMNS:
            raise ValueError(f"{day}: empty data or unexpected schema")
        if not frame.date.eq(pd.Timestamp(day)).fillna(False).all():
            raise ValueError(f"{day}: incorrect session")
        if frame.symbol.isna().any() or not frame.symbol.is_unique:
            raise ValueError(f"{day}: missing or duplicate symbols")
    left, right = (f.set_index("symbol").sort_index() for f in (actual, reference))
    if not left.index.equals(right.index):
        raise ValueError(f"{day}: reference universe differs from calculated universe")
    factors = compare(left.drop(columns="date"), right.drop(columns="date"))
    factors["source"] = "L1"
    factors.loc[l2.L2_COLUMNS, "source"] = "L2"
    # The row identity checks above apply before comparing any factor.
    for key in ("symbol", "date"):
        factors.loc[key] = {
            "source": "identity",
            "rows": len(left),
            "different": 0,
            "one_sided_null": 0,
            "signed_zero_diff": 0,
            "dtype_diff": actual[key].dtype != reference[key].dtype,
            "example_symbols": "",
        }
    factors["exact"] = (
        factors.different.eq(0) & ~factors.dtype_diff & factors.signed_zero_diff.eq(0)
    )
    return factors.loc[L1_L2_COLUMNS].assign(day=day)


def audit_day(root, raw, day, workers, tdx_concepts=None):
    second, _, inactive = replay(
        raw, day, None, workers, require_v2=True, shared_tdx_clock=True
    )
    first, membership, digest = independent_l1(
        root, day, second["flow_net_amount"], tdx_concepts=tdx_concepts
    )
    actual = assemble(first, second, inactive)
    path = partition_path(root, "6_ml_datasets/l1_l2_factors", day)
    stats = check_all(actual, _read_reference(path), day)
    return stats.assign(
        membership_file=membership,
        membership_sha256=digest,
        reference_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        power_runtime=POWER_RUNTIME,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dates", required=True, help="YYYYMMDD,YYYYMMDD")
    parser.add_argument("--data-dir", type=Path, default=data_dir())
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--tdx-concepts", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    days = args.dates.split(",")
    if len(set(days)) != len(days) or any(len(day) != 8 for day in days):
        parser.error("Expected distinct YYYYMMDD dates")
    for day in days:
        datetime.strptime(day, "%Y%m%d")
    if args.tdx_concepts and len(days) != 1:
        parser.error("Use one local concept snapshot per session")
    if args.workers <= 0 or args.report.suffix.lower() != ".tsv":
        parser.error("Expected a positive worker count and a TSV report")
    records = []
    for day in days:
        stats = audit_day(
            args.data_dir, args.raw_root, day, args.workers, args.tdx_concepts
        )
        records.append(stats)
        print(day, f"{stats.exact.sum()}/329", int(stats.different.sum()), flush=True)
    report = pd.concat(records)
    report.to_csv(args.report, sep="\t", index_label="field")
    matched = report.groupby(level=0).exact.all()
    print(f"All sessions: {matched.sum()}/329")
    return int(not matched.all())


if __name__ == "__main__":
    raise SystemExit(main())
