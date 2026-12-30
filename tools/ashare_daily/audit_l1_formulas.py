"""Replay L1 from bars, valuations and same-day TDX prints without publishing."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ashare_daily import l1, l2_io
from ashare_daily.common import data_dir, partition_path
from ashare_daily.sector_concept import build_sector_members
from audit_l1_l2 import _read_reference, compare, summarize


def _net_flow(path):
    """Only the net flow is needed from L2. Preserve both masked sums in order."""
    header, tape = l2_io.read_colbin(path)
    side = tape["exec_type_or_side"]
    trade = (tape["rec_type"] == 1) & ~np.isin(side, [67, 80]) & (tape["price"] > 0)
    if not trade.any():
        raise ValueError(f"{path}: no usable trades")
    bid, ask = (tape[k][trade] for k in ("buy_order_id", "sell_order_id"))
    buy = np.where(bid == ask, side[trade] == 66, bid > ask)
    amount = tape["price"][trade].astype(float) * tape["volume_shares"][trade].astype(
        float
    )
    previous = np.setbufsize(1 << 20)
    try:
        net = (amount * buy).sum() - (amount * ~buy).sum()
    finally:
        np.setbufsize(previous)
    return header["symbol"], net / 1e4


def _local_concepts(tdx_root):
    """Hash exactly the concept membership pairs supplied to the L1 replay."""
    members = build_sector_members(tdx_root=tdx_root)
    pairs = (
        members.loc[members.SectorType.eq("概念板块"), ["SectorCode", "Symbol"]]
        .drop_duplicates()
        .sort_values(["SectorCode", "Symbol"], ignore_index=True)
    )
    if pairs.empty:
        raise ValueError(f"No concept members in {tdx_root}")
    data = pairs.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return pairs, hashlib.sha256(data).hexdigest()


def independent_l1(root, day, flow, *, tdx_concepts=None):
    if flow.empty or not flow.index.is_unique or not np.isfinite(flow).all():
        raise ValueError(f"{day}: duplicate symbol or invalid net flow")
    if tdx_concepts is None:
        members = None
        membership = l1.concept_path(root, day)
        source = membership.name
        digest = (
            hashlib.sha256(membership.read_bytes()).hexdigest()
            if membership.is_file()
            else "missing"
        )
    else:
        members, digest = _local_concepts(tdx_concepts)
        source = "TDX-local-concepts"
    # Disable both historical L1 carry-over and same-day L2 parquet fallback.
    calculated = l1.compute_l1_factors(
        root,
        day,
        sector_concept=members,
        l2_flow_net=flow,
        prev_l1=pd.DataFrame(columns=["symbol", "fun_np_growth"]),
    ).set_index("symbol")
    return calculated, source, digest


def audit_day(root, raw, day, pool, *, tdx_concepts=None):
    paths = sorted((raw / f"dt={day}" / "tck").glob("*.bin.gz"))
    if not paths:
        raise ValueError(f"{day}: no TDX prints")
    flow = pd.Series(dict(pool.map(_net_flow, paths, chunksize=7)))
    if len(flow) != len(paths):
        raise ValueError(f"{day}: duplicate symbol in TDX prints")
    calculated, source, digest = independent_l1(
        root, day, flow, tdx_concepts=tdx_concepts
    )
    path = partition_path(root, "6_ml_datasets/l1_l2_factors", day)
    expected = _read_reference(path).set_index("symbol")
    if not calculated.index.is_unique or not expected.index.is_unique:
        raise ValueError(f"{day}: duplicate symbols")
    if not expected.index.sort_values().equals(flow.index.sort_values()):
        raise ValueError(f"{day}: TDX and reference symbol sets differ")
    if (
        not expected.date.eq(pd.Timestamp(day)).all()
        or not calculated.date.eq(pd.Timestamp(day)).all()
    ):
        raise ValueError(f"{day}: mismatched dates")
    cols = [k for k in l1.L1_COLUMNS if k not in {"symbol", "date", "time"}]
    actual = calculated.loc[expected.index, cols]
    reference = expected[cols]
    result = compare(actual, reference).assign(source="L1-formula")
    result["abs_gt_1e-5"] = (actual - reference).abs().gt(1e-5).sum()
    # Report input parity separately, never count net flow as an L1 field.
    net = "flow_net_amount"
    check = compare(flow.loc[expected.index].to_frame(net), expected[[net]])
    return pd.concat([result, check.assign(source="TDX-flow")]).assign(
        date=day, membership_file=source, membership_sha256=digest
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dates", required=True, help="YYYYMMDD,YYYYMMDD")
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=data_dir())
    parser.add_argument(
        "--tdx-concepts",
        type=Path,
        help="Use this TDX installation's local concept snapshot for one session",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    dates = args.dates.split(",")
    if len(set(dates)) != len(dates) or any(
        len(d) != 8 or not d.isdigit() for d in dates
    ):
        parser.error("Expected distinct YYYYMMDD dates")
    if args.report and args.report.suffix.lower() != ".tsv":
        parser.error("Report must be a TSV")
    if args.tdx_concepts and len(dates) != 1:
        parser.error("Use a separate TDX concept snapshot for each session")
    with ProcessPoolExecutor(args.workers) as pool:
        records = []
        for day in dates:
            result = audit_day(
                args.data_dir, args.raw_root, day, pool, tdx_concepts=args.tdx_concepts
            )
            print(summarize(result).to_string(), flush=True)
            records.append(result)
    report = pd.concat(records)
    if args.report:
        report.to_csv(args.report, sep="\t", index_label="field")
    return int(report.different.any() or report.dtype_diff.any())


if __name__ == "__main__":
    raise SystemExit(main())
