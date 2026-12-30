"""Check TDX member snapshots against board bars, independently of factor values.

The archive combination is for diagnosis only. A match in two aggregate
statistics cannot authenticate a list of historical members.
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ashare_daily import l1
from ashare_daily.common import data_dir, partition_path
from ashare_daily.index_update import _tdx_code
from ashare_daily.sector_concept import build_sector_members
from ashare_daily.tdx_local import _read_gbk
from audit_l1_formulas import _net_flow
from audit_l1_l2 import _read_reference, compare
from backend.shared.stock_utils import StockCodeUtil


def concept_rows(frame):
    rows = frame.loc[
        frame.SectorType.eq("概念板块"), ["SectorCode", "SectorName", "Symbol"]
    ]
    if (
        rows.empty
        or rows.isna().any().any()
        or rows.duplicated(["SectorCode", "Symbol"]).any()
    ):
        raise ValueError("Missing or duplicate members")
    return rows


def fill_missing(archive, local, tdx_root):
    """Test the two absent blocks without overwriting an existing membership."""
    pieces = [archive]
    if "880524.SH" not in set(archive.SectorCode):
        bonds = set()
        for line in _read_gbk(tdx_root / "T0002/signals/extern_sys.txt").splitlines():
            parts = line.split("|")
            if (
                len(parts) >= 4
                and parts[2] == "10001"
                and "含可转债" in parts[3].split(",")
            ):
                bonds.add(StockCodeUtil.normalize(parts[1]))
        if not bonds:
            raise ValueError("Missing TDX convertible-bond tags")
        pieces.append(
            pd.DataFrame(
                {
                    "SectorCode": "880524.SH",
                    "SectorName": "含可转债",
                    "Symbol": sorted(bonds),
                }
            )
        )
    if "880735.SH" not in set(archive.SectorCode):
        special = local.loc[
            local.SectorCode.eq("880735.SH") & local.SectorName.eq("专精特新")
        ]
        if special.empty:
            raise ValueError("Missing TDX special block")
        pieces.append(special)
    return pd.concat(pieces, ignore_index=True)


def fetch(codes, days):
    """Explicit, bounded, rate-limited access to the project's ordinary bar feed."""
    from eltdx import TdxClient

    rows = []
    with TdxClient(timeout=6) as client:
        for code in sorted(codes):
            bars = client.bars.get(_tdx_code(code), period="day", count=60)
            for b in bars.bars:
                day = b.time.strftime("%Y%m%d")
                if day in days:
                    rows.append((code, day, b.volume_wire_value, b.amount))
            time.sleep(0.16)
    return pd.DataFrame(rows, columns=["code", "day", "volume", "amount"])


def inspect_bars(members, daily, bars):
    if not daily.index.is_unique or not bars.index.is_unique:
        raise ValueError("Duplicate stock or board")
    cols = ["volume", "amount"]
    stocks = daily[cols].astype(float).copy()
    stocks["volume"] /= 100
    stocks["amount"] *= 10000
    merged = members.join(stocks, on="Symbol")
    groups = merged.groupby("SectorCode")
    totals = groups[cols].sum(min_count=1)
    report = totals.join(bars[cols], rsuffix="_board")
    report["members"] = groups.size()
    report["traded"] = groups.volume.count()
    report["sector"] = groups.SectorName.first()
    for name in cols:
        observed = report[name + "_board"]
        report[name + "_delta"] = report[name] - observed
        report[name + "_relative"] = report[name + "_delta"] / observed.replace(
            0, np.nan
        )
    return report


def raw_flow(raw, day, workers):
    files = sorted((raw / f"dt={day}" / "tck").glob("*.bin.gz"))
    with ProcessPoolExecutor(workers) as pool:
        flow = pd.Series(dict(pool.map(_net_flow, files, chunksize=8)))
    if not files or len(flow) != len(files) or not np.isfinite(flow).all():
        raise ValueError("Missing or duplicate TCK")
    return flow


def rebuild(root, raw, day, members, workers):
    flow = raw_flow(raw, day, workers)
    factors = l1.compute_l1_factors(
        root,
        day,
        sector_concept=members,
        l2_flow_net=flow,
        prev_l1=pd.DataFrame(columns=["symbol", "fun_np_growth"]),
    ).set_index("symbol")
    return factors, flow


def replay(root, raw, day, members, workers):
    factors, flow = rebuild(root, raw, day, members, workers)
    factors = factors.filter(regex="^concept_")
    target = _read_reference(
        partition_path(root, "6_ml_datasets/l1_l2_factors", day)
    ).set_index("symbol")
    if sorted(target.index) != sorted(flow.index) or factors.shape[1] != 10:
        raise ValueError("Invalid concept universe")
    return compare(factors.loc[target.index], target[factors.columns])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--days", nargs="+", required=True)
    p.add_argument("--tdx-root", type=Path, required=True)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--bars", type=Path, required=True)
    p.add_argument(
        "--fetch", action="store_true", help="Fetch recent board bars to a NEW TSV"
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--raw-root",
        type=Path,
        help="Also score ten concept columns from TCK and the supplemented archive",
    )
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if (
        len(set(args.days)) != len(args.days)
        or args.workers < 1
        or args.bars.suffix != ".tsv"
    ):
        p.error("Check days, worker count and bars TSV")
    for day in args.days:
        if len(day) != 8:
            p.error("Expected YYYYMMDD")
        datetime.strptime(day, "%Y%m%d")
    local = concept_rows(build_sector_members(tdx_root=args.tdx_root))
    archive = concept_rows(pd.read_parquet(args.archive))
    combined = fill_missing(archive, local, args.tdx_root)
    if args.fetch:
        if args.bars.exists():
            p.error("Refusing to overwrite existing bar cache")
        fetched = fetch(set(combined.SectorCode) | set(local.SectorCode), args.days)
        if not set(args.days) <= set(fetched.day):
            p.error("Date outside the recent bar window")
        fetched.to_csv(args.bars, sep="\t", index=False, mode="x")
    bars = pd.read_csv(args.bars, sep="\t", dtype={"day": str})
    args.output.mkdir(parents=True, exist_ok=True)
    reports = []
    for day in args.days:
        daily = pd.read_parquet(
            partition_path(data_dir(), "1_kline_data/daily_backward", day),
            columns=["symbol", "volume", "amount"],
        ).set_index("symbol")
        ref = bars[bars.day.eq(day)].set_index("code")
        if ref.empty:
            raise ValueError("No independent board bars")
        for source, rows in [
            ("archive", archive),
            ("local", local),
            ("supplemented", combined),
        ]:
            stats = inspect_bars(rows, daily, ref)
            reports.append(stats.assign(day=day, source=source))
        if args.raw_root:
            score = replay(data_dir(), args.raw_root, day, combined, args.workers)
            score.to_csv(
                args.output / f"concept_pair_{day}.tsv", sep="\t", index_label="field"
            )
            print(day, score.different[score.different.ne(0)].to_dict(), flush=True)
    pd.concat(reports).to_csv(
        args.output / "board_totals.tsv", sep="\t", index_label="sector_code"
    )


if __name__ == "__main__":
    main()
