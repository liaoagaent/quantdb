"""Replay the two value reductions, scoring only after the raw inputs are built."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ashare_daily.common import data_dir, list_partition_dates, partition_path
from ashare_daily.l1_fundamentals import _income_ttm, _standardize
from audit_l1_l2 import _read_reference, compare


def raw_ratios(root, day):
    def read(dataset, fields):
        path = partition_path(root, dataset, day)
        frame = pd.read_parquet(path, columns=["symbol", *fields]).set_index("symbol")
        if not frame.index.is_unique:
            raise ValueError(f"Duplicate stock in {path}")
        return frame

    first = read("1_kline_data/daily_forward", []).index
    last = read("1_kline_data/daily_backward", []).index
    names = first[first.str.endswith((".SH", ".SZ"))].intersection(last).sort_values()
    frame = read(
        "5_technical_derived/valuation", ["equity", "total_mv", "net_profit_ttm", "pb"]
    ).reindex(names)
    equity = frame.equity.astype(float)
    capital = frame.total_mv.astype(float)
    capital = capital.mask(capital.isna() & equity.notna(), 0.0)
    profit = _income_ttm(root, day, names).current.fillna(frame.net_profit_ttm)
    ep = profit / capital.replace(0, np.nan)
    bp = 1.0 / (capital / equity.replace(0, np.nan)).fillna(frame.pb).replace(0, np.nan)
    return pd.DataFrame({"fun_ep": ep, "fun_bp": bp})


def evaluate(root, day, combined):
    raw = raw_ratios(root, day)

    def previous(x):
        return ((x - x.mean()) / x.std(ddof=1)).fillna(0.0)

    def calculate(fn):
        return ((fn(raw.fun_ep) + fn(raw.fun_bp)) / 2).to_frame("fun_value_zscore")

    before, after = calculate(previous), calculate(_standardize)
    ratios = raw.apply(lambda s: s.clip(*s.quantile([0.01, 0.99])))
    ref = _read_reference(
        partition_path(root, "6_ml_datasets/l1_factors", day)
    ).set_index("symbol")
    if ref.empty or not ref.index.is_unique or not ref.index.isin(raw.index).all():
        return {"status": "unmatched_universe"}
    if raw.loc[~raw.index.isin(ref.index)].notna().any().any():
        return {"status": "missing_reference"}
    check = compare(ratios.loc[ref.index], ref[ratios.columns])
    if check.different.any() or check.dtype_diff.any() or check.signed_zero_diff.any():
        return {"status": "unmatched_inputs"}
    if combined:
        merged = _read_reference(
            partition_path(root, "6_ml_datasets/l1_l2_factors", day)
        ).set_index("symbol")
        if (
            merged.empty
            or not merged.index.is_unique
            or not merged.index.isin(ref.index).all()
            or not merged.date.eq(pd.Timestamp(day)).all()
        ):
            return {"status": "unmatched_universe"}
        ref = merged
    target = ref[after.columns]

    def mismatch(values):
        values = values.loc[target.index]
        result = compare(values, target)
        if result.dtype_diff.any() or result.signed_zero_diff.any():
            raise ValueError(f"Unexpected value type or zero sign on {day}")
        return (values.ne(target) & ~(values.isna() & target.isna())).iloc[:, 0]

    old, new = mismatch(before), mismatch(after)
    return {
        "status": "combined" if combined else "L1",
        "rows": len(target),
        "before": old.sum(),
        "after": new.sum(),
        "fixed": (old & ~new).sum(),
        "introduced": (new & ~old).sum(),
        "max_abs": (after.loc[target.index] - target).abs().max().item(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=data_dir())
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--combined-from", required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    dates = [
        d
        for d in list_partition_dates(args.data_dir, "6_ml_datasets/l1_factors")
        if args.start <= d <= args.end
    ]
    if not dates or args.report.suffix != ".tsv":
        p.error("Expected a non-empty date window and a TSV report")
    rows = []
    for day in dates:
        result = evaluate(args.data_dir, day, day >= args.combined_from)
        rows.append({"day": day, **result})
        print(day, result["status"], result.get("after", ""), flush=True)
    df = pd.DataFrame(rows)
    for name in ["rows", "before", "after", "fixed", "introduced"]:
        if name in df:
            df[name] = df[name].astype("Int64")
    df.to_csv(args.report, sep="\t", index=False)
    return int(not df.status.isin(["combined", "L1"]).all() or df.after.ne(0).any())


if __name__ == "__main__":
    raise SystemExit(main())
