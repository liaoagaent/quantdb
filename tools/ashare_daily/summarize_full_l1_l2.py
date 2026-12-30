"""Combine complete 329-field replays without silently dropping dates or fields."""

import argparse
import hashlib
from datetime import datetime
from pathlib import Path

import pandas as pd

from ashare_daily import l2
from ashare_daily.common import data_dir, partition_path
from audit_full_l1_l2 import L1_L2_COLUMNS


def summarize(report, days, root):
    """Require matching local reference digests and audit the exactness flags."""
    if (
        not days
        or len(set(days)) != len(days)
        or report.day.isna().any()
        or set(report.day) != set(days)
    ):
        raise ValueError("Missing or unexpected replay dates")
    fields = pd.Index(L1_L2_COLUMNS, name="field")
    if len(fields) != 329 or not fields.is_unique:
        raise ValueError("Expected 329 unique fields")
    result = pd.DataFrame({"source": "L1"}, index=fields)
    result.loc[["symbol", "date"], "source"] = "identity"
    result.loc[l2.L2_COLUMNS, "source"] = "L2"
    flags, sessions = [], []
    for day in days:
        if len(day) != 8 or datetime.strptime(day, "%Y%m%d").strftime("%Y%m%d") != day:
            raise ValueError("Invalid replay date")
        part = report.loc[report.day.eq(day)].set_index("field")
        if not part.index.is_unique or set(part.index) != set(fields):
            raise ValueError(f"{day}: expected one result per field")
        part = part.loc[fields]
        if part.source.isna().any() or not part.source.eq(result.source).all():
            raise ValueError(f"{day}: field source mismatch")
        meta = part[
            [
                "rows",
                "reference_sha256",
                "membership_file",
                "membership_sha256",
                "power_runtime",
            ]
        ].drop_duplicates()
        if len(meta) != 1 or meta.isna().any().any() or meta.iloc[0].rows <= 0:
            raise ValueError(f"{day}: inconsistent replay metadata")
        path = partition_path(root, "6_ml_datasets/l1_l2_factors", day)
        if (
            hashlib.sha256(path.read_bytes()).hexdigest()
            != meta.iloc[0].reference_sha256
        ):
            raise ValueError(f"{day}: reference file changed, rerun this date")
        keys = pd.read_parquet(path, columns=["symbol", "date"])
        if (
            len(keys) != meta.iloc[0].rows
            or keys.symbol.isna().any()
            or not keys.symbol.is_unique
            or not keys.date.eq(pd.Timestamp(day)).fillna(False).all()
        ):
            raise ValueError(f"{day}: reference coverage mismatch")
        counts = part[["rows", "different", "one_sided_null", "signed_zero_diff"]]
        if (
            not all(pd.api.types.is_integer_dtype(t) for t in counts.dtypes)
            or counts.isna().any().any()
            or counts.lt(0).any().any()
            or (part.one_sided_null > part.different).any()
            or (part.different + part.signed_zero_diff > part.rows).any()
        ):
            raise ValueError(f"{day}: invalid difference counts")
        if part.dtype_diff.dtype != bool or part.exact.dtype != bool:
            raise ValueError(f"{day}: invalid exactness flags")
        exact = part.different.eq(0) & part.signed_zero_diff.eq(0) & ~part.dtype_diff
        if not exact.eq(part.exact).all():
            raise ValueError(f"{day}: inconsistent exactness flags")
        flags.append(exact)
        result[day] = part.different
        sessions.append(
            {
                "day": day,
                **meta.iloc[0].to_dict(),
                "exact_columns": exact.sum(),
                "different": part.different.sum(),
                "one_sided_null": part.one_sided_null.sum(),
                "signed_zero_diff": part.signed_zero_diff.sum(),
                "dtype_diff": part.dtype_diff.sum(),
            }
        )
    result["different"] = result[days].sum(axis=1)
    result["all_equal"] = pd.concat(flags, axis=1).all(axis=1)
    return result, pd.DataFrame(sessions)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=data_dir())
    p.add_argument("--days", required=True, nargs="+")
    p.add_argument("--reports", type=Path, required=True, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    reports = [pd.read_csv(path, sep="\t", dtype={"day": str}) for path in args.reports]
    fields, sessions = summarize(pd.concat(reports), args.days, args.data_dir)
    args.output.mkdir(parents=True, exist_ok=True)
    fields.to_csv(args.output / "fields.tsv", sep="\t")
    sessions.to_csv(args.output / "sessions.tsv", sep="\t", index=False)
    print(
        sessions[["day", "rows", "exact_columns", "different"]].to_string(index=False)
    )
    print(f"All sessions: {fields.all_equal.sum()}/329")
    return int(not fields.all_equal.all())


if __name__ == "__main__":
    raise SystemExit(main())
