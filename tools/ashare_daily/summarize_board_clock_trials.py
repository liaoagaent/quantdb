"""Reconcile disjoint experiments against a frozen 329-field audit.

The output is retrospective. All unaffected counts come from a prior full run.
"""

import argparse
from pathlib import Path

import pandas as pd

from ashare_daily import l2
from ashare_daily.common import data_dir, partition_path
from audit_full_l1_l2 import L1_L2_COLUMNS
from audit_tdx_only import _digest


def totals(symbols, fields):
    """Fail closed on dropped modes, symbols, fields or duplicated experiments."""
    keys = ["day", "mode"]
    if "window" in fields or "window" in symbols:
        if "window" not in fields or "window" not in symbols:
            raise ValueError("Different midday windows")
        keys.append("window")
    counts = ["tdx_diff", "trial_diff", "fixed", "introduced"]
    if (
        symbols.duplicated(["symbol", "day"]).any()
        or fields.duplicated([*keys, "field"]).any()
        or not symbols["mode"]
        .isin(["add", "closing", "native", "opening", "wait"])
        .all()
        or fields[keys].isna().any().any()
        or symbols[[*keys, "symbol"]].isna().any().any()
    ):
        raise ValueError("Duplicate or unknown midday sample")
    sizes = symbols.groupby(keys).size()
    if not sizes.index.equals(fields.groupby(keys).size().index):
        raise ValueError("Different midday samples")
    # Earlier trials reserve all opening shifts as controls. In the separate
    # history trial, opening means a synthetic edge inside a projected window.
    # Never count deletion of a real packet, even in the exploratory result.
    approved = fields["mode"].isin(["add", "closing", "wait"])
    if "historical_trial" in symbols:
        history = symbols["historical_trial"]
        if not pd.api.types.is_bool_dtype(history) or history.isna().any():
            raise ValueError("Invalid history marker")
        if not history.groupby([symbols[k] for k in keys]).nunique().eq(1).all():
            raise ValueError("Mixed historical and current-day clocks")
        opening = symbols.loc[history & symbols["mode"].eq("opening")]
        if not opening.native.eq(0).all():
            raise ValueError("Cannot remove native opening marks")
        approved |= pd.MultiIndex.from_frame(fields[keys]).isin(
            pd.MultiIndex.from_frame(opening[keys])
        )
    for label, piece in fields.groupby(keys):
        if (
            set(piece.field) != set(l2.L2_COLUMNS)
            or piece[counts].gt(sizes[label]).any().any()
        ):
            raise ValueError("Incomplete or invalid 211-field report")
    for table in (symbols, fields):
        if (
            table[counts].isna().any().any()
            or table[counts].lt(0).any().any()
            or table.fixed.gt(table.tdx_diff).any()
            or table.introduced.gt(table.trial_diff).any()
            or not table.trial_diff.eq(
                table.tdx_diff - table.fixed + table.introduced
            ).all()
            or not all(pd.api.types.is_integer_dtype(t) for t in table[counts].dtypes)
        ):
            raise ValueError("Incorrect paired counts")
    if (
        not symbols.groupby(keys)[counts]
        .sum()
        .equals(fields.groupby(keys)[counts].sum())
    ):
        raise ValueError("Stock totals differ from field counts")
    if not symbols.loc[symbols["mode"].isin(["closing", "wait"]), "native"].eq(0).all():
        raise ValueError("Cannot remove native marks")
    selected = fields.loc[approved]
    return selected.groupby(["day", "field"])[counts].sum()


def combined(base, sources, boards, symbols, fields, root):
    days = sources.day.tolist()
    order = pd.Index(L1_L2_COLUMNS)
    if (
        len(order) != 329
        or len(set(days)) != len(days)
        or not days
        or not base.index.equals(order)
        or set(boards.day) != set(days)
        or not set(symbols.day).issubset(days)
        or not base[days].sum(axis=1).equals(base.different)
        or not base.different.eq(0).equals(base.all_equal)
    ):
        raise ValueError("Invalid baseline shape, days or exactness")
    if sources[["one_sided_null", "signed_zero_diff", "dtype_diff"]].ne(0).any().any():
        raise ValueError("Unexpected baseline metadata")
    diff = totals(symbols, fields)
    concepts = order[order.str.startswith("concept_")]
    if len(concepts) != 10:
        raise ValueError("Expected ten concept fields")
    tables = []
    for s in sources.itertuples():
        day = s.day
        old = base[day]
        target = partition_path(root, "6_ml_datasets/l1_l2_factors", day)
        if (
            _digest(target) != s.reference_sha256
            or old.sum() != s.different
            or old.eq(0).sum() != s.exact_columns
            or old.lt(0).any()
            or old.gt(s.rows).any()
        ):
            raise ValueError(f"{day} stale reference or inconsistent baseline")
        for data in (boards, fields):
            if (
                not data.loc[data.day.eq(day), "reference_sha256"]
                .eq(s.reference_sha256)
                .all()
            ):
                raise ValueError(f"{day} mismatched input files")
        clock = diff.reindex(
            pd.MultiIndex.from_product([[day], order]), fill_value=0
        ).droplevel(0)
        if (clock.tdx_diff > old).any():
            raise ValueError("Paired differences exceed the baseline")
        part = boards[boards.day.eq(day)]
        for label in ("all_local", "vs_local"):
            rows = part[part.trial.eq(label)].set_index("field")
            if (
                not rows.index.is_unique
                or set(rows.index) != set(concepts)
                or not rows.rows.eq(s.rows).all()
                or rows[["dtype_diff", "signed_zero_diff", "one_sided_null"]]
                .ne(0)
                .any()
                .any()
                or not rows.before.equals(old.reindex(rows.index))
            ):
                raise ValueError(f"{day} inconsistent concept coverage or baseline")
            correction = clock[["fixed", "introduced"]].copy()
            correction.loc[rows.index] = rows[["fixed", "introduced"]]
            trial = old - correction.fixed + correction.introduced
            if (
                not trial.loc[rows.index].equals(rows.different)
                or trial.lt(0).any()
                or trial.gt(s.rows).any()
                or correction.lt(0).any().any()
                or (correction.fixed > old).any()
                or (correction.introduced > s.rows - old).any()
            ):
                raise ValueError(f"{day} impossible counts")
            tables.append(
                correction.assign(day=day, trial=label, before=old, different=trial)
            )
    return pd.concat(tables)


def clocks_only(data):
    """Retain the original L1 baseline, including all membership limitations."""
    rows = data.loc[data.trial.eq("all_local")].copy()
    keep = rows.index.isin(l2.L2_COLUMNS)
    rows.loc[~keep, ["fixed", "introduced"]] = 0
    rows.loc[~keep, "different"] = rows.loc[~keep, "before"]
    return rows.assign(trial="clocks_only")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=data_dir())
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--sources", type=Path, required=True)
    p.add_argument("--boards", type=Path, required=True)
    p.add_argument("--midday", "--clocks", type=Path, required=True, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--report-clocks", action="store_true", help="Also isolate the L2 timing effect"
    )
    a = p.parse_args()

    def read(path):
        return pd.read_csv(path, sep="\t", dtype={"day": str})

    def stack(name):
        batches = []
        for i, folder in enumerate(a.midday):
            report = read(folder / name)
            if report.empty:
                raise ValueError(f"Empty paired clock audit in {folder}")
            if name == "symbols.tsv" and "historical_trial" not in report:
                report["historical_trial"] = False
            batches.append(report.assign(window=i))
        return pd.concat(batches, ignore_index=True)

    data = combined(
        read(a.baseline).set_index("field"),
        read(a.sources),
        read(a.boards),
        stack("symbols.tsv"),
        stack("fields.tsv"),
        a.data_dir,
    )
    if a.report_clocks:
        data = pd.concat([data, clocks_only(data)])
    a.output.mkdir(parents=True, exist_ok=True)
    for label, rows in data.groupby("trial"):
        pivot = (
            rows.reset_index(names="field")
            .pivot(index="field", columns="day", values="different")
            .reindex(L1_L2_COLUMNS)
        )
        pivot["different"] = pivot.sum(axis=1)
        pivot["all_equal"] = pivot.different.eq(0)
        pivot.to_csv(a.output / f"{label}.tsv", sep="\t")
        print(
            label,
            pivot.all_equal.sum(),
            rows[["before", "different", "fixed", "introduced"]].sum().to_dict(),
        )
        print(
            rows.groupby("day")[["before", "different", "fixed", "introduced"]]
            .sum()
            .to_string()
        )


if __name__ == "__main__":
    main()
