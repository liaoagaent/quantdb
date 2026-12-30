"""Independent historical sensitivity check for the market mean of 20-day returns.

The test compares daily-bar pools to standalone L1. It omits minute-only IPOs
and skips unmatched pools. The full replay, including placeholders, is the
acceptance check on the merged table.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ashare_daily.common import data_dir, list_partition_dates, partition_path
from ashare_daily.l1 import instrument_path
from audit_l1_l2 import _read_reference, compare

BACK = "1_kline_data/daily_backward"
TARGET = "6_ml_datasets/l1_factors"
FIELD = "ind_relative_momentum_20"


def daily_closes(root, day):
    columns = ["symbol", "open", "high", "low", "close", "volume"]
    f = pd.read_parquet(partition_path(root, BACK, day), columns=columns).set_index(
        "symbol"
    )
    if not f.index.is_unique:
        raise ValueError(f"Duplicate symbol on {day}")
    ok = f.index.str.endswith((".SH", ".SZ")) & np.isfinite(f).all(axis=1)
    return f.close.loc[ok].astype(float).rename(day)


def clip(values):
    return values.clip(*values.quantile([0.01, 0.99]))


def evaluate(returns, industries, panel, ref, spans):
    """Hold each industry's membership and mean constant for every candidate."""
    if not ref.index.is_unique or not returns.index.equals(ref.index.sort_values()):
        return [{"status": "unmatched_universe"}]
    ref = ref.reindex(returns.index)
    mom = clip(returns)
    if not mom.equals(ref.mom_ret_20d):
        return [{"status": "unmatched_returns"}]
    means = industries.map(returns.groupby(industries).mean())
    strength = clip(returns - means)
    old = ref[FIELD]
    expected = ref.ind_strength_20
    different = strength.ne(expected) & ~(strength.isna() & expected.isna())
    # Count all rows, including industries whose historical definitions differ.
    predicted = [("current", returns.mean())]
    for span in spans:
        names = panel.index[panel.iloc[:, -span:].notna().any(axis=1)]
        predicted.append(
            (str(span), returns.reindex(names.union(returns.index)).mean())
        )
    results = []
    for name, mean in predicted:
        trial = clip(means - mean)
        stats = compare(trial.to_frame(FIELD), old.to_frame(FIELD))
        if stats.dtype_diff.any() or stats.signed_zero_diff.any():
            raise ValueError("Unexpected type or signed-zero disagreement")
        bad = trial.ne(old) & ~(trial.isna() & old.isna())
        if name == "current":
            original = bad
        results.append(
            {
                "status": "scored",
                "window": name,
                "rows": len(ref),
                "strength_diff": different.sum(),
                "different": bad.sum(),
                "fixed": (original & ~bad).sum(),
                "introduced": (~original & bad).sum(),
                "max_abs": stats.max_abs.item(),
            }
        )
    return results


def return_panels(root, days, spans=()):
    """Raw 20-session returns and groups, without opening any factor reference."""
    sessions = [d for d in list_partition_dates(root, BACK) if d <= days[-1]]
    if not set(days).issubset(sessions):
        raise ValueError("Missing input partitions")
    start = sessions.index(days[0])
    if start + 1 < max((21, *spans)):
        raise ValueError("Insufficient history")
    prices = pd.concat(
        [daily_closes(root, d) for d in sessions[max(0, start - 319) :]], axis=1
    ).sort_index()
    history = np.full((len(prices), 21), np.nan)
    for i, day in enumerate(prices.columns):
        today = prices.iloc[:, i]
        ok = today.notna().to_numpy()
        history[ok, :-1] = history[ok, 1:]
        history[ok, -1] = today.to_numpy()[ok]
        if day not in days:
            continue
        symbols = pd.read_parquet(
            partition_path(root, "1_kline_data/daily_forward", day), columns=["symbol"]
        ).symbol
        r = pd.Series(history[ok, -1] / history[ok, 0] - 1, index=prices.index[ok])
        r = r[r.index.isin(symbols)]
        mapping = pd.read_parquet(
            instrument_path(root, day), columns=["Symbol", "rs_hycode_sim"]
        )
        groups = mapping.drop_duplicates("Symbol").set_index("Symbol").rs_hycode_sim
        ind = groups.reindex(r.index).fillna("UNKNOWN")
        yield day, r, ind, prices.iloc[:, : i + 1]


def audit(root, days, spans):
    for day, r, ind, panel in return_panels(root, days, spans):
        target = _read_reference(partition_path(root, TARGET, day)).set_index("symbol")
        for row in evaluate(r, ind, panel, target, spans):
            yield {"day": day, **row}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=data_dir())
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--windows", type=int, nargs="+", default=[50, 60, 75, 90, 120, 250])
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    days = [
        d
        for d in list_partition_dates(args.data_dir, TARGET)
        if args.start <= d <= args.end
    ]
    if not days or args.report.suffix != ".tsv":
        p.error("Expected nonempty dates and a TSV report")
    if len(set(args.windows)) != len(args.windows) or not all(
        0 < n <= 320 for n in args.windows
    ):
        p.error("Use distinct positive windows up to 320 sessions")
    result = pd.DataFrame(audit(args.data_dir, days, args.windows))
    for name in ("rows", "strength_diff", "different", "fixed", "introduced"):
        if name in result:
            result[name] = result[name].astype("Int64")
    result.to_csv(args.report, sep="\t", index=False)
    print(result.groupby("status").day.nunique())
    if "window" in result:
        print(
            result.groupby("window")[["rows", "different", "fixed", "introduced"]].sum()
        )


if __name__ == "__main__":
    main()
