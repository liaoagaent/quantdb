"""Audit complete factor snapshots against independent, date-specific input panels."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ashare_daily import factor_dictionary as fd  # noqa: E402
from ashare_daily.legacy_income import read_reports, replay_income  # noqa: E402


def audit(
    date: str,
    panel: Path,
    universe_days: int,
    workers: int,
    root: Path,
    *,
    legacy_income: bool = False,
    legacy_active_mask: bool = False,
    reports=None,
) -> list[dict]:
    with np.load(panel) as data:
        if str(data["dates"][-1]) != date or not all(
            np.isfinite(data[key][-1])
            for key in ("B_000905.SH_open", "B_000905.SH_close")
        ):
            raise ValueError(f"Invalid panel for {date}")
    base = pd.read_parquet(
        fd.partition_path(root, fd.PANEL_SOURCES[-1], date), columns=fd.base_columns()
    )
    base["date"] = base["date"].astype("datetime64[us]")
    for col in fd.INTEGER_COLUMNS:
        base[col] = base[col].astype("Int64")
    base = base.set_index("symbol").sort_index()
    results, errors, symbols = fd.evaluate_extra_columns(
        panel,
        universe_days=universe_days,
        legacy_active_mask=legacy_active_mask,
        workers=workers,
    )
    if errors or set(results) != set(fd.extra_formula_columns()):
        raise ValueError(f"Formula error for {date}: {errors}")
    if legacy_income:
        results.update(
            replay_income(panel, root, universe_days, symbols, reports=reports)
        )
    pos = pd.Index(symbols).get_indexer(base.index)
    if (pos < 0).any():
        raise ValueError(f"Missing symbols for {date}")
    formulas = pd.DataFrame(
        {k: v[pos].astype(np.float32) for k, v in results.items()}, index=base.index
    )
    if formulas.isna().all().any():
        raise ValueError(
            f"Empty formulas on {date}: {list(formulas.columns[formulas.isna().all()])}"
        )
    ref = pd.read_parquet(fd.partition_path(root, fd.SCHEMA_KEY, date))
    if (
        ref.attrs.get("source") == "self_built_ashare_daily"
        or list(ref) != fd._fd_columns()
        or not ref.columns.is_unique
    ):
        raise ValueError(f"Invalid reference for {date}")
    ref = ref.set_index("symbol").sort_index()
    if (
        not base.index.is_unique
        or not ref.index.is_unique
        or ref.empty
        or ref.index.hasnans
        or not base.index.equals(ref.index)
        or not all(t["date"].eq(pd.Timestamp(date)).all() for t in (base, ref))
    ):
        raise ValueError(f"Key mismatch for {date}")
    return [
        compare_column(
            date,
            col,
            base if col in base else formulas,
            ref,
            "base" if col in base else "formula",
        )
        for col in ref
        if col != "date"
    ]


def compare_column(
    date: str, col: str, calc: pd.DataFrame, ref: pd.DataFrame, source: str
) -> dict:
    """Inputs have already been checked and indexed by the same ordered symbols."""
    x = calc[col].to_numpy(dtype=float, na_value=np.nan)
    y = ref[col].to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(x).any() or np.isinf(y).any():
        raise ValueError(f"Infinite value for {date} {col}")
    a, b = np.isnan(x), np.isnan(y)
    diff = np.abs(x - y)
    valid = ~(a | b)
    any_diff = valid & (x != y)
    sample = {}
    if any_diff.any():
        i = np.nanargmax(diff)
        sample = {
            "symbol": str(ref.index[i]),
            "computed": float(x[i]),
            "official": float(y[i]),
        }
    if (a ^ b).any():
        i = np.argmax(a ^ b)
        sample.update(
            null_symbol=str(ref.index[i]),
            null_side="computed" if a[i] else "official",
            non_null=float(y[i] if a[i] else x[i]),
        )
    return dict(
        date=date,
        column=col,
        source=source,
        rows=len(ref),
        n=int(valid.sum()),
        both_na=int((a & b).sum()),
        computed_na=int((a & ~b).sum()),
        official_na=int((b & ~a).sum()),
        different=int(any_diff.sum()),
        ge1e5=int((diff >= 1e-5).sum()),
        ge005=int((diff >= 0.005).sum()),
        max_abs=float(diff[valid].max()) if valid.any() else None,
        **sample,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--dates", required=True, help="Comma-separated trading days (YYYYMMDD)"
    )
    ap.add_argument(
        "--panel-dir",
        type=Path,
        help="Use existing date-specific panels only, without building input caches",
    )
    ap.add_argument("--universe-days", type=int, default=fd.HISTORY_DAYS)
    ap.add_argument(
        "--legacy-active-mask",
        action="store_true",
        help="Replay the transitional 90-day rank mask on the full historical axis",
    )
    ap.add_argument(
        "--legacy-income",
        action="store_true",
        help="Replay legacy announcement ordering for income and share capital",
    )
    ap.add_argument("--data-root", type=Path, default=fd.DEFAULT_DATA_DIR)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out", type=Path, default=ROOT / "temp" / "fd_audit")
    args = ap.parse_args()
    if args.legacy_active_mask and args.universe_days != fd.HISTORY_DAYS:
        ap.error("--legacy-active-mask requires the full historical universe")
    dates = args.dates.split(",")
    if len(set(dates)) != len(dates) or any(
        len(t) != 8 or not t.isdigit() for t in dates
    ):
        ap.error("Expected distinct trading days (YYYYMMDD)")
    args.out.mkdir(exist_ok=True, parents=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    reports = read_reports(args.data_root) if args.legacy_income else None
    for date in dates:
        if args.panel_dir:
            panel = args.panel_dir / f"panel_{date}_{fd.DEFAULT_LOOKBACK}.npz"
            if not panel.exists():
                panel = args.panel_dir / f"{date}.npz"
        else:
            panel = fd.load_panel(date, data_root=args.data_root)
        records = audit(
            date,
            panel,
            args.universe_days,
            args.workers,
            args.data_root,
            legacy_income=args.legacy_income,
            legacy_active_mask=args.legacy_active_mask,
            reports=reports,
        )
        report = {
            "universe_days": args.universe_days,
            "legacy_income": args.legacy_income,
            "legacy_active_mask": args.legacy_active_mask,
            "records": records,
        }
        (args.out / f"{date}.json").write_text(
            json.dumps(report, ensure_ascii=False, allow_nan=False), encoding="utf8"
        )
        totals = pd.DataFrame(records)[
            ["different", "ge1e5", "ge005", "computed_na", "official_na"]
        ].sum()
        print(date, len(records), totals.to_dict(), flush=True)


if __name__ == "__main__":
    main()
