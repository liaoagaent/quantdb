#!/usr/bin/env python3
"""Build A-share daily derived datasets for a target trading date.

Supported datasets (default all):
  index       1_kline_data/index_daily (eltdx TDX 7709 fallback when missing)
  adjusted    1_kline_data/daily_forward + daily_backward (from daily_unadjusted)
  technical   5_technical_derived/technical_indicators
  sentiment   5_technical_derived/market_sentiment
  valuation   5_technical_derived/valuation
  features    6_ml_datasets/features_daily
  l1          6_ml_datasets/l1_factors

Example:
  python tools/ashare_daily/build_daily.py --date 20261221
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ashare_daily import derive, l1  # noqa: E402
from ashare_daily.common import data_dir, list_partition_dates, load_daily_range, partition_path, universe_symbols  # noqa: E402
from ashare_daily.index_update import update_index_daily  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ashare_daily.build")

ALL_DATASETS = ["index", "adjusted", "technical", "sentiment", "valuation", "features", "l1"]


def _check_trading_day(root: Path, date_str: str) -> None:
    p = root / "2_base_sector" / "trading_calendar" / "trading_days.parquet"
    if not p.is_file():
        return
    cal = pd.read_parquet(p)
    col = "TradingDate" if "TradingDate" in cal.columns else cal.columns[0]
    dates = cal[col].astype(str).str.replace("-", "")
    if date_str not in set(dates):
        log.warning("date %s not found in trading_calendar (continuing)", date_str)


def build_daily(
    date_str: str,
    *,
    root: Path | None = None,
    datasets: list[str] | None = None,
    force: bool = False,
    gbbq_path: str | Path | None = None,
) -> dict:
    date_str = str(date_str).replace("-", "")[:8]
    root = Path(root) if root else data_dir()
    datasets = datasets or list(ALL_DATASETS)
    t0 = time.time()
    report: dict = {"date": date_str, "root": str(root), "datasets": {}}
    _check_trading_day(root, date_str)
    rebuild = set()
    l1_file = partition_path(root, "6_ml_datasets/l1_factors", date_str)
    if not force and "l1" in datasets and l1_file.is_file():
        attrs = pd.read_parquet(l1_file, columns=[]).attrs
        changed = l1.changed_inputs(root, date_str, attrs)
        if changed:
            if partition_path(root, "6_ml_datasets/l1_l2_factors", date_str).exists():
                raise ValueError(f"Rebuild L1, L1/L2 and dictionary together: {changed}")
            rebuild.add("l1")
            if "industry_input" in changed:
                feature = partition_path(root, "6_ml_datasets/features_daily", date_str)
                # Keep unmarked weekly features intact on an automatic retry.
                if feature.is_file():
                    sidecar = feature.with_name("provenance.json")
                    meta = (
                        json.loads(sidecar.read_text(encoding="utf-8"))
                        if sidecar.is_file() else {}
                    )
                    if (
                        meta.get("source") != "self_built_ashare_daily"
                        or meta.get("sha256") != hashlib.sha256(feature.read_bytes()).hexdigest()
                    ):
                        raise ValueError("Changed industry but existing features are protected")
                rebuild.add("features")
                datasets = list(dict.fromkeys([*datasets, "features"]))
    if not force:
        # Keep downloaded partitions and successful retries intact. Dependencies
        # may still be computed in memory for other missing outputs.
        datasets = list(datasets)
        for step, rel in (
            ("technical", "5_technical_derived/technical_indicators"),
            ("valuation", "5_technical_derived/valuation"),
            ("sentiment", "5_technical_derived/market_sentiment"),
            ("features", "6_ml_datasets/features_daily"),
            ("l1", "6_ml_datasets/l1_factors"),
        ):
            path = partition_path(root, rel, date_str)
            if step in datasets and step not in rebuild and path.is_file():
                datasets.remove(step)
                report["datasets"][path.parent.parent.name] = {
                    "skipped": True,
                    "rows": len(pd.read_parquet(path, columns=["symbol"])),
                }

    # 1. index_daily
    if "index" in datasets:
        t = time.time()
        idx = update_index_daily(root, date_str)
        report["datasets"]["index_daily"] = {"rows": len(idx), "seconds": round(time.time() - t, 2)}

    # 2. adjusted daily forward/backward
    if "adjusted" in datasets:
        t = time.time()
        u_path = partition_path(root, "1_kline_data/daily_unadjusted", date_str)
        if not u_path.is_file():
            raise FileNotFoundError(f"missing target daily_unadjusted: {u_path}")
        b_path = partition_path(root, "1_kline_data/daily_backward", date_str)
        f_path = partition_path(root, "1_kline_data/daily_forward", date_str)
        if (b_path.is_file() and f_path.is_file()) and not force:
            log.info("adjusted daily %s already exists, skip (use --force to rewrite)", date_str)
            report["datasets"]["adjusted"] = {"rows": int(len(pd.read_parquet(b_path, columns=["symbol"]))), "skipped": True}
        else:
            forward, backward = derive.ensure_adjusted_daily(
                root, date_str, gbbq_path=gbbq_path
            )
            if force or not f_path.is_file():
                derive.write_partition(root, "1_kline_data/daily_forward", date_str, forward)
            if force or not b_path.is_file():
                derive.write_partition(root, "1_kline_data/daily_backward", date_str, backward)
            report["datasets"]["adjusted"] = {
                "forward_rows": len(forward), "backward_rows": len(backward), "seconds": round(time.time() - t, 2)
            }

    # shared history (contains target after adjusted step / existing official partitions)
    if not set(datasets) - {"index", "adjusted"}:
        report["elapsed_seconds"] = round(time.time() - t0, 2)
        return report
    backward_hist = load_daily_range(
        root, "1_kline_data/daily_backward", date_str, lookback=320,
        columns=["symbol", "time", "open", "high", "low", "close", "volume", "amount"],
    )
    unadjusted_hist = load_daily_range(
        root, "1_kline_data/daily_unadjusted", date_str, lookback=320,
        columns=["symbol", "time", "open", "high", "low", "close", "volume", "amount"],
    )
    index_hist = load_daily_range(
        root, "1_kline_data/index_daily", date_str, lookback=320,
        columns=["symbol", "time", "close"],
    )

    valuation_target = None
    if "valuation" in datasets or "features" in datasets or "l1" in datasets:
        t = time.time()
        if "valuation" in datasets or "valuation" not in report["datasets"]:
            valuation_target = derive.compute_valuation(root, date_str)
        else:
            valuation_target = pd.read_parquet(
                partition_path(root, "5_technical_derived/valuation", date_str)
            )
        if "valuation" in datasets:
            derive.write_partition(root, "5_technical_derived/valuation", date_str, valuation_target)
            report["datasets"]["valuation"] = {"rows": len(valuation_target), "seconds": round(time.time() - t, 2)}

    technical_target = None
    if "technical" in datasets or "features" in datasets:
        t = time.time()
        if "technical" in datasets or "technical_indicators" not in report["datasets"]:
            technical_target = derive.compute_technical(
                root, date_str,
                backward_hist=backward_hist,
                unadjusted_hist=unadjusted_hist,
                index_hist=index_hist,
            )
        else:
            technical_target = pd.read_parquet(
                partition_path(root, "5_technical_derived/technical_indicators", date_str)
            )
        if "technical" in datasets:
            derive.write_partition(root, "5_technical_derived/technical_indicators", date_str, technical_target)
            report["datasets"]["technical_indicators"] = {"rows": len(technical_target), "seconds": round(time.time() - t, 2)}

    if "sentiment" in datasets:
        t = time.time()
        sent = derive.compute_market_sentiment(root, date_str, unadjusted_hist=unadjusted_hist)
        derive.write_partition(root, "5_technical_derived/market_sentiment", date_str, sent)
        report["datasets"]["market_sentiment"] = {"rows": len(sent), "seconds": round(time.time() - t, 2)}

    if "features" in datasets:
        t = time.time()
        if technical_target is None or valuation_target is None:
            if technical_target is None:
                technical_target = pd.read_parquet(partition_path(root, "5_technical_derived/technical_indicators", date_str))
            if valuation_target is None:
                valuation_target = pd.read_parquet(partition_path(root, "5_technical_derived/valuation", date_str))
        feat = derive.compute_features_daily(
            root, date_str, technical_target, valuation_target,
            target_unadjusted=unadjusted_hist[unadjusted_hist["time"].dt.strftime("%Y%m%d") == date_str][["symbol", "volume"]],
        )
        derive.write_partition(root, "6_ml_datasets/features_daily", date_str, feat)
        report["datasets"]["features_daily"] = {"rows": len(feat), "seconds": round(time.time() - t, 2)}

    if "l1" in datasets:
        t = time.time()
        if valuation_target is None:
            valuation_target = pd.read_parquet(partition_path(root, "5_technical_derived/valuation", date_str))
        res = l1.compute_l1_factors(
            root, date_str,
            backward_hist=backward_hist,
            unadjusted_hist=unadjusted_hist,
            valuation_target=valuation_target,
        )
        res.attrs["source"] = "self_built_ashare_daily"
        res.attrs["concept_input"] = str(l1.concept_path(root, date_str).relative_to(root))
        res.attrs["industry_input"] = str(l1.instrument_path(root, date_str).relative_to(root))
        derive.write_partition(root, "6_ml_datasets/l1_factors", date_str, res)
        report["datasets"]["l1_factors"] = {"rows": len(res), "seconds": round(time.time() - t, 2)}

    report["elapsed_seconds"] = round(time.time() - t0, 2)
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Build A-share daily derived datasets")
    ap.add_argument("--date", required=True, help="YYYYMMDD or YYYY-MM-DD")
    ap.add_argument("--data-dir", default="", help="QuantDB lake root (default data/quantdb or QM_QUANTDB_DATA_DIR)")
    ap.add_argument("--datasets", default=",".join(ALL_DATASETS), help="comma list: " + ",".join(ALL_DATASETS))
    ap.add_argument("--force", action="store_true", help="rewrite existing target partitions")
    ap.add_argument("--audit-dir", default="", help="optional directory for json audit report")
    args = ap.parse_args()
    date_str = "".join(c for c in args.date if c.isdigit())[:8]
    selected = [x.strip() for x in args.datasets.split(",") if x.strip()]
    unknown = [x for x in selected if x not in ALL_DATASETS]
    if unknown:
        raise SystemExit(f"unknown datasets: {unknown}")
    root = Path(args.data_dir) if args.data_dir else None
    report = build_daily(date_str, root=root, datasets=selected, force=args.force)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.audit_dir:
        ad = Path(args.audit_dir)
        ad.mkdir(parents=True, exist_ok=True)
        (ad / f"dt={date_str}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
