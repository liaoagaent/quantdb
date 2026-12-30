#!/usr/bin/env python3
"""End-to-end A-share daily pipeline for one trading date.

Order of execution (all local, idempotent for existing partitions):
  1. L1 daily factory: index/adjusted/valuation/technical/sentiment/features/l1
  2. optional: collect raw TDX (.tck/.img) against today's L1 stock list
  3. TDX v2 weighted static sampling -> l1_l2_factors (329 cols)
  4. provenance/manifest JSON + optional shadow validation against official overlap

Examples:
  # full daily run after official daily_unadjusted updated
  python tools/ashare_daily/run_daily.py --date 20261221 --workers 8

  # collect + build with explicit raw root
  python tools/ashare_daily/run_daily.py --date 20261222 --collect --workers 12
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(TOOL_DIR))
sys.path.insert(0, str(TOOL_DIR / "ashare_daily"))

import build_daily as bd  # noqa: E402
import build_l2_daily as bl2  # noqa: E402
import margin_update as mu  # noqa: E402
from ashare_daily.common import data_dir, partition_path  # noqa: E402
from ashare_daily.reference_update import (  # noqa: E402
    reference_issues,
    update_daily_unadjusted,
    update_reference_datasets,
)
from ashare_daily.fin_schema import FIN_DATASETS  # noqa: E402
from ashare_daily.tdx_local import DEFAULT_TDX_DIR  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ashare_daily.run")

VERSION = "ashare_daily_v5"
FACTOR_SPEC = REPO_ROOT / "config" / "features" / "ashare_l1_l2_factor_spec_v1.json"
PRE_REFERENCE_DATASETS = [
    "trading_calendar",
    *FIN_DATASETS,
    "dividend_factors",
    "etf_kline",
    "etf_adjust_factors",
    "sector_concept",
    "index_weights",
]


def run_issues(steps: dict) -> dict:
    issues = {}
    for stage, dataset in (
        ("daily_unadjusted", "daily_unadjusted"),
        ("l1", "l1_factors"),
        ("collect_l2", "l1_l2_factors"),
        ("l2_factors", "l1_l2_factors"),
        ("margin_backfill", "margin_backfill"),
    ):
        error = steps.get(stage, {}).get("error")
        if error:
            issues.setdefault(dataset, error)
    for name in ("reference_pre", "reference_post"):
        issues.update(reference_issues(steps.get(name, {}).get("datasets", {})))
    raw = steps.get("daily_unadjusted")
    if raw is not None and not raw.get("rows"):
        issues.setdefault("daily_unadjusted", raw.get("skipped") or "empty")
    margin = steps.get("margin_trading", {})
    if margin.get("available") is False or margin.get("error"):
        issues["margin_trading"] = margin.get("error") or "awaiting publication"
    if steps.get("l1_netflow_patch") is False:
        issues["l1_factors"] = "L2 net flow patch failed"
    for day, item in steps.get("margin_backfill", {}).items():
        if isinstance(item, dict) and (
            item.get("error") or item.get("available") is False
        ):
            issues[f"margin_trading_{day}"] = (
                item.get("error") or "awaiting publication"
            )
    return issues


def _attempt(steps: dict, name: str, fn, *args, **kwargs) -> dict:
    """Record a stage failure without dropping independent outputs or audits."""
    try:
        result = fn(*args, **kwargs)
    except Exception as exc:
        log.exception("%s failed", name)
        result = {"error": f"{type(exc).__name__}: {exc}"}
    steps[name] = result
    return result


def _collect(root: Path, raw_root: Path, day: str, workers: int) -> dict:
    import collect_l2
    from ashare_daily.tdx_only import (
        check_collection_failure,
        check_universe,
        inventory,
    )

    folder = raw_root / f"dt={day}"
    if folder.is_dir():
        # Other collectors can stage a complete day in multiple passes. Avoid
        # rewriting their manifest. Full packet checks still run at build time.
        try:
            active, inactive = inventory(
                raw_root, day, require_v2=True, exclude_bj=True
            )
            for symbol in active:
                for kind in ("tck", "img"):
                    if (folder / kind / f"{symbol}.bin.gz").stat().st_size <= 16:
                        raise ValueError(f"{symbol}: truncated {kind} header")
            l1 = pd.read_parquet(
                partition_path(root, "6_ml_datasets/l1_factors", day),
                columns=["symbol", "date", "volume"],
            )
            check_universe(day, l1, active, inactive)
        except ValueError as exc:
            log.info("TDX staging requires collection: %s", exc)
        else:
            return {
                "skipped": "complete staged universe",
                "active": len(active),
                "confirmed_inactive": inactive,
            }
    manifest = folder / "manifest.jsonl"
    previous = manifest.stat().st_mtime_ns if manifest.is_file() else None
    try:
        rc = collect_l2.main(
            [
                "--date",
                day,
                "--data-dir",
                str(root),
                "--out-root",
                str(raw_root),
                "--workers",
                str(workers),
            ]
        )
    except SystemExit as exc:
        raise RuntimeError(f"TDX collector failed: {exc}") from exc
    if rc:
        check_collection_failure(folder, previous)
    return {"returncode": int(rc)}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_provenance(
    root: Path,
    rel: str,
    date_str: str,
    extra: dict | None = None,
    *,
    expected_sha256: str | None = None,
) -> dict | None:
    p = partition_path(root, rel, date_str)
    if not p.is_file():
        if expected_sha256:
            raise RuntimeError(f"{rel} disappeared before provenance")
        return None
    df = pd.read_parquet(p)
    meta = {
        "dataset": rel,
        "dt": date_str,
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "nan_ratio": float(df.isna().to_numpy().mean()) if len(df) else 0.0,
        "source": "self_built_ashare_daily",
        "pipeline_version": VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sha256": _sha256(p),
        "bytes": p.stat().st_size,
    }
    if expected_sha256 and meta["sha256"] != expected_sha256:
        raise RuntimeError(f"{rel} was replaced before provenance, left intact")
    if FACTOR_SPEC.is_file():
        meta["factor_spec_sha256"] = _sha256(FACTOR_SPEC)
    if extra:
        meta.update(extra)
    (p.parent / "provenance.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return meta


def run(
    date_str: str,
    *,
    root: Path | None = None,
    raw_root: Path | None = None,
    workers: int = 8,
    collect: bool = False,
    collect_workers: int = 12,
    skip_l1: bool = False,
    skip_l2: bool = False,
    skip_margin: bool = False,
    margin_lookback: int = 0,
    refresh_etf_bars: bool = False,
    fetch_board_config: bool = False,
    gbbq_path: str | Path | None = None,
    force_l1: bool = False,
    validate_official: bool = False,
    l2_limit: int = 0,
    online: bool = False,
    skip_reference: bool = False,
    skip_factor_dictionary: bool = False,
    skip_etf_factors: bool = False,
    factor_cache_size: int = 16,
    tdx_root: str | Path = DEFAULT_TDX_DIR,
) -> dict:
    date_str = str(date_str).replace("-", "")
    if len(date_str) != 8 or not date_str.isdigit() or workers < 1:
        raise ValueError("Expected YYYYMMDD and positive workers")
    datetime.strptime(date_str, "%Y%m%d")
    if margin_lookback < 0 or collect_workers < 1 or factor_cache_size < 1:
        raise ValueError("invalid margin lookback, collector workers or cache size")
    root = Path(root) if root else data_dir()
    raw_root = Path(raw_root) if raw_root else root.parent / "ashare_l2_raw"
    t0 = time.time()
    if not skip_l2 and l2_limit:
        raise ValueError("Sample L2 runs require build_l2_daily.py with --output-dir")
    report: dict = {"date": date_str, "root": str(root), "steps": {}}
    steps = report["steps"]
    # A previous weekly download can have the very same partition names.
    # Only attach a self-built provenance record to files written by this run.
    before = {
        p: p.stat().st_mtime_ns
        for p in root.glob(f"[1-6]*/*/dt={date_str}/data.parquet")
    }

    # Also inspect existing local bars for indices mixed in by older importers.
    if not skip_reference:
        _attempt(
            steps,
            "daily_unadjusted",
            update_daily_unadjusted,
            root,
            date_str,
            tdx_root=tdx_root,
            write=True,
        )

    # Reference/low-frequency self-updates needed before the daily L1 build:
    # trading calendar, financial panels, dividend events and ETF inputs.
    if not skip_reference:
        report["steps"]["reference_pre"] = update_reference_datasets(
            root,
            date_str,
            datasets=PRE_REFERENCE_DATASETS,
            refresh_etf_bars=refresh_etf_bars,
            fetch_board_config=fetch_board_config,
            gbbq_path=gbbq_path,
            tdx_root=tdx_root,
            online=online,
            write=True,
            workers=workers,
            cache_size=factor_cache_size,
        )

    if not skip_l1:
        if not skip_reference and not steps["daily_unadjusted"].get("rows"):
            steps["l1"] = {"error": "missing or invalid daily_unadjusted"}
        else:
            _attempt(
                steps,
                "l1",
                bd.build_daily,
                date_str,
                root=root,
                datasets=list(bd.ALL_DATASETS),
                force=force_l1,
                gbbq_path=gbbq_path
                or (None if skip_reference else Path(tdx_root) / "T0002/hq_cache/gbbq"),
            )

    # Collect against the target L1 stock list, including new listings.
    existing = partition_path(root, bl2.L2_DATASET, date_str).is_file()
    if collect and (skip_l2 or not existing):
        if (
            steps.get("l1", {}).get("error")
            or not partition_path(root, "6_ml_datasets/l1_factors", date_str).is_file()
        ):
            steps["collect_l2"] = {"error": "missing valid target L1 universe"}
        else:
            _attempt(
                steps, "collect_l2", _collect, root, raw_root, date_str, collect_workers
            )

    published = False
    if not skip_l2:
        if any(steps.get(k, {}).get("error") for k in ("l1", "collect_l2")):
            l2_report = steps["l2_factors"] = {"error": "waiting for L1 or TDX inputs"}
        else:
            l2_report = _attempt(
                steps,
                "l2_factors",
                bl2.build_l2_daily,
                date_str,
                root=root,
                raw_root=raw_root,
                workers=workers,
                limit=l2_limit,
            )
        published = not (l2_report.get("skipped") or l2_report.get("error"))
        if published and l2_report["l1_netflow_patch"]:
            report["steps"]["l1_netflow_patch"] = True

    # Post-L1/L2 reference updates: instrument snapshot (needs valuation/
    # features), 571-column factor_dictionary and 288-column etf_factors.
    if not skip_reference:
        post_datasets = ["instrument_detail"]
        core_failed = bool(steps.get("l2_factors", {}).get("error"))
        if not skip_factor_dictionary and not core_failed:
            post_datasets.append("factor_dictionary")
        pre = report["steps"]["reference_pre"]["datasets"]
        blocked = set(reference_issues(pre)) & {"etf_kline", "etf_adjust_factors"}
        if not skip_etf_factors and not blocked:
            post_datasets.append("etf_factors")
        report["steps"]["reference_post"] = update_reference_datasets(
            root,
            date_str,
            datasets=post_datasets,
            tdx_root=tdx_root,
            online=online,
            write=True,
            workers=min(4, workers),
            cache_size=factor_cache_size,
        )
        if not skip_factor_dictionary and core_failed:
            steps["reference_post"]["datasets"]["factor_dictionary"] = {
                "skipped": "waiting for valid same-day l1_l2_factors"
            }
        if not skip_etf_factors and blocked:
            report["steps"]["reference_post"]["datasets"]["etf_factors"] = {
                "skipped": "waiting for " + ", ".join(sorted(blocked))
            }

    if not skip_margin:
        if margin_lookback:
            _attempt(
                steps,
                "margin_backfill",
                mu.backfill_margin,
                root,
                date_str,
                lookback=margin_lookback,
            )
        try:
            report["steps"]["margin_trading"] = mu.update_margin(root, date_str)
        except Exception as exc:  # noqa: BLE001
            log.warning("margin_trading update failed (non-fatal): %s", exc)
            report["steps"]["margin_trading"] = {
                "available": False,
                "error": f"{type(exc).__name__}: {exc}",
            }

    prov = {}
    for day, item in steps.get("margin_backfill", {}).items():
        if isinstance(item, dict) and item.get("available") and not item.get("skipped"):
            write_provenance(root, "2_base_sector/margin_trading", day)
    targets: list[str] = []
    if not skip_l1:
        targets += [
            "1_kline_data/index_daily",
            "1_kline_data/daily_forward",
            "1_kline_data/daily_backward",
            "5_technical_derived/valuation",
            "5_technical_derived/technical_indicators",
            "5_technical_derived/market_sentiment",
            "6_ml_datasets/features_daily",
            "6_ml_datasets/l1_factors",
        ]
    if published:
        targets.append(bl2.L2_DATASET)
        if skip_l1 and l2_report["l1_netflow_patch"]:
            targets.append("6_ml_datasets/l1_factors")
    if not skip_reference:
        fd = report["steps"]["reference_post"]["datasets"].get("factor_dictionary")
        if fd and not fd.get("skipped") and not fd.get("error"):
            targets.append("6_ml_datasets/factor_dictionary")
        if not skip_etf_factors:
            targets.append("6_ml_datasets/etf_factors")
        targets += ["1_kline_data/daily_unadjusted", "4_bond_etf/etf_kline"]
    mrep = report["steps"].get("margin_trading")
    if isinstance(mrep, dict) and mrep.get("available") and not mrep.get("skipped"):
        targets.append("2_base_sector/margin_trading")
    for rel in targets:
        path = partition_path(root, rel, date_str)
        if rel != bl2.L2_DATASET and (
            not path.is_file() or before.get(path) == path.stat().st_mtime_ns
        ):
            continue
        extra = None
        expected = None
        if rel == bl2.L2_DATASET:
            expected = l2_report["sha256"]
            extra = {
                "l2_source": "tdx",
                "shared_tdx_clock": True,
                "tdx_static_clock": l2_report["tdx_static_clock"],
            }
        if rel == "6_ml_datasets/l1_factors":
            source = partition_path(root, "6_ml_datasets/l1_l2_factors", date_str)
            extra = {
                "net_flow_input": "l2" if source.is_file() else "signed_amount_proxy"
            }
        meta = write_provenance(root, rel, date_str, extra, expected_sha256=expected)
        if meta:
            prov[rel] = {
                "rows": meta["rows"],
                "columns": meta["columns"],
                "nan_ratio": round(meta["nan_ratio"], 6),
            }
    report["provenance"] = prov
    report["issues"] = run_issues(report["steps"])
    report["ok"] = not report["issues"]

    if validate_official:
        report["validation_note"] = (
            "use tools/ashare_daily/validate_daily.py with --generated/--official paths"
        )

    report["elapsed_seconds"] = round(time.time() - t0, 2)
    if published:
        manifest_dir = partition_path(root, bl2.L2_DATASET, date_str).parent
        if manifest_dir.is_dir():
            (manifest_dir / "run_manifest.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
            )
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="A-share daily data pipeline runner")
    ap.add_argument("--date", required=True)
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--raw-root", default="")
    ap.add_argument("--workers", type=int, default=8, help="L2 factor build workers")
    ap.add_argument(
        "--collect", action="store_true", help="collect native TDX data after L1"
    )
    ap.add_argument("--collect-workers", type=int, default=12)
    ap.add_argument("--skip-l1", action="store_true")
    ap.add_argument("--skip-l2", action="store_true")
    ap.add_argument("--skip-margin", action="store_true")
    ap.add_argument(
        "--margin-lookback",
        type=int,
        default=0,
        help="retry missing margin data for N earlier open sessions",
    )
    ap.add_argument(
        "--refresh-etf-bars",
        action="store_true",
        help="request the ETF list and daily bars even in local reference mode",
    )
    ap.add_argument("--force-l1", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--audit-dir", default="")
    ap.add_argument(
        "--online",
        action="store_true",
        help="refresh remote Tushare/EastMoney reference sources (default local-only)",
    )
    ap.add_argument(
        "--skip-reference",
        action="store_true",
        help="skip the 15 non-daily / external-factor reference dataset updates",
    )
    ap.add_argument(
        "--skip-factor-dictionary",
        action="store_true",
        help="skip building the target-date 571-column factor_dictionary snapshot",
    )
    ap.add_argument(
        "--skip-etf-factors",
        action="store_true",
        help="skip building the target-date 288-column etf_factors snapshot",
    )
    ap.add_argument("--factor-cache-size", type=int, default=16)
    ap.add_argument("--tdx-root", default=str(DEFAULT_TDX_DIR))
    ap.add_argument(
        "--gbbq-path", type=Path, help="override the TDX dividend/ETF event file"
    )
    args = ap.parse_args()
    root = Path(args.data_dir) if args.data_dir else None
    raw_root = Path(args.raw_root) if args.raw_root else None
    rep = run(
        args.date,
        root=root,
        raw_root=raw_root,
        workers=args.workers,
        collect=args.collect,
        collect_workers=args.collect_workers,
        skip_l1=args.skip_l1,
        skip_l2=args.skip_l2,
        skip_margin=args.skip_margin,
        force_l1=args.force_l1,
        l2_limit=args.limit,
        margin_lookback=args.margin_lookback,
        refresh_etf_bars=args.refresh_etf_bars,
        gbbq_path=args.gbbq_path,
        online=args.online,
        skip_reference=args.skip_reference,
        skip_factor_dictionary=args.skip_factor_dictionary,
        skip_etf_factors=args.skip_etf_factors,
        factor_cache_size=args.factor_cache_size,
        tdx_root=args.tdx_root,
    )
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    if args.audit_dir:
        ad = Path(args.audit_dir)
        ad.mkdir(parents=True, exist_ok=True)
        d = str(args.date).replace("-", "")[:8]
        (ad / f"run_dt={d}.json").write_text(
            json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return int(not rep["ok"])


if __name__ == "__main__":
    raise SystemExit(main())
