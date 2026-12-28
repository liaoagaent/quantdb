#!/usr/bin/env python3
"""End-to-end A-share daily pipeline for one trading date.

Order of execution (all local, idempotent for existing partitions):
  1. optional: collect raw L2 (.tck/.img) via Rust collector (--collect)
  2. L1 daily factory: index/adjusted/valuation/technical/sentiment/features/l1
  3. L2 factor merge -> l1_l2_factors (329 cols)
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
import os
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
import validate_daily as vd  # noqa: E402
from ashare_daily import l1, l2  # noqa: E402
from ashare_daily.common import data_dir, partition_path  # noqa: E402
from ashare_daily.reference_update import (  # noqa: E402
    update_daily_unadjusted,
    update_reference_datasets,
)
from ashare_daily.fin_schema import FIN_DATASETS  # noqa: E402
from ashare_daily.tdx_local import DEFAULT_TDX_DIR  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ashare_daily.run")

VERSION = "ashare_daily_v2"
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
POST_REFERENCE_DATASETS = [
    "instrument_detail",
    "factor_dictionary",
    "etf_factors",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_provenance(root: Path, rel: str, date_str: str, extra: dict | None = None) -> dict | None:
    p = partition_path(root, rel, date_str)
    if not p.is_file():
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
    if FACTOR_SPEC.is_file():
        meta["factor_spec_sha256"] = _sha256(FACTOR_SPEC)
    if extra:
        meta.update(extra)
    (p.parent / "provenance.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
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
    date_str = str(date_str).replace("-", "")[:8]
    root = Path(root) if root else data_dir()
    raw_root = Path(raw_root) if raw_root else root.parent / "ashare_l2_raw"
    t0 = time.time()
    report: dict = {"date": date_str, "root": str(root), "steps": {}}

    if collect:
        import collect_l2  # noqa: E402
        argv = ["--date", date_str, "--data-dir", str(root), "--out-root", str(raw_root),
                "--workers", str(collect_workers)]
        old = sys.argv
        try:
            sys.argv = ["collect_l2.py"] + argv
            rc = collect_l2.main()
        finally:
            sys.argv = old
        report["steps"]["collect_l2"] = {"returncode": int(rc)}

    # Upstream daily_unadjusted: auto-create from local TDX .day files when
    # missing so a fresh target date can run end-to-end.
    if not skip_reference and not partition_path(
        root, "1_kline_data/daily_unadjusted", date_str
    ).is_file():
        report["steps"]["daily_unadjusted"] = update_daily_unadjusted(
            root, date_str, tdx_root=tdx_root, write=True
        )

    # Reference/low-frequency self-updates needed before the daily L1 build:
    # trading calendar, financial panels, dividend events and ETF inputs.
    if not skip_reference:
        report["steps"]["reference_pre"] = update_reference_datasets(
            root,
            date_str,
            datasets=PRE_REFERENCE_DATASETS,
            tdx_root=tdx_root,
            online=online,
            write=True,
            workers=workers,
            cache_size=factor_cache_size,
        )

    l1_report = None
    if not skip_l1:
        l1_report = bd.build_daily(date_str, root=root, datasets=list(bd.ALL_DATASETS), force=force_l1)
        report["steps"]["l1"] = l1_report

    if not skip_l2:
        l1_report = bl2.build_l2_daily(
            date_str, root=root, raw_root=raw_root, workers=workers, limit=l2_limit,
        )
        report["steps"]["l2_factors"] = l1_report
        report["steps"]["l1_netflow_patch"] = l1.update_netflow_rank_from_l2(root, date_str)

    # Post-L1/L2 reference updates: instrument snapshot (needs valuation/
    # features), 571-column factor_dictionary and 288-column etf_factors.
    if not skip_reference:
        post_datasets = ["instrument_detail"]
        if not skip_factor_dictionary:
            post_datasets.append("factor_dictionary")
        if not skip_etf_factors:
            post_datasets.append("etf_factors")
        report["steps"]["reference_post"] = update_reference_datasets(
            root,
            date_str,
            datasets=post_datasets,
            tdx_root=tdx_root,
            online=online,
            write=True,
            workers=workers,
            cache_size=factor_cache_size,
        )

    if not skip_margin:
        try:
            report["steps"]["margin_trading"] = mu.update_margin(root, date_str)
        except Exception as exc:  # noqa: BLE001
            log.warning("margin_trading update failed (non-fatal): %s", exc)
            report["steps"]["margin_trading"] = {"available": False, "error": f"{type(exc).__name__}: {exc}"}

    prov = {}
    targets: list[str] = []
    if not skip_l1:
        targets += [
            "1_kline_data/index_daily", "1_kline_data/daily_forward", "1_kline_data/daily_backward",
            "5_technical_derived/valuation", "5_technical_derived/technical_indicators",
            "5_technical_derived/market_sentiment", "6_ml_datasets/features_daily",
            "6_ml_datasets/l1_factors",
        ]
    if not skip_l2:
        targets.append("6_ml_datasets/l1_l2_factors")
    if not skip_reference:
        fd = report["steps"]["reference_post"]["datasets"].get("factor_dictionary")
        if fd and not fd.get("skipped") and not fd.get("error"):
            targets.append("6_ml_datasets/factor_dictionary")
        if not skip_etf_factors:
            targets.append("6_ml_datasets/etf_factors")
        targets.append("4_bond_etf/etf_kline")
    mrep = report["steps"].get("margin_trading")
    if isinstance(mrep, dict) and mrep.get("available") and not mrep.get("skipped"):
        targets.append("2_base_sector/margin_trading")
    for rel in targets:
        meta = write_provenance(root, rel, date_str)
        if meta:
            prov[rel] = {"rows": meta["rows"], "columns": meta["columns"], "nan_ratio": round(meta["nan_ratio"], 6)}
    report["provenance"] = prov

    if validate_official:
        report["validation_note"] = "use tools/ashare_daily/validate_daily.py with --generated/--official paths"

    report["elapsed_seconds"] = round(time.time() - t0, 2)
    if not skip_l2:
        manifest_dir = root / "6_ml_datasets" / "l1_l2_factors" / f"dt={date_str}"
        if manifest_dir.is_dir():
            (manifest_dir / "run_manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="A-share daily data pipeline runner")
    ap.add_argument("--date", required=True)
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--raw-root", default="")
    ap.add_argument("--workers", type=int, default=8, help="L2 factor build workers")
    ap.add_argument("--collect", action="store_true", help="run Rust L2 collector first")
    ap.add_argument("--collect-workers", type=int, default=12)
    ap.add_argument("--skip-l1", action="store_true")
    ap.add_argument("--skip-l2", action="store_true")
    ap.add_argument("--skip-margin", action="store_true")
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
    args = ap.parse_args()
    root = Path(args.data_dir) if args.data_dir else None
    raw_root = Path(args.raw_root) if args.raw_root else None
    rep = run(args.date, root=root, raw_root=raw_root, workers=args.workers, collect=args.collect,
              collect_workers=args.collect_workers, skip_l1=args.skip_l1, skip_l2=args.skip_l2,
              skip_margin=args.skip_margin, force_l1=args.force_l1, l2_limit=args.limit,
              online=args.online, skip_reference=args.skip_reference,
              skip_factor_dictionary=args.skip_factor_dictionary,
              skip_etf_factors=args.skip_etf_factors,
              factor_cache_size=args.factor_cache_size,
              tdx_root=args.tdx_root)
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    if args.audit_dir:
        ad = Path(args.audit_dir)
        ad.mkdir(parents=True, exist_ok=True)
        d = str(args.date).replace("-", "")[:8]
        (ad / f"run_dt={d}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    post = rep["steps"].get("reference_post", {}).get("datasets", {})
    return 1 if post.get("factor_dictionary", {}).get("error") else 0


if __name__ == "__main__":
    raise SystemExit(main())
