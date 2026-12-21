#!/usr/bin/env python3
"""Daily health check for self-built A-share partitions (monitoring/alerting)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ashare_daily.common import data_dir, list_partition_dates, partition_path  # noqa: E402

REQUIRED = [
    ("1_kline_data/index_daily", 25),
    ("1_kline_data/daily_forward", 5000),
    ("1_kline_data/daily_backward", 5000),
    ("5_technical_derived/valuation", 5000),
    ("5_technical_derived/technical_indicators", 5000),
    ("5_technical_derived/market_sentiment", 5000),
    ("6_ml_datasets/features_daily", 5000),
    ("6_ml_datasets/l1_factors", 5000),
    ("6_ml_datasets/l1_l2_factors", 4500),
]
MAX_NAN = {
    "5_technical_derived/valuation": 0.15,
    "5_technical_derived/technical_indicators": 0.35,
    "5_technical_derived/market_sentiment": 0.10,
    "6_ml_datasets/features_daily": 0.25,
    "6_ml_datasets/l1_factors": 0.25,
    "6_ml_datasets/l1_l2_factors": 0.25,
}


def check(date_str: str, root: Path | None = None) -> dict:
    root = Path(root) if root else data_dir()
    date_str = str(date_str).replace("-", "")[:8]
    issues: list[str] = []
    info: dict = {"date": date_str, "root": str(root), "datasets": {}}
    for rel, min_rows in REQUIRED:
        p = partition_path(root, rel, date_str)
        if not p.is_file():
            issues.append(f"missing partition: {rel}/dt={date_str}")
            info["datasets"][rel] = {"exists": False}
            continue
        df = pd.read_parquet(p)
        nan_ratio = float(df.isna().to_numpy().mean()) if len(df) else 0.0
        row = {"exists": True, "rows": int(len(df)), "columns": len(df.columns), "nan_ratio": round(nan_ratio, 4)}
        info["datasets"][rel] = row
        if len(df) < min_rows:
            issues.append(f"{rel}: rows {len(df)} < {min_rows}")
        if rel in MAX_NAN and nan_ratio > MAX_NAN[rel]:
            issues.append(f"{rel}: nan_ratio {nan_ratio:.3f} > {MAX_NAN[rel]}")
        if rel == "6_ml_datasets/l1_factors" and len(df.columns) != 119:
            issues.append(f"{rel}: expected 119 columns, got {len(df.columns)}")
        if rel == "6_ml_datasets/l1_l2_factors" and len(df.columns) != 329:
            issues.append(f"{rel}: expected 329 columns, got {len(df.columns)}")
        # previous-day row comparison
        prev_dates = [d for d in list_partition_dates(root, rel) if d < date_str]
        if prev_dates:
            prev = read_rows(root, rel, prev_dates[-1])
            if prev and len(df) < prev * 0.9:
                issues.append(f"{rel}: rows dropped {len(df)} vs previous {prev_dates[-1]}={prev}")
    raw_tck = root.parent / "ashare_l2_raw" / f"dt={date_str}" / "tck"
    raw_img = root.parent / "ashare_l2_raw" / f"dt={date_str}" / "img"
    info["raw_tck_files"] = len(list(raw_tck.glob("*.bin.gz"))) if raw_tck.is_dir() else 0
    info["raw_img_files"] = len(list(raw_img.glob("*.bin.gz"))) if raw_img.is_dir() else 0
    if info["raw_tck_files"] < 4500 or info["raw_img_files"] < 4500:
        issues.append(f"raw L2 coverage low: tck={info['raw_tck_files']} img={info['raw_img_files']} (<4500)")
    info["issues"] = issues
    info["ok"] = len(issues) == 0
    return info


def read_rows(root: Path, rel: str, date_str: str) -> int:
    p = partition_path(root, rel, date_str)
    if not p.is_file():
        return 0
    return int(len(pd.read_parquet(p, columns=["symbol"])))


def main() -> int:
    ap = argparse.ArgumentParser(description="Check daily self-built partitions")
    ap.add_argument("--date", required=True)
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()
    info = check(args.date, Path(args.data_dir) if args.data_dir else None)
    print(json.dumps(info, ensure_ascii=False, indent=2))
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if info["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
