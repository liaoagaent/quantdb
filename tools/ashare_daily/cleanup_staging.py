#!/usr/bin/env python3
"""Clean up old raw L2 staging directories (data/ashare_l2_raw/dt=YYYYMMDD).

Default is dry-run; pass --delete to remove. Never touches data/quantdb.
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    ap = argparse.ArgumentParser(description="Clean old raw L2 staging partitions")
    ap.add_argument("--root", default=str(REPO_ROOT / "data" / "ashare_l2_raw"))
    ap.add_argument("--keep-days", type=int, default=7, help="keep partitions whose date is within N calendar days of --today")
    ap.add_argument("--today", default="", help="YYYYMMDD (default: today UTC)")
    ap.add_argument("--delete", action="store_true")
    ap.add_argument("--report", default="")
    args = ap.parse_args()
    root = Path(args.root)
    today = args.today.replace("-", "") if args.today else datetime.now(timezone.utc).strftime("%Y%m%d")
    t0 = datetime.strptime(today, "%Y%m%d")
    removed, kept, skipped = [], [], []
    if root.is_dir():
        for p in sorted(root.glob("dt=*")):
            dt = p.name[3:]
            if len(dt) != 8 or not dt.isdigit():
                skipped.append(p.name)
                continue
            age = (t0 - datetime.strptime(dt, "%Y%m%d")).days
            if age > args.keep_days:
                removed.append(p.name)
                if args.delete:
                    shutil.rmtree(p)
            else:
                kept.append(p.name)
    rep = {
        "root": str(root),
        "today": today,
        "keep_days": args.keep_days,
        "delete": bool(args.delete),
        "kept": kept,
        "would_remove_or_removed": removed,
        "skipped": skipped,
        "total_partitions": len(kept) + len(removed),
    }
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
