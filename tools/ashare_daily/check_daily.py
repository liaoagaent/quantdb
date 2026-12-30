#!/usr/bin/env python3
"""Daily health check for self-built A-share partitions (monitoring/alerting)."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ashare_daily.common import data_dir, partition_path  # noqa: E402
from ashare_daily.readiness import L1, L2, inspect_sources  # noqa: E402


def _check_raw(root, raw_root, day):
    import pandas as pd
    from ashare_daily.tdx_only import check_universe, inventory

    frame = pd.read_parquet(
        partition_path(root, L1, day), columns=["symbol", "date", "volume"]
    )
    active, inactive = inventory(raw_root, day, require_v2=True, exclude_bj=True)
    check_universe(day, frame, active, inactive)
    merged = pd.read_parquet(partition_path(root, L2, day), columns=["symbol"])
    if set(merged.symbol) != set(active):
        raise ValueError("active TDX symbols differ from L1/L2")
    return {"active": len(active), "confirmed_inactive": inactive}


def check(
    date_str: str,
    root: Path | None = None,
    *,
    skip_l2=False,
    report=None,
    raw_root: Path | None = None,
) -> dict:
    root = Path(root) if root else data_dir()
    day = datetime.strptime(date_str.replace("-", ""), "%Y%m%d").strftime("%Y%m%d")
    info = {"date": day, "root": str(root)}
    info.update(inspect_sources(root, day, skip_l2=skip_l2, report=report))
    if not skip_l2:
        raw_root = raw_root or root.parent / "ashare_l2_raw"
        raw = raw_root / f"dt={day}"
        for kind in ("tck", "img"):
            paths = list((raw / kind).glob("*.bin.gz"))
            n = sum(not p.name.endswith(".BJ.bin.gz") for p in paths)
            info[f"raw_{kind}_bj_files"] = len(paths) - n
            info[f"raw_{kind}_files"] = n
            if n < 4500:
                info["issues"].append(f"raw L2 coverage low: {kind}={n} (<4500)")
        if partition_path(root, L2, day).is_file():
            try:
                info["raw_universe"] = _check_raw(root, raw_root, day)
            except Exception as exc:
                info["issues"].append(f"raw L2 universe: {exc}")
    info["delivery_checked"] = info["counts"].get("checked", 0)
    info["total_sources"] = len(info["datasets"])
    info["official_parity_checked"] = False
    info["ok"] = not info["issues"]
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description="Check daily self-built partitions")
    ap.add_argument("--date", required=True)
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--out-json", default="")
    ap.add_argument(
        "--skip-l2", action="store_true", help="defer only L1/L2 and raw checks"
    )
    ap.add_argument("--raw-root", type=Path)
    ap.add_argument(
        "--run-report", type=Path, help="same-day run_daily --audit-dir JSON"
    )
    args = ap.parse_args()
    info = check(
        args.date,
        Path(args.data_dir) if args.data_dir else None,
        skip_l2=args.skip_l2,
        raw_root=args.raw_root,
        report=json.loads(args.run_report.read_text(encoding="utf-8"))
        if args.run_report
        else None,
    )
    print(json.dumps(info, ensure_ascii=False, indent=2))
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(
            json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return 0 if info["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
