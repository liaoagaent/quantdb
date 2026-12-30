#!/usr/bin/env python3
"""Run and audit the 26 daily sources in the separate self-built A-share lake."""

from __future__ import annotations

import argparse
import json
import logging
import os
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from filelock import FileLock

import check_daily
import run_daily
from ashare_daily.common import REPO_ROOT, list_partition_dates, partition_path
from ashare_daily.readiness import DICTIONARY, L2
from ashare_daily.tdx_local import DEFAULT_TDX_DIR

DEFAULT_ROOT = REPO_ROOT / "data/ashare_build/daily"
RAW_ROOT = REPO_ROOT / "data/ashare_l2_raw"
SHANGHAI = timezone(timedelta(hours=8))
log = logging.getLogger("ashare_daily.refresh")


def _day(value):
    parsed = datetime.strptime(value.replace("-", ""), "%Y%m%d")
    if value not in (parsed.strftime("%Y%m%d"), parsed.strftime("%Y-%m-%d")):
        raise ValueError(f"invalid session {value}")
    return parsed.strftime("%Y%m%d")


def plan(root, *, start=None, through=None, now=None):
    """Use completed sessions only. Include unfinished days after the latest core."""
    clock = (now or datetime.now(SHANGHAI)).astimezone(SHANGHAI)
    cutoff = (clock - timedelta(hours=15)).strftime("%Y%m%d")
    end = _day(through) if through else cutoff
    if end > cutoff:
        raise ValueError("session has not closed yet")
    calendar = root / "2_base_sector/trading_calendar/trading_days.parquet"
    table = pd.read_parquet(calendar, columns=["TradingDate", "IsTradingDay"])
    opened = table.loc[table.IsTradingDay.astype(int).eq(1), "TradingDate"]
    sessions = sorted({_day(str(d)) for d in opened})
    if not sessions or end > sessions[-1]:
        raise ValueError(f"refresh trading_calendar before planning {end}")
    days = [d for d in sessions if d <= end]
    if not days:
        raise ValueError(f"no trading sessions through {end}")
    if start:
        first = _day(start)
        if first > end or first < sessions[0]:
            raise ValueError("invalid calendar range")
        return [d for d in days if d >= first]
    previous = set(list_partition_dates(root, L2))
    # A later success must not hide an older gap. Stop at the weekly baseline,
    # which need not carry a historical dictionary. Never plan the entire
    # calendar on an empty or unrecognised lake.
    pending = {days[-1]}
    for day in reversed(days):
        path = partition_path(root, L2, day)
        if day not in previous or not path.is_file():
            pending.add(day)
            continue
        attrs = pd.read_parquet(path, columns=[]).attrs
        if attrs.get("source") != "self_built_ashare_daily":
            break
        if not partition_path(root, DICTIONARY, day).is_file():
            pending.add(day)
    else:
        raise ValueError("missing L2 history, specify a seeded lake and --start")
    return sorted(pending)


def save_report(path: Path, report: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        temp.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def audit_day(day, run, root, raw_root, audit_dir):
    """Recheck the actual files with the matching dated source evidence."""
    try:
        health = check_daily.check(day, root, raw_root=raw_root, report=run)
    except Exception as exc:
        log.exception("check %s failed", day)
        health = {"date": day, "ok": False, "issues": [str(exc)]}
    save_report(audit_dir / f"check_dt={day}.json", health)
    return {
        "ok": bool(run["ok"] and health["ok"] and health.get("delivery_checked") == 26),
        "counts": health.get("counts", {}),
        "run_issues": run["issues"],
        "check_issues": health["issues"],
    }


def refresh(days, root, raw_root, audit_dir, **options):
    summary = {"root": str(root), "days": {}, "ok": True}
    for day in days:
        try:
            run = run_daily.run(day, root=root, raw_root=raw_root, **options)
        except Exception as exc:
            log.exception("refresh %s failed", day)
            run = {
                "date": day,
                "root": str(root),
                "ok": False,
                "issues": {"run": f"{type(exc).__name__}: {exc}"},
            }
        save_report(audit_dir / f"run_dt={day}.json", run)
        summary["days"][day] = audit_day(day, run, root, raw_root, audit_dir)
        summary["ok"] &= summary["days"][day]["ok"]
        log.info("%s %s", day, summary["days"][day])
    save_report(audit_dir / "latest.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--raw-root", type=Path, default=RAW_ROOT)
    parser.add_argument("--audit-dir", type=Path)
    parser.add_argument("--tdx-root", type=Path, default=DEFAULT_TDX_DIR)
    parser.add_argument("--gbbq-path", type=Path)
    parser.add_argument("--start", help="first date to retry (inclusive)")
    parser.add_argument("--through", help="last date (default last closed session)")
    parser.add_argument(
        "--plan", action="store_true", help="show sessions without writing"
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--collect-workers", type=int, default=12)
    parser.add_argument("--factor-cache-size", type=int, default=8)
    parser.add_argument("--margin-lookback", type=int, default=3)
    parser.add_argument(
        "--no-collect", action="store_true", help="reuse staged TDX data only"
    )
    parser.add_argument(
        "--online",
        action="store_true",
        help="also refresh remote financial and reference feeds",
    )
    parser.add_argument(
        "--cached-etf",
        action="store_true",
        help="do not request ETF bars in local reference mode",
    )
    args = parser.parse_args()
    root = args.data_dir.resolve()
    if not root.is_dir():
        parser.error(f"seed the self-built history before running: {root}")
    if args.plan:
        print(json.dumps(plan(root, start=args.start, through=args.through)))
        return 0
    if root == (REPO_ROOT / "data/quantdb").resolve():
        parser.error("refresh_daily requires an independent self-built lake")
    with FileLock(root / ".refresh_daily.lock", timeout=0):
        days = plan(root, start=args.start, through=args.through)
        if not days:
            parser.error("no sessions in requested period")
        result = refresh(
            days,
            root,
            args.raw_root.resolve(),
            args.audit_dir or root / "_audit",
            workers=args.workers,
            collect=not args.no_collect,
            collect_workers=args.collect_workers,
            factor_cache_size=args.factor_cache_size,
            online=args.online,
            refresh_etf_bars=not args.cached_etf,
            fetch_board_config=not args.no_collect,
            margin_lookback=args.margin_lookback,
            tdx_root=args.tdx_root,
            gbbq_path=args.gbbq_path,
        )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return int(not result["ok"])


if __name__ == "__main__":
    raise SystemExit(main())
