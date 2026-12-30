#!/usr/bin/env python3
"""Run one Codex daily phase in the self-built A-share lake, then exit."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
from filelock import FileLock

import margin_update as margin
import refresh_daily as job
import run_daily
from ashare_daily import reference_update as ref
from ashare_daily.common import REPO_ROOT
from ashare_daily.readiness import ETF_KLINE
from ashare_daily.tdx_local import DEFAULT_TDX_DIR

GBBQ = (Path("D:/softwore/mpv"), DEFAULT_TDX_DIR)


def plan(root, now, phase):
    local = now.astimezone(job.SHANGHAI)
    today = local.strftime("%Y%m%d")
    table = pd.read_parquet(
        root / "2_base_sector/trading_calendar/trading_days.parquet",
        columns=["TradingDate", "IsTradingDay"],
    )
    opened = table.loc[table.IsTradingDay.astype(int).eq(1), "TradingDate"]
    sessions = sorted({job._day(str(value)) for value in opened})
    if not sessions or not sessions[0] <= today <= sessions[-1]:
        raise ValueError(f"trading calendar does not cover {today}")
    result = {"date": today, "phase": phase, "prior": []}
    if today not in sessions:
        return {**result, "status": "closed"}
    if phase != "margin" and local.hour < 15:
        raise ValueError("session has not closed")
    result["prior"] = [day for day in sessions if day < today][-3:]
    return {**result, "status": "planned"}


def read_run(root, day):
    path = root / "_audit" / f"run_dt={day}.json"
    if not path.is_file():
        return None
    run = json.loads(path.read_text(encoding="utf-8"))
    if run["date"] != day or Path(run["root"]).resolve() != root.resolve():
        raise ValueError(f"wrong audit date or data root for {day}")
    return run


def recheck(root, raw_root, day, run):
    audit = root / "_audit"
    result = job.audit_day(day, run, root, raw_root, audit)
    latest = audit / "latest.json"
    if latest.is_file():
        summary = json.loads(latest.read_text(encoding="utf-8"))
        if day in summary["days"] and Path(summary["root"]).resolve() == root.resolve():
            summary["days"][day] = result
            summary["ok"] = all(item["ok"] for item in summary["days"].values())
            job.save_report(latest, summary)
    return result


def backfill(root, raw_root, prior, *, verify_latest=False):
    """Repair T+1 without regenerating L2 or losing the other 25 source checks."""
    results = {}
    for day in prior:
        try:
            run = read_run(root, day)
            if run is None:
                if day == prior[-1]:
                    results[day] = {"ok": False, "error": "missing prior run report"}
                continue
            steps = run["steps"]
            item = margin.update_margin(root, day)
            if not item["available"]:
                results[day] = {"ok": False, "status": "awaiting publication"}
                continue
            if not item.get("coverage_checked"):
                raise ValueError("missing dated margin eligibility evidence")
            if (
                item.get("skipped")
                and steps.get("margin_trading", {}).get("available")
                and "margin_trading" not in run["issues"]
            ):
                if verify_latest and day == prior[-1]:
                    results[day] = recheck(root, raw_root, day, run)
                continue
            if not item.get("skipped"):
                meta = run_daily.write_provenance(root, margin.MARGIN_REL, day)
                if not meta:
                    raise ValueError("missing margin provenance")
                run.setdefault("provenance", {})[margin.MARGIN_REL] = {
                    k: meta[k] for k in ("rows", "columns", "nan_ratio")
                }
            steps["margin_trading"] = item
            run["margin_rechecked_at"] = datetime.now(job.SHANGHAI).isoformat()
            run["issues"].pop("margin_trading", None)
            run["issues"].update(run_daily.run_issues(steps))
            run["ok"] = not run["issues"]
            results[day] = recheck(root, raw_root, day, run)
            job.save_report(root / "_audit" / f"run_dt={day}.json", run)
        except Exception as exc:
            results[day] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return results


def only_margin(result):
    return (
        result["counts"] == {"checked": 25, "pending": 1}
        and result["run_issues"] == {"margin_trading": "awaiting publication"}
        and result["check_issues"]
        == [f"{margin.MARGIN_REL}: missing target margin data"]
    )


def prepare(root, day):
    """Freeze dated inputs before building L1 and the immutable joint factors."""
    stages = {}
    for rel, fetch, options in (
        (margin.DAILY_REL, ref.update_daily_unadjusted, {}),
        (ETF_KLINE, ref.update_etf_kline, {"online": True}),
    ):
        try:
            item = fetch(root, day, **options)
            stages[rel] = item
            if item.get("rows") and not item.get("skipped"):
                run_daily.write_provenance(root, rel, day)
        except Exception as exc:
            stages[rel] = {"error": f"{type(exc).__name__}: {exc}"}
    if stages[margin.DAILY_REL].get("rows"):
        try:
            stages["sector_concept"] = ref.update_sector_concept(
                root, day, fetch_board_config=True
            )
        except Exception as exc:
            stages["sector_concept"] = {"error": f"{type(exc).__name__}: {exc}"}
    for base in GBBQ:
        path = base / "T0002/hq_cache/gbbq"
        if path.is_file() and path.stat().st_size:
            stamp = datetime.fromtimestamp(path.stat().st_mtime, job.SHANGHAI)
            if stamp.strftime("%Y%m%d") == day:
                stages["gbbq"] = str(path)
                break
    return stages


def close(root, raw_root, day):
    run = read_run(root, day)
    if run is not None:
        result = recheck(root, raw_root, day, run)
        if result["ok"] or only_margin(result):
            return result
    stages = prepare(root, day)
    missing = []
    if not stages[margin.DAILY_REL].get("rows"):
        missing.append("daily_unadjusted")
    if "gbbq" not in stages:
        missing.append("gbbq")
    for archive in ("concept_archive", "industry_archive"):
        status = stages.get("sector_concept", {}).get(archive, {}).get("status")
        if status not in {"exists", "archived"}:
            missing.append(archive)
    if missing:
        return {"ok": False, "waiting": missing, "inputs": stages}
    result = job.refresh(
        [day],
        root,
        raw_root,
        root / "_audit",
        collect=True,
        fetch_board_config=True,
        refresh_etf_bars=True,
        gbbq_path=Path(stages["gbbq"]),
        margin_lookback=0,
        factor_cache_size=8,
    )
    return result["days"][day]


def execute(root, raw_root, now, phase, *, preview=False):
    if root.resolve() == (REPO_ROOT / "data/quantdb").resolve():
        raise ValueError("scheduled refresh requires the independent lake")
    result = plan(root, now, phase)
    if preview or result["status"] == "closed":
        return result
    with FileLock(root / ".refresh_daily.lock", timeout=0):
        day = result["date"]
        repairs = result["backfill"] = backfill(
            root, raw_root, result["prior"], verify_latest=phase == "margin"
        )
        result["status"] = "checked"
        if phase != "margin":
            current = result["today"] = close(root, raw_root, day)
            if current.get("waiting"):
                result["status"] = "waiting_inputs"
            elif only_margin(current):
                result["status"] = "pending_margin"
            elif not current["ok"]:
                result["status"] = "failed"
        if any(not item["ok"] for item in repairs.values()):
            result["status"] = "failed"
        result["finished_at"] = datetime.now(job.SHANGHAI).isoformat()
        job.save_report(root / "_audit" / f"{phase}_dt={day}.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["close", "retry", "margin"], required=True)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    result = execute(
        job.DEFAULT_ROOT,
        job.RAW_ROOT,
        datetime.now(job.SHANGHAI),
        args.phase,
        preview=args.plan,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return int(result["status"] in {"failed", "waiting_inputs", "pending_margin"})


if __name__ == "__main__":
    raise SystemExit(main())
