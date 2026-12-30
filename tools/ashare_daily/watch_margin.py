#!/usr/bin/env python3
"""Measure the first observable margin disclosures. Never publish daily data."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from filelock import FileLock

from ashare_daily.common import REPO_ROOT
from ashare_daily.margin_exchanges import probe_exchange
from ashare_daily.margin_vendors import probe_vendor

ROOT = REPO_ROOT / "data/ashare_build/daily"
CALENDAR = ROOT / "2_base_sector/trading_calendar/trading_days.parquet"
SHANGHAI = timezone(timedelta(hours=8))
EXCHANGES = {"SH": "sse", "SZ": "szse", "BJ": "bse"}
VENDORS = ("tushare", "eastmoney")
NAMES = {
    "sse": "上交所",
    "szse": "深交所",
    "bse": "北交所",
    "tushare": "Tushare",
    "eastmoney": "东方财富",
}


def sessions(first: str, count: int, calendar: Path = CALENDAR) -> dict[str, str]:
    """Map each trade date to its next session, including holiday gaps."""
    table = pd.read_parquet(calendar, columns=["TradingDate", "IsTradingDay"])
    opened = table.loc[table.IsTradingDay.astype(int).eq(1), "TradingDate"]
    dates = sorted(set(pd.to_datetime(opened.astype(str)).dt.strftime("%Y%m%d")))
    if count < 1 or first not in dates:
        raise ValueError("expected a trading date YYYYMMDD and positive session count")
    start = dates.index(first)
    days = dates[start : start + count + 1]
    if len(days) != count + 1:
        raise ValueError("calendar does not cover this observation period")
    return dict(zip(days[:-1], days[1:], strict=True))


def target(plan: dict[str, str], now: datetime) -> str | None:
    clock = now.astimezone(SHANGHAI)
    date, hm = clock.strftime("%Y%m%d"), clock.strftime("%H%M")
    for day, following in plan.items():
        if date == day and hm >= "2200":
            return day
        if day < date <= following and hm <= "0930":
            return day
    return None


def timestamp() -> str:
    return datetime.now(SHANGHAI).isoformat(timespec="milliseconds")


def observe(source: str, day: str) -> dict:
    record = {"source": source, "started": timestamp()}
    try:
        if source in VENDORS:
            counts = probe_vendor(source, day)
        else:
            market = next(m for m, name in EXCHANGES.items() if name == source)
            result = probe_exchange(source, day)
            if result["date"] != day or (
                result["rows"] and not result["date_verified"]
            ):
                raise ValueError("unverified disclosure date")
            counts = {market: result["rows"]}
            record["sample_rows"] = result["sample_rows"]
            if "record_created_at" in result:
                record["record_created_at"] = result["record_created_at"]
        record["counts"] = counts
    except Exception as exc:  # Never include request bodies or credentials.
        record["error"] = type(exc).__name__
    record["received"] = timestamp()
    return record


def read_state(folder: Path, day: str) -> dict:
    """Retain the first valid result and the preceding confirmed empty check."""
    state = {
        (market, name): {"errors": 0}
        for market, exchange in EXCHANGES.items()
        for name in (exchange, *VENDORS)
    }
    for path in sorted((folder / day).glob("*.json")):
        batch = json.loads(path.read_text(encoding="utf-8"))
        for obs in batch["results"]:
            for (market, source), entry in state.items():
                if source != obs["source"] or "first" in entry:
                    continue
                if "error" in obs:
                    entry["errors"] += 1
                    entry["error"] = obs["error"]
                elif obs["counts"][market] == 0:
                    entry["empty"] = obs["started"]
                else:
                    entry.update(first=obs["received"], rows=obs["counts"][market])
    return state


def leader(group: dict) -> str:
    """A faster HTTP response in the same polling round proves no lead."""
    if not all("first" in item for item in group.values()):
        return "未齐"
    if len({item["rows"] for item in group.values()}) > 1:
        return "首次数量有差异"
    source = min(group, key=lambda name: group[name]["first"])
    first = group[source]["first"]
    if all(first < item.get("empty", "") for k, item in group.items() if k != source):
        return NAMES[source]
    return "无法区分"


def display(value: str | None) -> str:
    return datetime.fromisoformat(value).strftime("%m-%d %H:%M:%S") if value else "—"


def report(folder: Path, plan: dict) -> str:
    summary = [
        "# 两融明细首次可见时间",
        "",
        "北京时间。只有某渠道已返回，另两家之后仍查空，且首次数量一致时才判领先。",
        "同轮结果和缺少前序空表的重叠区间无法区分。时间仅代表本机观测。",
        "",
        "| 数据所属日 | 次一交易日 | 沪市领先 | 深市领先 | 北交所领先 |",
        "|---|---|---|---|---|",
    ]
    details = [
        "",
        "## 逐市场明细",
        "",
        "空表列为最后一次确认空表的请求发出时间。首次可见列为首次校验通过的接收时间。",
        "交易所核验首页并取接口总数，两家数据商核验全部页。数量含基金等证券。",
        "错误单独计数，不计作空表。首次可见不代表正式分区已验收。",
    ]
    totals = {market: Counter() for market in EXCHANGES}
    for day, following in plan.items():
        state = read_state(folder, day)
        if not any(len(entry) > 1 for entry in state.values()):
            summary.append(f"| {day} | {following} | 未采样 | 未采样 | 未采样 |")
            continue
        leads = []
        for market, exchange in EXCHANGES.items():
            group = {s: state[market, s] for s in (exchange, *VENDORS)}
            result = leader(group)
            totals[market][result] += 1
            leads.append(result)
        summary.append(f"| {day} | {following} | {' | '.join(leads)} |")
        details.extend(
            [
                "",
                f"### {day}",
                "",
                "| 市场 | 渠道 | 空表 | 首次可见 | 证券数 | 错误次数 | 最近错误 |",
                "|---|---|---|---|---:|---:|---|",
            ]
        )
        for (market, source), entry in state.items():
            details.append(
                f"| {market} | {NAMES[source]} | {display(entry.get('empty'))} "
                f"| {display(entry.get('first'))} | {entry.get('rows', '—')} "
                f"| {entry['errors']} | {entry.get('error', '—')} |"
            )
    summary.extend(
        [
            "",
            "## 已采样交易日统计",
            "",
            "| 市场 | 交易所领先 | Tushare 领先 | 东方财富领先 | 无法区分 | 数量有差异 | 未齐 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for market, exchange in EXCHANGES.items():
        counts = totals[market]
        summary.append(
            f"| {market} | {counts[NAMES[exchange]]} | {counts['Tushare']} "
            f"| {counts['东方财富']} | {counts['无法区分']} "
            f"| {counts['首次数量有差异']} | {counts['未齐']} |"
        )
    return "\n".join(summary + details) + "\n"


def write(path: Path, content: str) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def tick(folder: Path, day: str, now: datetime) -> int:
    state = read_state(folder, day)
    pending = {s for (_, s), entry in state.items() if "first" not in entry}
    if not pending:
        return 0
    path = folder / day / now.strftime("%Y%m%d_%H%M%S_%f.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    batch = {"day": day, "started": now.isoformat(), "results": []}
    with ThreadPoolExecutor(max_workers=len(pending)) as pool:
        futures = [pool.submit(observe, s, day) for s in sorted(pending)]
        for future in as_completed(futures):
            batch["results"].append(future.result())
            # Preserve faster probes even if a later download is interrupted.
            write(path, json.dumps(batch, ensure_ascii=False, indent=2))
    if all(obs.get("error") == "ConnectionError" for obs in batch["results"]):
        return 3
    return int(any("error" in obs for obs in batch["results"]))


def clock() -> datetime:
    return datetime.now(SHANGHAI)


def watch_morning(folder: Path, plan: dict[str, str]) -> int:
    """Sample in this foreground invocation only. Never wait for a future day."""
    start = clock()
    day = target(plan, start)
    if not day or plan[day] != start.strftime("%Y%m%d"):
        return 2
    if start.strftime("%H%M") < "0740":
        return 2
    end = start.replace(hour=9, minute=16, second=0, microsecond=0)
    # Bound elapsed time as well as wall time in case the system clock changes.
    deadline = time.monotonic() + 96 * 60
    while time.monotonic() < deadline:
        now = clock()
        if not start <= now < end:
            break
        result = tick(folder, day, now)
        write(folder / "report.md", report(folder, plan))
        if result == 3:
            # Surface blocked network access instead of polling offline.
            return result
        state = read_state(folder, day)
        if all("first" in entry for entry in state.values()):
            return 0
        finished = clock()
        following = finished.replace(second=0, microsecond=0) + timedelta(minutes=1)
        if following >= end:
            break
        time.sleep((following - finished).total_seconds())
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", required=True, help="first trade date YYYYMMDD")
    parser.add_argument("--sessions", type=int, default=5)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan", action="store_true")
    action.add_argument("--probe", action="store_true", help="one bounded check")
    action.add_argument("--watch", action="store_true", help="foreground morning run")
    action.add_argument("--report", action="store_true", help="rebuild local report")
    args = parser.parse_args()
    plan = sessions(args.first, args.sessions)
    if args.plan:
        print(json.dumps(plan))
        return 0
    folder = ROOT / "_audit/margin_watch" / f"{args.first}_{args.sessions}"
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(folder / ".lock", timeout=0):
        if args.watch:
            return watch_morning(folder, plan)
        now = clock()
        day = target(plan, now)
        status = tick(folder, day, now) if args.probe and day else 0
        path = folder / "report.md"
        write(path, report(folder, plan))
        if sys.stdout is not None:
            print(path)
        return status


if __name__ == "__main__":
    raise SystemExit(main())
