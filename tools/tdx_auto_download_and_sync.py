# -*- coding: utf-8 -*-
"""通达信盘后数据自动下载（写回 vipdoc）→ 同步 QuantDB 一体化工具。

流程:
    1. 通过 eltdx 连接通达信 7709 行情服务器并发批量拉取沪/深/京日线、1 分钟、5 分钟 K 线；
    2. 按通达信新版 32B 二进制格式增量追加（并自动覆盖刷新目标日起的当日半截 bar）写入
       ``D:\\softwore\\tdx\\vipdoc\\{sh,sz,bj}\\{lday,minline,fzline}``；
    3. 自动调用 ``tdx_day_to_quantdb.py``、``tdx_min_to_quantdb.py`` 与 ``verify_sync.py``
       同步到 ``D:\\gitProject\\QuantMind\\data\\quantdb`` 并验收。

用法:
    python tools/tdx_auto_download_and_sync.py                    # 拉取并覆盖刷新今天 + 补齐近 3 天缺失 → 同步 QuantDB
    python tools/tdx_auto_download_and_sync.py --date 20261208    # 指定交易日下载并同步
    python tools/tdx_auto_download_and_sync.py --days 5           # 自动补齐最近 5 天缺失交易日
    python tools/tdx_auto_download_and_sync.py --kind day         # 仅更新日线（可选: all/day/min/lc1/lc5）
    python tools/tdx_auto_download_and_sync.py --download-only    # 仅下载写入 vipdoc，不同步 QuantDB
    python tools/tdx_auto_download_and_sync.py --limit 20         # 仅抽样测试前 20 只标的
"""

from __future__ import annotations

import argparse
import os
import struct
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable

TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))

ELTDX_SRC = Path(os.getenv("ELTDX_SRC", r"D:\gitProject\eltdx\src"))
if ELTDX_SRC.is_dir() and str(ELTDX_SRC) not in sys.path:
    sys.path.insert(0, str(ELTDX_SRC))

from eltdx import TdxClient  # noqa: E402
from eltdx.offline.daily_bar import (  # noqa: E402
    _DAILY_FMT,
    detect_security_type,
    encode_daily_bar,
    security_coefficients,
)
from eltdx.offline.min_bar import _LC_MIN_FMT, _decode_tdx_date, encode_min_bar  # noqa: E402
from eltdx.offline.models import DailyBar, MinBar  # noqa: E402
from tdx_min_to_quantdb import FLOOR, PREFIX_WHITELIST, QUANTDB_DIR, TDX_VIPDOC  # noqa: E402
from tdx_reader import _min_layout  # noqa: E402

UINT32_MAX = 0xFFFFFFFF
PERIOD_META = {
    "day": ("lday", "day", 30, 1),
    "lc1": ("minline", "1m", 800, 241),
    "lc5": ("fzline", "5m", 800, 48),
}


def _repair_tail(filepath: Path) -> int:
    """截断不足 32 字节的损坏尾部，返回截断字节数。"""
    if not filepath.is_file():
        return 0
    size = filepath.stat().st_size
    rem = size % 32
    if rem != 0:
        with filepath.open("r+b") as f:
            f.truncate(size - rem)
    return rem


def _trim_day_from(filepath: Path, from_date: int) -> int | None:
    """从 .day 末尾回退截断 date >= from_date 的记录，返回截断后最后一条日期。"""
    if not filepath.is_file():
        return None
    size = filepath.stat().st_size
    if size < _DAILY_FMT.size:
        return None
    n = size // _DAILY_FMT.size
    cut = n
    last_keep: int | None = None
    with filepath.open("r+b") as f:
        for idx in range(n - 1, -1, -1):
            f.seek(idx * _DAILY_FMT.size)
            (d,) = struct.unpack_from("<I", f.read(4), 0)
            if d >= from_date:
                cut = idx
            else:
                last_keep = int(d)
                break
        if cut < n:
            f.truncate(cut * _DAILY_FMT.size)
            f.flush()
    return last_keep


def _trim_min_from(filepath: Path, from_date: int) -> tuple[int, int, int, int, int] | None:
    """从 .lc1/.lc5 末尾回退截断 date >= from_date 的记录，返回截断后最后一条时间戳。"""
    if not filepath.is_file():
        return None
    size = filepath.stat().st_size
    if size < _LC_MIN_FMT.size:
        return None
    if size >= 64:
        with filepath.open("rb") as f:
            head = f.read(32)
            f.seek(size - 32)
            tail = f.read(32)
        if _min_layout(head + tail) != "new":
            raise ValueError(f"检测到旧版分钟线布局，跳过混合写入: {filepath}")

    n = size // _LC_MIN_FMT.size
    cut = n
    last_keep: tuple[int, int, int, int, int] | None = None
    with filepath.open("r+b") as f:
        for idx in range(n - 1, -1, -1):
            f.seek(idx * _LC_MIN_FMT.size)
            date_num, time_num = struct.unpack_from("<HH", f.read(4), 0)
            y, m, d = _decode_tdx_date(date_num)
            d_int = y * 10000 + m * 100 + d
            if d_int >= from_date:
                cut = idx
            else:
                last_keep = (y, m, d, time_num // 60, time_num % 60)
                break
        if cut < n:
            f.truncate(cut * _LC_MIN_FMT.size)
            f.flush()
    return last_keep


def _bar_date_int(bar) -> int:
    t = bar.time
    return t.year * 10000 + t.month * 100 + t.day


def _write_day_bars(
    filepath: Path,
    bars: list,
    *,
    refresh_from: int,
    max_date: int,
) -> tuple[int, set[int]]:
    """把 eltdx 日线列表写入 .day 文件，返回 (写入条数, 更新的交易日集合)。"""
    if not bars:
        return 0, set()
    filepath.parent.mkdir(parents=True, exist_ok=True)
    _repair_tail(filepath)
    last_keep = _trim_day_from(filepath, refresh_from)

    sec_type = detect_security_type(filepath.name)
    price_coeff, vol_coeff = security_coefficients(filepath.name)
    # 实测深市 ETF（如 sz159915）在 vipdoc .day 中按手（volume_lots）存 uint32，避免超 42.9 亿溢出
    encode_vol_coeff = 1.0 if sec_type == "SZ_FUND" else vol_coeff
    to_write: list[DailyBar] = []
    updated_dates: set[int] = set()
    seen_dates: set[int] = set()
    for b in bars:
        d_int = _bar_date_int(b)
        if d_int > max_date or d_int in seen_dates:
            continue
        if last_keep is not None and d_int <= last_keep:
            continue
        seen_dates.add(d_int)
        updated_dates.add(d_int)
        if sec_type == "SZ_FUND" or vol_coeff < 1.0:
            vol_val = float(b.volume_lots)
        else:
            vol_val = float(b.volume_wire_value)
        max_vol = float(UINT32_MAX) * encode_vol_coeff
        vol_val = max(0.0, min(max_vol, vol_val))
        to_write.append(
            DailyBar(
                year=b.time.year,
                month=b.time.month,
                day=b.time.day,
                open=float(b.open),
                high=float(b.high),
                low=float(b.low),
                close=float(b.close),
                volume=vol_val,
                amount=float(b.amount),
                adjust_flag=0,
            )
        )

    if not to_write:
        return 0, updated_dates

    to_write.sort(key=lambda item: item.date_int)
    payload = b"".join(encode_daily_bar(item, price_coeff, encode_vol_coeff) for item in to_write)
    with filepath.open("ab") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    return len(to_write), updated_dates


def _write_min_bars(
    filepath: Path,
    bars: list,
    *,
    refresh_from: int,
    max_date: int,
) -> tuple[int, set[int]]:
    """把 eltdx 分钟线列表写入 .lc1/.lc5 文件，返回 (写入条数, 更新的交易日集合)。"""
    if not bars:
        return 0, set()
    filepath.parent.mkdir(parents=True, exist_ok=True)
    _repair_tail(filepath)
    last_keep = _trim_min_from(filepath, refresh_from)

    to_write: list[MinBar] = []
    updated_dates: set[int] = set()
    seen_keys: set[tuple[int, int, int, int, int]] = set()
    for b in bars:
        t = b.time
        d_int = t.year * 10000 + t.month * 100 + t.day
        if d_int > max_date:
            continue
        key = (t.year, t.month, t.day, t.hour, t.minute)
        if key in seen_keys:
            continue
        if last_keep is not None and key <= last_keep:
            continue
        seen_keys.add(key)
        updated_dates.add(d_int)
        vol_int = max(0.0, min(float(UINT32_MAX), float(b.volume_wire_value)))
        to_write.append(
            MinBar(
                year=t.year,
                month=t.month,
                day=t.day,
                hour=t.hour,
                minute=t.minute,
                open=float(b.open),
                high=float(b.high),
                low=float(b.low),
                close=float(b.close),
                volume=vol_int,
                amount=float(b.amount),
                reserved=0,
            )
        )

    if not to_write:
        return 0, updated_dates

    to_write.sort(key=lambda item: item.datetime_key)
    payload = b"".join(encode_min_bar(item) for item in to_write)
    with filepath.open("ab") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    return len(to_write), updated_dates


def _discover_codes(vipdoc: Path, client: TdxClient, scope: str) -> list[str]:
    """收集需要下载的通达信代码列表（格式如 sh600000 / sz000001 / bj920000）。"""
    codes: set[str] = set()
    for market in ("sh", "sz", "bj"):
        for sub, ext in (("lday", "day"), ("minline", "lc1"), ("fzline", "lc5")):
            d = vipdoc / market / sub
            if not d.is_dir():
                continue
            for p in d.glob(f"*.{ext}"):
                stem = p.stem.lower()
                if len(stem) != 8 or stem[:2] != market or not stem[2:].isdigit():
                    continue
                if scope == "whitelist" and stem[2:5] not in PREFIX_WHITELIST:
                    continue
                codes.add(stem)

    # 补充服务端最新上市 A 股（防止新股本地还没有初始文件）
    for full_code in client.codes.all_a_shares():
        fc = full_code.lower()
        if len(fc) == 8 and fc[:2] in ("sh", "sz", "bj") and fc[2:].isdigit():
            if scope == "whitelist" and fc[2:5] not in PREFIX_WHITELIST:
                continue
            codes.add(fc)

    if scope == "all":
        for full_code in client.codes.all_indices():
            codes.add(full_code.lower())

    return sorted(codes)


def _fetch_bars_with_pages(
    client: TdxClient,
    batch: list[str],
    period: str,
    count: int,
    min_needed_date: int,
    max_pages: int,
) -> tuple[dict[str, list], list[tuple[str, str]]]:
    """批量拉取，并对仍有缺失早期交易日的标的按需向前翻页；单批失败自动降级逐只。"""
    results: dict[str, list] = {}
    errors: list[tuple[str, str]] = []

    try:
        resp_map = client.bars.get(batch, period=period, count=count)
    except Exception:
        resp_map = {}
        for code in batch:
            try:
                resp_map[code] = client.bars.get(code, period=period, count=count)
            except Exception as exc:
                errors.append((code, str(exc)))

    for code, res in resp_map.items():
        bars = list(getattr(res, "bars", ()) or ())
        if not bars:
            results[code] = []
            continue

        # 仅当本批未覆盖到 min_needed_date 且服务器返回满页时才向更早翻页
        page_idx = 1
        while (
            page_idx < max_pages
            and len(bars) >= count
            and _bar_date_int(bars[0]) > min_needed_date
        ):
            offset = page_idx * count
            try:
                more = client.bars.get(code, period=period, start=offset, count=count)
                more_bars = list(getattr(more, "bars", ()) or ())
            except Exception:
                break
            if not more_bars:
                break
            bars = more_bars + bars
            if len(more_bars) < count:
                break
            page_idx += 1

        results[code] = bars

    return results, errors


def _run_download_kind(
    client: TdxClient,
    vipdoc: Path,
    codes: list[str],
    kind: str,
    *,
    days: int,
    refresh_from: int,
    max_date: int,
    batch_size: int,
) -> set[int]:
    """下载单个周期（day / lc1 / lc5）并写入 vipdoc。"""
    subdir, period, page_size, bars_per_day = PERIOD_META[kind]
    needed_bars = (
        max(10 if kind == "day" else bars_per_day + 8, bars_per_day)
        if days <= 1
        else max(10 if kind == "day" else bars_per_day, days * bars_per_day + bars_per_day)
    )
    count = min(page_size, needed_bars)
    max_pages = max(1, (needed_bars + page_size - 1) // page_size)
    min_needed_date = int(
        (datetime.strptime(str(max_date), "%Y%m%d") - timedelta(days=max(days * 2, 7))).strftime("%Y%m%d")
    )

    total = len(codes)
    written_files = 0
    written_rows = 0
    skipped_files = 0
    failed = 0
    touched_dates: set[int] = set()
    t_start = time.time()

    for idx in range(0, total, batch_size):
        batch = codes[idx : idx + batch_size]
        bars_map, batch_errs = _fetch_bars_with_pages(
            client, batch, period, count, min_needed_date, max_pages
        )
        for code, err in batch_errs:
            failed += 1
            print(f"  [{kind}] {code} 拉取失败: {err}", flush=True)

        for code, bars in bars_map.items():
            market = code[:2]
            filepath = vipdoc / market / subdir / f"{code}.{kind}"
            try:
                if kind == "day":
                    n_new, dates = _write_day_bars(
                        filepath, bars, refresh_from=refresh_from, max_date=max_date
                    )
                else:
                    n_new, dates = _write_min_bars(
                        filepath, bars, refresh_from=refresh_from, max_date=max_date
                    )
                if n_new > 0:
                    written_files += 1
                    written_rows += n_new
                    # 仅 QuantDB 白名单标的且 >= FLOOR 的日期才纳入后续 QuantDB 同步触发集
                    if code[2:5] in PREFIX_WHITELIST:
                        touched_dates.update(d for d in dates if d >= FLOOR)
                else:
                    skipped_files += 1
            except Exception as exc:
                failed += 1
                print(f"  [{kind}] {code} 写盘失败: {exc}", flush=True)

        done = min(idx + len(batch), total)
        if done % 500 == 0 or done == total:
            elapsed = time.time() - t_start
            print(
                f"[{kind}] 进度 {done}/{total} | 更新文件={written_files} | "
                f"新增条数={written_rows} | 跳过={skipped_files} | 失败={failed} | {elapsed:.1f}s",
                flush=True,
            )

    return touched_dates


_QUANTDB_SUBDIR = {
    "day": "daily_unadjusted",
    "lc1": "min1_kline",
    "lc5": "min5_kline",
}


def _quantdb_partition_done(kind: str, d: int) -> bool:
    """检查 QuantDB 目标分区是否已有 .tdxlocal 同步完成标记。"""
    sub = _QUANTDB_SUBDIR[kind]
    return (QUANTDB_DIR / "1_kline_data" / sub / f"dt={d}" / ".tdxlocal").is_file()


def _filter_sync_kinds_for_date(
    kinds: list[str],
    d: int,
    *,
    refresh_from: int,
    force_date: int | None,
) -> list[str]:
    """返回日期 d 需要执行 QuantDB 同步的周期列表；已有 .tdxlocal 且早于 refresh_from 则跳过。"""
    if force_date is not None:
        return list(kinds)
    if d < FLOOR:
        return []
    if d >= refresh_from:
        return list(kinds)
    return [k for k in kinds if not _quantdb_partition_done(k, d)]


def _run_quantdb_sync(
    kinds: list[str],
    sync_dates: list[int],
    *,
    refresh_from: int,
    force_date: int | None,
) -> None:
    """调用既有 QuantDB 同步与验收脚本。"""
    py = sys.executable
    if not sync_dates:
        print("[sync] 没有检测到新的交易日记录，跳过 QuantDB 同步。", flush=True)
        return

    for d in sync_dates:
        ds = str(d)
        need_kinds = _filter_sync_kinds_for_date(
            kinds, d, refresh_from=refresh_from, force_date=force_date
        )
        if not need_kinds:
            print(
                f"[sync] dt={ds} 已有 .tdxlocal 标记（且 < refresh_from={refresh_from}），跳过重复同步。",
                flush=True,
            )
            continue

        if "day" in need_kinds:
            cmd = [py, str(TOOLS_DIR / "tdx_day_to_quantdb.py"), "--date", ds]
            print(f"[sync] 执行: {' '.join(cmd)}", flush=True)
            subprocess.run(cmd, check=True)

        min_kinds = [k for k in need_kinds if k in ("lc1", "lc5")]
        if min_kinds:
            kind_arg = "min" if set(min_kinds) == {"lc1", "lc5"} else min_kinds[0]
            cmd = [py, str(TOOLS_DIR / "tdx_min_to_quantdb.py"), "--kind", kind_arg, "--date", ds]
            print(f"[sync] 执行: {' '.join(cmd)}", flush=True)
            subprocess.run(cmd, check=True)

        vcmd = [py, str(TOOLS_DIR / "verify_sync.py"), ds]
        print(f"[verify] 执行: {' '.join(vcmd)}", flush=True)
        subprocess.run(vcmd, check=False)


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="自动下载通达信盘后数据到 vipdoc 并同步 QuantDB")
    ap.add_argument(
        "--kind",
        choices=["all", "day", "min", "lc1", "lc5"],
        default="all",
        help="下载周期: all(day+lc1+lc5) / day / min(lc1+lc5) / lc1 / lc5",
    )
    ap.add_argument("--date", default=None, help="目标/最大交易日 YYYYMMDD（默认今天）")
    ap.add_argument("--days", type=int, default=1, help="向前回溯补齐最近 N 个交易日（默认 1=仅同步当天）")
    ap.add_argument(
        "--refresh-from",
        default=None,
        help="从该日期（含）起覆盖刷新本地尾部（默认等于 --date 或今天，防盘中半截 bar）",
    )
    ap.add_argument("--scope", choices=["whitelist", "all"], default="whitelist", help="标的范围")
    ap.add_argument("--vipdoc", default=str(TDX_VIPDOC), help="通达信 vipdoc 目录路径")
    ap.add_argument("--pool-size", type=int, default=8, help="eltdx TCP 连接池大小（默认 8）")
    ap.add_argument("--batch-size", type=int, default=50, help="每批股票数（默认 50）")
    ap.add_argument("--limit", type=int, default=0, help="仅处理前 N 只（用于抽样验证）")
    ap.add_argument("--download-only", action="store_true", help="仅下载到 vipdoc，不同步 QuantDB")
    return ap.parse_args(list(argv) if argv is not None else None)


def main(argv: Iterable[str] | None = None) -> None:
    args = parse_args(argv)
    vipdoc = Path(args.vipdoc)
    today_int = int(datetime.now().strftime("%Y%m%d"))
    max_date = int(args.date) if args.date else today_int
    refresh_from = int(args.refresh_from) if args.refresh_from else max_date

    if args.kind == "all":
        kinds = ["day", "lc1", "lc5"]
    elif args.kind == "min":
        kinds = ["lc1", "lc5"]
    else:
        kinds = [args.kind]

    print(
        f"=== 通达信盘后自动下载 & 同步 ===\n"
        f"vipdoc={vipdoc}\nquantdb={QUANTDB_DIR}\nkinds={kinds} scope={args.scope} "
        f"days={args.days} refresh_from={refresh_from} max_date={max_date}",
        flush=True,
    )

    all_touched_dates: set[int] = set()
    with TdxClient(pool_size=args.pool_size, timeout=8.0, probe_hosts=True) as client:
        codes = _discover_codes(vipdoc, client, args.scope)
        if args.limit > 0:
            codes = codes[: args.limit]
        print(f"[init] 待下载标的数量: {len(codes)}", flush=True)

        for k in kinds:
            touched = _run_download_kind(
                client,
                vipdoc,
                codes,
                k,
                days=args.days,
                refresh_from=refresh_from,
                max_date=max_date,
                batch_size=args.batch_size,
            )
            all_touched_dates.update(touched)

    if args.download_only:
        print(f"[done] --download-only 模式完成，更新交易日: {sorted(all_touched_dates)}", flush=True)
        return

    force_date = int(args.date) if args.date else None
    if force_date is not None:
        sync_dates = [force_date]
    elif args.days <= 1:
        sync_dates = [max_date] if max_date in all_touched_dates else []
    else:
        sync_dates = sorted(all_touched_dates)
    _run_quantdb_sync(
        kinds, sync_dates, refresh_from=refresh_from, force_date=force_date
    )


if __name__ == "__main__":
    main()
