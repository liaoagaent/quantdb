"""Capture same-day elths L2 without writing factor partitions.

Each dt=YYYYMMDD/PERIOD/SYMBOL.hd1.zst stores a complete, lossless HD1
response. Read it with read_response() and elths._native.parse_hd1_response,
or with elths.audit_depth10_response for 4096. The append-only manifest
contains the requested fields and counts. Re-run the same command to retry
empty, missing, invalid or failed streams. Default order is all trades,
orders and both cancellation sides across the universe before any depth.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import queue
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

import pyarrow as pa

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ashare_daily.common import data_dir  # noqa: E402
from backend.shared.stock_utils import StockCodeUtil  # noqa: E402
from collect_l2 import build_universe_from_lake  # noqa: E402

SH_TIME = timezone(timedelta(hours=8))
EVENTS = {
    7169: [1, 10, 12, 13, 18, 56, 74, 75],
    7175: [1, 10, 12, 13, 56],
    7170: [1, 13, 20, 37, 56, 82],
    7171: [1, 13, 20, 37, 56, 82],
}
MARKETS = {"SH": 17, "SZ": 33, "BJ": 151}


class InvalidResponse(ValueError):
    """Safe, local diagnostics. Do not log authentication or transport payloads."""


def _connect(timeout):
    from elths import ThsClient, auth

    # connect_cached can clear an invalid cache and open an interactive QR window.
    cached = auth.load_credentials()
    if not cached or auth.is_credentials_expired(*cached):
        raise InvalidResponse("missing_or_expired_elths_login")
    cred, _ = cached
    client = ThsClient(cred.account, cred.password, timeout=timeout)
    try:
        if not client.connect().success:
            raise InvalidResponse("elths_login_rejected")
        return client
    except BaseException:
        client.disconnect()
        raise


def valid_market(exchange, mk):
    return mk == MARKETS[exchange] or (exchange == "SH" and mk == 22)


def _request(
    client, symbol, day, period, timeout, *, market_id=None, after_hours=False
):
    from elths.l2 import L2_HISTORY_DEPTH10_DATATYPES, _hd1_header, _history_request

    code, market = StockCodeUtil.split_suffix(symbol)
    fields = (
        [*L2_HISTORY_DEPTH10_DATATYPES, 12, 13, 18, 19]
        if period == 4096
        else EVENTS[period]
    )
    mk = market_id if market_id is not None else MARKETS[market]
    if not valid_market(market, mk):
        raise InvalidResponse("wrong_market")
    params = _history_request(code, period, fields, day, mk)
    if after_hours:
        from elths.api.trades import parse_history_day_range

        _, stop = parse_history_day_range(day)
        params["datetime_expr"] = f"{period}({stop + 1}-{stop + 3600})"
    engine = client.session.get_market_engine(mk)
    # Same audited engine as history_depth10_audit. Keep raw field validity,
    # side-specific order IDs, time duplicates and the original row order.
    raw, rows = engine.query_series_hd1_audit(code, timeout=timeout, **params)
    declared, returned = _hd1_header(raw)
    stats = _validate(rows, code, day, period, declared)
    if after_hours and not 54300 < stats["first_sec"] <= stats["last_sec"] <= 57900:
        raise InvalidResponse("wrong_after_hours_interval")
    if not raw:
        raise InvalidResponse("missing_hd1")
    stats.update(request=params, returned=returned, declared=declared)
    return raw, stats


def _validate(rows, code, day, period, declared):
    if not rows:
        raise InvalidResponse("empty")
    if declared != len(rows):
        raise InvalidResponse("hd1_count_mismatch")
    midnight = int(datetime.strptime(day, "%Y%m%d").replace(tzinfo=SH_TIME).timestamp())
    clock = {4096: "dt1", 7170: "dt82", 7171: "dt82"}.get(period, "dt56")
    first, last, headers = 86400, -1, 0
    seen = set()
    for row in rows:
        if row.get("code") and row["code"] != code:
            raise InvalidResponse("wrong_symbol")
        stamp = row.get(clock)
        if not isinstance(stamp, (int, float)) or not float(stamp).is_integer():
            raise InvalidResponse("invalid_time")
        if period == 4096 and stamp >= 0x80000000:
            headers += 1
            continue
        sec = int(stamp) - midnight
        if not 0 <= sec < 86400:
            raise InvalidResponse("wrong_date")
        if period == 4096:
            seen.add(sec)
        if sec < first:
            first = sec
        if sec > last:
            last = sec
    n = len(rows) - headers
    if not n:
        raise InvalidResponse("empty")
    stats = {"rows": n, "first_sec": first, "last_sec": last, "headers": headers}
    if period == 4096:
        stats["duplicate_times"] = n - len(seen)
    return stats


def _path(folder, symbol, period):
    return folder / str(period) / f"{symbol}.hd1.zst"


def _write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    f = NamedTemporaryFile(dir=path.parent, delete=False, suffix=".part")
    tmp = Path(f.name)
    try:
        with f:
            f.write(payload)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def read_response(folder, entry):
    """Read a success record from manifest.jsonl, verifying the compressed bytes."""
    path = _path(folder, entry["symbol"], entry["period"])
    packed = path.read_bytes()
    if hashlib.sha256(packed).hexdigest() != entry["sha256"]:
        raise ValueError("Damaged HD1 capture")
    return pa.decompress(
        packed, decompressed_size=entry["raw_bytes"], codec="zstd", asbytes=True
    )


def _scan_log(log, day, symbols, periods, done):
    with log.open(encoding="utf-8") as src:
        for line in src:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue  # Interrupted final line.
            s, p = item.get("symbol"), item.get("period")
            if (
                item.get("date") == day
                and item.get("status") == "ok"
                and s in symbols
                and p in periods
                and item.get("rows", 0) > 0
                and item.get("captured_at", "")
                > done.get((s, p), {}).get("captured_at", "")
            ):
                done[s, p] = item


def _completed(folder, day, symbols, periods):
    done = {}
    for log in folder.glob("manifest*.jsonl"):
        _scan_log(log, day, symbols, periods, done)
    verified = set()
    for key, entry in done.items():
        path = _path(folder, *key)
        if path.is_file() and path.stat().st_size == entry["bytes"]:
            if hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]:
                verified.add(key)
    return verified


class Throttle:
    def __init__(self, rps):
        self.lock = threading.Lock()
        self.next_at = 0.0
        self.interval = 1.0 / rps

    def wait(self):
        with self.lock:
            time.sleep(max(0.0, self.next_at - time.monotonic()))
            self.next_at = time.monotonic() + self.interval


def _fetch(client, args, folder, symbol, period, throttle):
    exchange = StockCodeUtil.exchange(symbol)
    market = 22 if args.market22_only or symbol in args.market22 else MARKETS[exchange]
    attempts = 0
    for attempt in range(args.retries + 1):
        try:
            while True:
                throttle.wait()
                attempts += 1
                try:
                    options = {"market_id": 22} if market == 22 else {}
                    if args.after_hours:
                        options["after_hours"] = True
                    raw, stats = _request(
                        client, symbol, args.date, period, args.timeout, **options
                    )
                    break
                except InvalidResponse as exc:
                    # THS routes Shanghai risk-warning stocks separately.
                    if str(exc) != "empty" or market != 17 or args.market22_file:
                        raise
                    market = 22
        except InvalidResponse as exc:
            reason = str(exc)
            if reason == "empty":
                return {"status": "empty", "attempts": attempts, "last_market": market}
        except Exception as exc:
            reason = type(exc).__name__
            if attempt < args.retries:
                with suppress(Exception):
                    client.l2.reconnect(markets=[market], timeout=args.timeout)
        else:
            packed = pa.compress(raw, codec="zstd", asbytes=True)
            _write(_path(folder, symbol, period), packed)
            return dict(
                status="ok",
                attempts=attempts,
                bytes=len(packed),
                raw_bytes=len(raw),
                sha256=hashlib.sha256(packed).hexdigest(),
                **stats,
            )
        if attempt < args.retries:
            time.sleep(min(2**attempt, 5))
    return {
        "status": "error",
        "error": reason,
        "attempts": attempts,
        "last_market": market,
    }


def capture(args, symbols):
    folder = args.out_root / f"dt={args.date}"
    if args.after_hours:
        folder /= "after_1505"
    suffix = "" if args.shards == 1 else f"_{args.shard_index}_of_{args.shards}"
    if args.market22_only:
        suffix += "_market22"
    folder.mkdir(parents=True, exist_ok=True)
    stages = {"events": list(EVENTS), "depth": [4096]}
    if args.phase != "all":
        stages = {args.phase: stages[args.phase]}
    periods = {p for stage in stages.values() for p in stage}
    total = len(symbols) * len(periods)
    print(
        f"{args.date} {args.phase} stocks={len(symbols)} requests={total} {folder}",
        flush=True,
    )
    done = _completed(folder, args.date, set(symbols), periods)
    counts = Counter(resumed=len(done))
    by_stream = {p: Counter() for p in sorted(periods)}
    for _, p in done:
        by_stream[p]["resumed"] += 1
    gate = Throttle(args.rps)
    start = time.monotonic()
    lock = threading.Lock()
    stop = threading.Event()

    def progress():
        return {
            "date": args.date,
            "phase": args.phase,
            "shard_index": args.shard_index,
            "shards": args.shards,
            "symbols": len(symbols),
            "requests": total,
            "completed": sum(counts.values()),
            "counts": dict(counts),
            "streams": by_stream,
            "elapsed": round(time.monotonic() - start, 1),
        }

    def worker():
        client = None
        try:
            while not stop.is_set():
                try:
                    s, p = jobs.get_nowait()
                except queue.Empty:
                    return
                if client is None:
                    client = _connect(args.timeout)
                result = _fetch(client, args, folder, s, p, gate)
                status = result["status"]
                result.update(
                    date=args.date,
                    symbol=s,
                    period=p,
                    interval="15:05:01-16:05:00"
                    if args.after_hours
                    else "09:15:00-15:05:00",
                    captured_at=datetime.now(SH_TIME).isoformat(),
                )
                with lock:
                    log.write(json.dumps(result, separators=(",", ":")) + "\n")
                    log.flush()
                    counts[status] += 1
                    by_stream[p][status] += 1
                    n = sum(counts.values())
                    if (
                        n <= 5
                        or n % args.progress == 0
                        or (status != "ok" and counts[status] <= 8)
                    ):
                        print(
                            f"{args.date} {n}/{total} {s} {p} {status} "
                            f"{result.get('error', '')} {dict(counts)} "
                            f"elapsed={time.monotonic() - start:.1f}s",
                            flush=True,
                        )
        except BaseException:
            stop.set()
            raise
        finally:
            if client is not None:
                with suppress(Exception):
                    client.disconnect()

    manifest = folder / f"manifest{suffix}.jsonl"
    with manifest.open("a+", encoding="utf-8") as log:
        if log.tell():
            with manifest.open("rb") as check:
                check.seek(-1, 2)
                if check.read(1) != b"\n":
                    log.write("\n")
        try:
            for name, stage in stages.items():
                jobs = queue.SimpleQueue()
                for s in symbols:
                    for p in stage:
                        if (s, p) not in done:
                            jobs.put((s, p))
                print(f"{name} pending={jobs.qsize()} resumed={len(done)}", flush=True)
                if jobs.empty():
                    continue
                with ThreadPoolExecutor(max_workers=args.workers) as executor:
                    futures = [
                        executor.submit(worker)
                        for _ in range(min(args.workers, jobs.qsize()))
                    ]
                    try:
                        for f in futures:
                            f.result()
                    finally:
                        stop.set()
                stop.clear()
        finally:
            summary = progress()
            _write(
                folder / f"summary_{args.phase}{suffix}.json",
                json.dumps(summary, indent=2).encode(),
            )
            print(json.dumps(summary), flush=True)
    return (
        1 if counts["error"] or counts["empty"] or sum(counts.values()) != total else 0
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--date", required=True)
    ap.add_argument(
        "--after-hours",
        action="store_true",
        help="Separately query 15:05:01 to 16:05:00 after the default SDK window",
    )
    ap.add_argument(
        "--market22-file",
        type=Path,
        help="Same-day list of Shanghai market 22 symbols from the THS code table",
    )
    ap.add_argument(
        "--market22-only",
        action="store_true",
        help="Collect a confirmed Shanghai market 22 subset in a separate manifest",
    )
    ap.add_argument("--out-root", type=Path, default=ROOT / "data" / "ashare_l2_ths")
    ap.add_argument("--data-dir", type=Path, default=data_dir())
    ap.add_argument("--phase", choices=("events", "depth", "all"), default="all")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument(
        "--shards", type=int, default=1, help="Split the input in file order"
    )
    ap.add_argument(
        "--shard-index", type=int, default=0, help="Zero-based shard number"
    )
    ap.add_argument("--timeout", type=float, default=20)
    ap.add_argument("--rps", type=float, default=6, help="Global queries per second")
    ap.add_argument("--retries", type=int, default=1)
    ap.add_argument("--progress", type=int, default=100)
    selected = ap.add_mutually_exclusive_group()
    selected.add_argument("--symbols")
    selected.add_argument("--symbols-file", type=Path)
    args = ap.parse_args(argv)
    try:
        valid = datetime.strptime(args.date, "%Y%m%d").strftime("%Y%m%d") == args.date
    except ValueError:
        valid = False
    if not valid:
        ap.error("Expected YYYYMMDD")
    if not 0 <= args.shard_index < args.shards:
        ap.error("Expected 0 <= shard-index < shards")
    if (
        min(args.workers, args.progress) < 1
        or args.retries < 0
        or not all(math.isfinite(x) and x > 0 for x in (args.timeout, args.rps))
    ):
        ap.error("Invalid worker, rate, progress, timeout or retry count")
    if args.symbols is not None:
        raw = args.symbols.split(",")
    elif args.symbols_file:
        raw = args.symbols_file.read_text(encoding="utf-8-sig").splitlines()
    else:
        raw = build_universe_from_lake(args.data_dir, args.date)
    symbols = list(
        dict.fromkeys(StockCodeUtil.normalize(s.strip()) for s in raw if s.strip())
    )
    if not symbols or any(not StockCodeUtil.split_suffix(s)[0] for s in symbols):
        ap.error("Invalid or empty stock universe")
    if args.market22_only and any(StockCodeUtil.exchange(s) != "SH" for s in symbols):
        ap.error("Market 22 requires Shanghai symbols")
    args.market22 = set()
    if args.market22_file:
        args.market22 = set(args.market22_file.read_text(encoding="utf-8-sig").split())
        if not args.market22 or any(
            StockCodeUtil.normalize(s) != s or StockCodeUtil.exchange(s) != "SH"
            for s in args.market22
        ):
            ap.error("Invalid Shanghai market 22 table")
    symbols = symbols[args.shard_index :: args.shards]
    if not symbols:
        ap.error("Empty shard")
    sys.path.insert(0, os.getenv("ELTHS_SRC", str(ROOT.parent / "elths" / "src")))
    try:
        return capture(args, symbols)
    except InvalidResponse as exc:
        print(f"Capture stopped: {exc}", file=sys.stderr)
    except Exception as exc:
        print(f"Capture stopped: {type(exc).__name__}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
