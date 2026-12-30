"""After-close 7719 tick archive, independent of historical TCK / IMG partitions.

Use a Python environment with eltdx.l2, numpy and pyarrow. 7719 day records
have no server date. The date is the Shanghai request date, never inferred
from a previous archive. Times count seconds from 06:00 local time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ashare_daily.common import data_dir, partition_path  # noqa: E402
from ashare_daily.fin_schema import is_a_share  # noqa: E402
from backend.shared.stock_utils import StockCodeUtil  # noqa: E402
from collect_l2 import build_universe_from_lake  # noqa: E402

SHANGHAI = timezone(timedelta(hours=8))
SOURCE = "eltdx_7719_day_v1"
COMMON = ("time_seconds", "price", "price_raw", "volume", "odd_lot_shares")
FIELDS = {
    "trades": (*COMMON, "direction", "buy_order_id", "sell_order_id"),
    "orders": (*COMMON, "side", "action", "order_id"),
}


def now():
    return datetime.now(SHANGHAI)


def check_day(day):
    t = now()
    if day != t.strftime("%Y%m%d") or t.weekday() >= 5:
        raise ValueError("7719 can only capture the current Shanghai weekday")
    if (t.hour, t.minute) < (15, 30):
        raise ValueError("Wait for the after-hours session to close at 15:30")


def universe(args):
    if args.codes is not None or args.codes_file:
        raw = (
            args.codes.split(",")
            if args.codes is not None
            else args.codes_file.read_text(encoding="utf-8-sig").splitlines()
        )
        raw = [s.strip() for s in raw if s.strip()]
        source = "explicit"
    else:
        # collect_l2 normally falls back to previous days. Never use yesterday's
        # daily_forward instead of today's daily_unadjusted for this archive.
        for source in (
            "6_ml_datasets/l1_factors",
            "1_kline_data/daily_forward",
            "1_kline_data/daily_unadjusted",
        ):
            path = partition_path(args.data_dir, source, args.date)
            if path.is_file():
                break
        else:
            raise ValueError("No same-day universe. Provide --codes or --codes-file")
        if source.endswith("l1_factors"):
            raw = build_universe_from_lake(args.data_dir, args.date)
        else:
            raw = pd.read_parquet(path, columns=["symbol"]).symbol.tolist()
    codes = [StockCodeUtil.normalize(s) for s in raw]
    if source != "explicit":
        codes = [s for s in codes if StockCodeUtil.exchange(s) != "BJ"]
    if not codes or any(not is_a_share(s) for s in codes):
        raise ValueError("Expected a nonempty A-share universe")
    if len(codes) != len(set(codes)):
        raise ValueError("Duplicate symbol in universe")
    return sorted(codes)[: args.limit or None], source


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def existing(folder, day, symbol):
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    if (meta["source"], meta["day"], meta["symbol"]) != (SOURCE, day, symbol):
        raise ValueError("Invalid capture identity")
    for name, fields in FIELDS.items():
        path = folder / f"{name}.parquet"
        pf = pq.ParquetFile(path)
        if (
            tuple(pf.schema_arrow.names) != fields
            or pf.metadata.num_rows != meta[name]
            or not meta[name]
            or meta[name] != meta["cursors"][name]
            or digest(path) != meta["sha256"][name]
        ):
            raise ValueError(f"Invalid saved {name}")
    return meta


def fetch(session, symbol, batch):
    _, code = StockCodeUtil.split_prefix(symbol)
    day = session.day(code, batch=batch)
    tables = {}
    for name, fields in FIELDS.items():
        stream = getattr(day, name)
        tables[name] = pa.table({k: getattr(stream, k) for k in fields})
    counts = {k: len(v) for k, v in tables.items()}
    if not any(counts.values()):
        raise EmptyDay("No trades or orders")
    tails = dict(zip(FIELDS, map(int, session.init_tail(code)), strict=True))
    if not all(counts.values()) or counts != tails:
        raise IncompleteDay(f"Records {counts}, terminal cursors {tails}")
    return tables, tails


class EmptyDay(ValueError):
    pass


class IncompleteDay(ValueError):
    pass


def save(folder, day, symbol, tables, tails, host):
    meta = {
        "day": day,
        "date_source": "Shanghai request date, unverified by server",
        "captured_at": now().isoformat(),
        "source": SOURCE,
        "host": host,
        "symbol": symbol,
        "time_origin": "06:00:00+08:00",
        "time_unit": "seconds",
        "shares": "volume * 100 + odd_lot_shares",
        **{key: len(t) for key, t in tables.items()},
        "cancels": int(np.count_nonzero(tables["orders"]["action"].to_numpy() == 67)),
        "cursors": tails,
        "sha256": {},
    }
    # Publish both streams together. A crash cannot make a partial pair resumable.
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".pending-") as tmp:
        stage = Path(tmp)
        for key, table in tables.items():
            path = stage / f"{key}.parquet"
            delta = [
                k
                for k in table.column_names
                if k.endswith("_id") or k == "time_seconds"
            ]
            pq.write_table(
                table,
                path,
                compression="zstd",
                compression_level=3,
                use_dictionary=[k for k in table.column_names if k not in delta],
                column_encoding=dict.fromkeys(delta, "DELTA_BINARY_PACKED"),
            )
            meta["sha256"][key] = digest(path)
        (stage / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        stage.rename(folder)
    return meta


def capture(args, connect):
    check_day(args.date)
    syms, source = universe(args)
    root = args.out_root.resolve() / f"dt={args.date}"
    symbols = root / "symbols"
    # The historical collector also uses manifest.jsonl and summary.json.
    # Never append to that archive, even if the caller reused its root.
    marker = root / ".tdx-7719"
    if root.exists() and any(root.iterdir()) and not marker.is_file():
        raise FileExistsError("Choose a separate 7719 output directory")
    symbols.mkdir(parents=True, exist_ok=True)
    marker.touch(exist_ok=True)
    jobs = iter(syms)
    lock = threading.Lock()
    login = threading.Lock()
    stop = threading.Event()
    started = time.monotonic()
    counts = Counter()
    errors = []
    log = root / "manifest.jsonl"

    def record(symbol, status, attempt, meta=None, error=""):
        line = {
            "source": SOURCE,
            "day": args.date,
            "at": now().isoformat(),
            "symbol": symbol,
            "status": status,
            "attempts": attempt,
        }
        if error:
            line["error"] = error
        if meta:
            line.update({k: meta[k] for k in ("trades", "orders", "cancels", "host")})
        with lock:
            with log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(line) + "\n")
            counts[status] += 1
            counts["done"] += 1
            if error:
                errors.append(symbol)
            if counts["done"] == 1 or counts["done"] % args.progress_every == 0:
                elapsed = round(time.monotonic() - started, 1)
                print(
                    f"{counts['done']}/{len(syms)} {dict(counts)} {elapsed}s",
                    flush=True,
                )

    def worker():
        session = None
        try:
            while not stop.is_set():
                with lock:
                    symbol = next(jobs, None)
                if symbol is None:
                    break
                folder = symbols / symbol
                if folder.exists():
                    try:
                        meta = existing(folder, args.date, symbol)
                    except Exception as exc:
                        record(symbol, "invalid_saved", 0, error=type(exc).__name__)
                    else:
                        record(symbol, "resumed", 0, meta)
                    continue
                for n in range(1, args.retries + 2):
                    check_day(args.date)
                    if session is None:
                        # Serialize logins and stop every worker at the first
                        # rejected connection. Do not retry credentials.
                        with login:
                            if stop.is_set():
                                return
                            try:
                                session = connect(
                                    credentials=args.credentials,
                                    timeout_ms=args.timeout_ms,
                                )
                            except Exception:
                                stop.set()
                                record(symbol, "connect_error", n, error="Login failed")
                                return
                    try:
                        tables, tails = fetch(session, symbol, args.batch)
                    except Exception as exc:
                        # API exceptions may include local credential paths.
                        status = "error"
                        reason = type(exc).__name__
                        if isinstance(exc, (EmptyDay, IncompleteDay)):
                            status = "empty" if isinstance(exc, EmptyDay) else "partial"
                            reason = str(exc)
                        elif session is not None:
                            session.close()
                            session = None
                        if n > args.retries:
                            record(symbol, status, n, error=reason)
                            break
                        if stop.wait(min(n, 5)):
                            return
                    else:
                        check_day(args.date)
                        meta = save(
                            folder, args.date, symbol, tables, tails, session.host
                        )
                        del tables
                        record(symbol, "saved", n, meta)
                        break
        except BaseException:
            stop.set()
            raise
        finally:
            if session is not None:
                session.close()

    print(f"7719 {args.date} {source} {len(syms)} symbols -> {root}", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        tasks = [pool.submit(worker) for _ in range(min(args.workers, len(syms)))]
        try:
            for job in tasks:
                job.result()
        finally:
            stop.set()
    summary = {
        "source": SOURCE,
        "day": args.date,
        "universe": source,
        "requested": len(syms),
        "not_attempted": len(syms) - counts["done"],
        "limit": args.limit,
        "counts": dict(counts),
        "unresolved": sorted(errors),
        "ok": not errors and counts["done"] == len(syms),
        "elapsed_seconds": round(time.monotonic() - started, 1),
    }
    tmp = root / f".summary-{os.getpid()}.tmp"
    tmp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    os.replace(tmp, root / "summary.json")
    print(json.dumps(summary), flush=True)
    return summary


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--date", required=True)
    p.add_argument("--data-dir", type=Path, default=data_dir())
    p.add_argument("--out-root", required=True, type=Path)
    p.add_argument("--credentials", default=os.getenv("ELTDX_L2_CREDENTIALS"))
    group = p.add_mutually_exclusive_group()
    group.add_argument("--codes")
    group.add_argument("--codes-file", type=Path)
    # A new 7719 login can disconnect the previous session for the same account.
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--timeout-ms", type=int, default=15000)
    p.add_argument("--retries", type=int, default=2)
    p.add_argument("--progress-every", type=int, default=50)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args(argv)
    if (
        min(args.workers, args.timeout_ms, args.progress_every) < 1
        or min(args.retries, args.limit) < 0
        or not 1 <= args.batch <= 64
    ):
        p.error("Invalid worker, timeout, progress, retry, limit or batch value")
    return args


def main(argv=None):
    args = parse_args(argv)
    if not args.credentials:
        raise SystemExit("Specify --credentials or ELTDX_L2_CREDENTIALS")
    from eltdx import l2

    return 0 if capture(args, l2.connect)["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
