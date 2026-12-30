"""Compare original TDX IMG, THS 4096 and optional Wind books offline.

Use exact exchange times and occurrence numbers. No resampling, forward filling
or synthetic rows. An exact pair requires both complete clocks and all forty
price and share fields, including empty levels. Keep uncovered stocks visible.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, os.getenv("ELTHS_SRC", str(ROOT.parent / "elths" / "src")))

from ashare_daily import l2_io  # noqa: E402
from audit_l2_alignment import END, elapsed_ms, wind_raw  # noqa: E402
from backend.shared.stock_utils import StockCodeUtil  # noqa: E402
from capture_today_ths import read_response, valid_market  # noqa: E402

BOOK = [
    f"{side}_{field}{i}"
    for side in ("bid", "ask")
    for field in ("price", "vol")
    for i in range(1, 11)
]
WINDOWS = {
    "auction": (33_300_000, 33_960_000),
    "wait": (33_960_000, 34_200_000),
    "lunch": (41_404_000, 46_800_000),
    "post": (54_003_000, END + 1),
}


def numbered(ms, book):
    """Time window 09:15:00 through 15:01:30 inclusive. Keep repetitions."""
    ms = np.asarray(ms, dtype=np.int64)
    book = np.asarray(book, dtype=np.float64)
    if book.shape != (len(ms), len(BOOK)):
        raise ValueError("book dimensions")
    keep = (ms >= 33_300_000) & (ms <= END)
    if not keep.any():
        raise ValueError("empty session")
    ms, book = ms[keep], book[keep]
    order = ms.argsort(kind="stable")
    ms = ms[order]
    idx = np.arange(len(ms))
    rank = idx - np.maximum.accumulate(np.where(np.r_[True, np.diff(ms) != 0], idx, 0))
    if rank.max() >= 1_000_000:
        raise ValueError("occurrence overflow")
    return ms * 1_000_000 + rank, book[order]


def tdx_book(path):
    h, c = l2_io.read_img_arrays(path)
    if h["version"] != 2:
        raise ValueError("expected IMG v2 share fields")
    fields = []
    for side in ("bid", "ask"):
        shares = np.where(c[side + "_shares_valid"], c[side + "_shares"], np.nan)
        fields.extend([c[side + "_px"], shares])
    return numbered(elapsed_ms(c["time_ms"]), np.column_stack(fields))


def ths_book(folder, entry):
    from elths._native import parse_hd1_response
    from elths.l2 import _ASK_LEVEL_PAIRS, _BID_LEVEL_PAIRS, _hd1_header

    raw = read_response(folder, entry)
    rows = parse_hd1_response(raw)
    if len(rows) != _hd1_header(raw)[0] or len(rows) != entry["declared"]:
        raise ValueError("truncated response")
    code, market = StockCodeUtil.split_suffix(entry["symbol"])
    request = entry["request"]
    if not valid_market(market, request["market"]) or not request[
        "datetime_expr"
    ].startswith("4096("):
        raise ValueError("wrong market or stream")
    if any(r.get("code") and r["code"] != code for r in rows):
        raise ValueError("wrong symbol")
    midnight = datetime.strptime(entry["date"], "%Y%m%d").replace(
        tzinfo=timezone(timedelta(hours=8))
    )
    rows = [r for r in rows if r["dt1"] < 0x80000000]
    if len(rows) != entry["rows"]:
        raise ValueError("unexpected row count")
    seconds = np.array([r["dt1"] for r in rows]) - midnight.timestamp()
    if not ((seconds >= 0) & (seconds < 86400) & (seconds % 1 == 0)).all():
        raise ValueError("wrong date or non-integer seconds")
    ids = []
    for first, levels in [(20, _BID_LEVEL_PAIRS), (21, _ASK_LEVEL_PAIRS)]:
        ids.extend([first, *(p for p, _ in levels[1:]), *(v for _, v in levels)])
    keys = [f"dt{i}" for i in ids]
    for row in rows:
        for key, value in row.items():
            if key.endswith("_raw") and value == b"\xff" * 4 and key[:-4] in row:
                row[key[:-4]] = None
    book = pd.DataFrame.from_records(rows, columns=keys).to_numpy(dtype=float)
    return numbered(seconds * 1000, book)


def clock_stats(keys):
    ms = keys // 1_000_000
    out = {"rows": len(keys), "repeats": int(np.count_nonzero(keys % 1_000_000))}
    for name, (start, end) in WINDOWS.items():
        out[name] = int(np.count_nonzero((ms >= start) & (ms < end)))
    out["rest"] = len(keys) - sum(out[name] for name in WINDOWS)
    return out


def pair(left, right):
    a, b = left[0], right[0]
    common, i, j = np.intersect1d(a, b, assume_unique=True, return_indices=True)
    x, y = left[1][i], right[1][j]
    valid = np.isfinite(x) & np.isfinite(y)
    mismatch = valid & (x != y)
    complete = valid.all(axis=1)
    exact = complete & ~mismatch.any(axis=1)
    return {
        "common": len(common),
        "only_left": len(a) - len(common),
        "only_right": len(b) - len(common),
        "complete_rows": int(complete.sum()),
        "exact_rows": int(exact.sum()),
        "compared_cells": int(valid.sum()),
        "different_cells": int(mismatch.sum()),
        "missing_cells": int(valid.size - valid.sum()),
        "exact_stocks": int(len(a) == len(b) == len(common) > 0 and exact.all()),
    }


def coverage(wind, tdx, ths, *, wind_values=None, ths_values=None):
    """Separate clock overlap from recoverable 40-field books, by occurrence."""
    missing_tdx = np.setdiff1d(wind, tdx, assume_unique=True)
    missing_both = np.setdiff1d(missing_tdx, ths, assume_unique=True)
    stats = {
        "missing_tdx": len(missing_tdx),
        "recoverable_times": len(missing_tdx) - len(missing_both),
        **{"missing_both_" + k: v for k, v in clock_stats(missing_both).items()},
    }
    if wind_values is None and ths_values is None:
        return stats
    if np.shape(wind_values) != (len(wind), len(BOOK)) or np.shape(ths_values) != (
        len(ths),
        len(BOOK),
    ):
        raise ValueError("Expected both full numbered books")
    # The keys already contain the occurrence rank in the original feed.
    # Renumbering after TDX subtraction would pair a later repeat with an
    # earlier THS quote at the same second.
    common = np.intersect1d(missing_tdx, ths, assume_unique=True)
    left = wind_values[np.searchsorted(wind, common)]
    right = ths_values[np.searchsorted(ths, common)]
    complete = np.isfinite(left).all(axis=1) & np.isfinite(right).all(axis=1)
    exact = complete & (left == right).all(axis=1)
    stats.update(
        recoverable_incomplete_rows=int((~complete).sum()),
        recoverable_conflict_rows=int((complete & ~exact).sum()),
        **{"recoverable_exact_" + k: v for k, v in clock_stats(common[exact]).items()},
    )
    return stats


def _check_request(entry, day, symbol):
    """Reject a stale manifest or request before opening the associated response."""
    if (
        entry.get("date") != day
        or entry.get("symbol") != symbol
        or entry.get("period") != 4096
        or entry.get("status") != "ok"
    ):
        raise ValueError("Unexpected THS manifest identity")
    clock = entry["request"]["datetime_expr"]
    interval = re.fullmatch(r"4096\(([0-9]+)-([0-9]+)\)", clock)
    start = (
        datetime.strptime(day, "%Y%m%d")
        .replace(tzinfo=timezone(timedelta(hours=8)))
        .timestamp()
    )
    if not interval or not (
        start <= int(interval[1]) <= int(interval[2]) < start + 86400
    ):
        raise ValueError("Wrong THS request date or interval")


def inspect(task):
    s, day, raw, folder, entry, wind = task
    out, books = {"symbol": s}, {}

    def read(name, loader):
        try:
            book = loader()
        except Exception as exc:
            out[name + "_error"] = type(exc).__name__ + " " + str(exc)[:120]
        else:
            books[name] = book
            out[name + "_error"] = ""
            out.update({name + "_" + k: v for k, v in clock_stats(book[0]).items()})

    read("tdx", lambda: tdx_book(raw / "img" / f"{s}.bin.gz"))
    if entry:

        def checked_ths():
            _check_request(entry, day, s)
            return ths_book(folder, entry)

        read("ths", checked_ths)
    else:
        out["ths_error"] = "No successful 4096 response"
    if wind:

        def wind_book():
            df = wind_raw(wind / s / "行情.csv", day, s)
            if df[["wind_code", "trade_date"]].isna().any(axis=None):
                raise ValueError("Missing Wind identity")
            return numbered(df.index, df[BOOK].to_numpy())

        read("wind", wind_book)
    for a, b in [("tdx", "ths"), ("wind", "tdx"), ("wind", "ths")]:
        if a in books and b in books:
            metrics = pair(books[a], books[b])
            out.update({f"{a}_{b}_{k}": v for k, v in metrics.items()})
    if len(books) == 3:
        out.update(
            coverage(
                books["wind"][0],
                books["tdx"][0],
                books["ths"][0],
                wind_values=books["wind"][1],
                ths_values=books["ths"][1],
            )
        )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--date", required=True)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--symbols-file", type=Path)
    p.add_argument("--tdx-root", type=Path, default=ROOT / "data/ashare_l2_raw")
    p.add_argument("--ths-root", type=Path)
    p.add_argument("--wind-dir", type=Path, help="Extracted day with symbol folders")
    p.add_argument("--output-dir", required=True, type=Path)
    args = p.parse_args()
    day = args.date
    stamp = datetime.strptime(day, "%Y%m%d")
    if stamp.strftime("%Y%m%d") != day or args.workers < 1:
        p.error("Invalid date or workers")
    base = ROOT / "data/l2_compare" / day
    raw = args.tdx_root / f"dt={day}"
    ths = (args.ths_root or base / "ths") / f"dt={day}"
    entries = {}
    for log in sorted(ths.glob("manifest*.jsonl")):
        with log.open(encoding="utf8") as f:
            for line in f:
                if not line.endswith("\n"):
                    continue
                r = json.loads(line)
                if (
                    r["date"] == day
                    and r["period"] == 4096
                    and r["status"] == "ok"
                    and r["captured_at"]
                    > entries.get(r["symbol"], {}).get("captured_at", "")
                ):
                    entries[r["symbol"]] = r
    universe = pd.read_csv(base / "universe.csv")
    if (
        not universe.symbol.is_unique
        or not universe.time.eq(stamp.date().isoformat()).all()
    ):
        p.error("Invalid universe")
    if args.symbols_file:
        sample = args.symbols_file.read_text(encoding="utf-8-sig").splitlines()
        universe = universe[universe.symbol.isin(sample)]
        if not len(sample) == len(universe):
            p.error("Unrecognized or duplicate symbols")
    if (
        universe.empty
        or universe.symbol.isna().any()
        or any(
            not StockCodeUtil.split_suffix(s)[0] or StockCodeUtil.normalize(s) != s
            for s in universe.symbol
        )
    ):
        p.error("Invalid symbol list")
    rows = []
    tasks = ((s, day, raw, ths, entries.get(s), args.wind_dir) for s in universe.symbol)
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(inspect, tasks, chunksize=4):
            rows.append(row)
            if len(rows) % 500 == 0:
                print(len(rows), "/", len(universe), flush=True)
    result = pd.DataFrame(rows)
    result["market"] = universe.symbol.map(StockCodeUtil.exchange).to_numpy()
    result["active"] = universe.active.to_numpy()
    result["stocks"] = 1
    errors = result.filter(regex="_error$").ne("")
    result["fully_paired"] = (~errors.any(axis=1)).astype(int)
    folder = args.output_dir / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    result.to_csv(folder / "stocks.csv", index=False)
    result.groupby(["market", "active"]).sum(numeric_only=True, min_count=1).to_csv(
        folder / "summary.csv"
    )
    result.loc[~errors.any(axis=1)].groupby(["market", "active"]).sum(
        numeric_only=True, min_count=1
    ).to_csv(folder / "paired.csv")
    print(folder, flush=True)
    print(result.sum(numeric_only=True, min_count=1).to_string())
    return int(errors.any(axis=None))


if __name__ == "__main__":
    raise SystemExit(main())
