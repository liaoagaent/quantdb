"""Wind time-precision experiment only. This is not a THS or 7719 replay.

Both runs use the very same Wind snapshot and event rows. Only the derived
trade and order seconds are floored, without sorting or changing raw times.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import audit_today_factors as audit
from audit_tdx_static import _bad


def _frames(folder, symbol, day):
    # audit._wind evaluates the model immediately. Here we need both views
    # of the same validated inputs without loading the CSV files twice.
    snap, deal, order = audit.WIND
    times = audit.wind_clock.wind_times(folder / snap, symbol, day, check_coverage=True)
    for name in (deal, order):
        audit._events(folder / name, symbol, day)
    io = audit.wind_io
    trades = io.load_deal(folder)
    quotes = io.load_snapshot(folder, deal=trades)
    orders = io.load_order(folder)
    for name, rows, columns in (
        (snap, quotes, io.SNAP_COLS),
        (deal, trades, io.DEAL_COLS),
        (order, orders, io.ORDER_COLS),
    ):
        if (
            rows.empty
            or not set(columns).issubset(rows)
            or not rows.wind_code.eq(symbol).fillna(False).all()
            or not rows.trade_date.astype(str).eq(day).all()
            or not rows.seconds.between(0, 86400, inclusive="left").fillna(False).all()
        ):
            raise ValueError(f"Invalid Wind table {name}")
    if not np.array_equal(times, quotes.seconds.to_numpy()):
        raise ValueError("Wind snapshot clock changed during replay")
    return quotes, trades, orders


def _one(task):
    day, symbol, root = task
    try:
        quotes, trades, orders = _frames(root / symbol, symbol, day)
        seconds = []
        info = {}
        for name, events in (("trade", trades), ("order", orders)):
            floored = np.floor(events.seconds)
            info[f"{name}_rows"] = len(events)
            info[f"{name}_changed"] = int(events.seconds.ne(floored).sum())
            seconds.append(events.assign(seconds=floored))
        compute = audit.l2.compute_frames
        original = compute(quotes, trades, orders, symbol)
        trial = compute(quotes, *seconds, symbol)
        if set(original) != set(audit.FIELDS) or set(trial) != set(audit.FIELDS):
            raise ValueError("Incomplete factor schema")
        return symbol, {"wind": original, "floor": trial}, info, None
    except Exception as exc:
        return symbol, None, None, f"{type(exc).__name__}: {exc}"


def _report(out, summary, records, metrics, gaps):
    symbols = sorted(records)
    pd.DataFrame(gaps, columns=["symbol", "issue"]).to_csv(
        out / "gaps.tsv", sep="\t", index=False
    )
    summary.update(compared=len(symbols), missing=len(gaps), complete=not gaps)
    if symbols:
        trial = audit._values(records, symbols, "floor")
        wind = audit._values(records, symbols, "wind")
        fields = audit.compare(trial, wind)
        bad = _bad(trial, wind)
        fields["unequal"] = bad.sum(axis=0)
        changed = fields[fields.unequal.gt(0) | fields.dtype_diff]
        fields.to_csv(out / "fields.tsv", sep="\t", index_label="field")
        changed.to_csv(out / "changed_fields.tsv", sep="\t", index_label="field")
        stocks = pd.DataFrame.from_dict(metrics, orient="index").loc[symbols]
        summary.update({k: int(stocks[k].sum()) for k in stocks})
        stocks["unequal"] = bad.sum(axis=1)
        stocks.to_csv(out / "stocks.tsv", sep="\t", index_label="symbol")
        summary.update(
            values=bad.size,
            changed_stocks=int(stocks.unequal.gt(0).sum()),
            changed_fields=len(changed),
            exact_fields=len(fields) - len(changed),
            unequal=int(fields.unequal.sum()),
            signed_zero_diff=int(fields.signed_zero_diff.sum()),
            one_sided_null=int(fields.one_sided_null.sum()),
            dtype_diff=int(fields.dtype_diff.sum()),
        )
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    (out / "summary.json").write_text(text, encoding="utf-8")
    print(text, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", required=True)
    parser.add_argument("--wind-root", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--symbols-file", type=Path)
    parser.add_argument("--universe", type=Path)
    args = parser.parse_args(argv)
    day = args.date
    if not (
        day.isdigit() and len(day) == 8 and args.workers > 0 and args.wind_root.strip()
    ):
        parser.error("Expected YYYYMMDD, positive workers and a Wind input directory")
    if len(audit.FIELDS) != 211 or len(set(audit.FIELDS)) != 211:
        raise ValueError("Expected 211 distinct L2 fields")
    path = args.universe or audit.ROOT / "data" / "l2_compare" / day / "universe.csv"
    active, digest = audit._universe(path, day)
    targets = active
    if args.symbols_file:
        targets = args.symbols_file.read_text(encoding="utf-8-sig").split()
        if (
            not targets
            or len(set(targets)) != len(targets)
            or set(targets) - set(active)
        ):
            parser.error("Expected unique active factor pool symbols")
    root = Path(args.wind_root).resolve()
    out = args.output_dir.resolve() / f"seconds_{day}_{datetime.now():%H%M%S_%f}"
    audit._check_shadow(out)
    if out.is_relative_to(root):
        parser.error("Use a separate report directory outside the Wind input")
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    print(out, "requested", len(targets), flush=True)
    records, metrics, gaps = {}, {}, []
    tasks = [(day, symbol, root) for symbol in targets]

    def collect(results):
        for i, (symbol, row, info, issue) in enumerate(results, 1):
            if issue:
                gaps.append((symbol, issue))
            else:
                records[symbol], metrics[symbol] = row, info
            if i % 100 == 0:
                print(i, "/", len(tasks), "missing", len(gaps), flush=True)

    if args.workers == 1:
        collect(map(_one, tasks))
    else:
        with ProcessPoolExecutor(args.workers, initializer=audit._threads) as pool:
            collect(pool.map(_one, tasks, chunksize=2))
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Universe changed during replay")
    summary = {
        "date": day,
        "experiment": __doc__.strip(),
        "universe_sha256": digest,
        "active": len(active),
        "requested": len(targets),
        "full_pool": len(active) == len(targets),
        "power_runtime": audit.POWER_RUNTIME,
        "elapsed_seconds": round(time.monotonic() - start, 2),
    }
    _report(out, summary, records, metrics, gaps)
    return int(bool(gaps))


if __name__ == "__main__":
    raise SystemExit(main())
