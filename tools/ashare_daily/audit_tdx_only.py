"""Calculate from TDX .tck/.img alone. Optional reference check runs afterwards."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from ashare_daily import l2, tdx_clock, tdx_only
from ashare_daily.l2_ref.moments import POWER_RUNTIME


def _digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _worker(task, evidence=None, *, require_v2=False):
    root, day, symbol = task
    tck, img = tdx_only.load_active(root, day, symbol, require_v2=require_v2)
    snap, deal, order, prior, adjusted = tdx_clock.factor_frames(
        tck, img, symbol, evidence
    )
    origins = snap.pop("_row_source")
    if not origins.isin(["reported", "clock", "replayed"]).all():
        raise ValueError(f"{symbol}: missing row origin")
    ms = np.rint(snap.seconds.to_numpy() * 1000).astype("<i8")
    info = {
        "symbol": symbol,
        "date": day,
        "version": img.attrs["header"]["version"],
        "shared_clock_moves": adjusted,
        "clock_members": ",".join(
            sorted(
                set(evidence.members + evidence.edge_members + evidence.lunch_members)
            )
        )
        if evidence
        else "",
        "edge_members": ",".join(evidence.edge_members) if evidence else "",
        "channel_members": ",".join(evidence.channel_members) if evidence else "",
        "raw_events": len(tck),
        "raw_updates": len(img),
        "rows": len(snap),
        "reported": int((origins == "reported").sum()),
        "clock": int((origins == "clock").sum()),
        "replayed": int((origins == "replayed").sum()),
        "clock_sha256": hashlib.sha256(ms.tobytes()).hexdigest(),
    }
    # Keep a trace of ambiguity in the idle period. A zero-volume heartbeat
    # can still contribute to the factor calculation. Never suppress a real
    # update just because there is no new trade.
    info["lunch_omitted"] = snap.attrs.get("tdx_lunch_omitted", 0)
    info["lunch_added"] = int("tdx_lunch_added" in snap.attrs)
    info["lunch_added_second"] = snap.attrs.get("tdx_lunch_added")
    info["lunch_witnesses"] = ",".join(evidence.lunch_witnesses) if evidence else ""
    moved = (
        ~np.isin(prior, snap.seconds.to_numpy())
        if info["lunch_omitted"] or info["lunch_added"]
        else prior != snap.seconds.to_numpy()
    )
    info["call_moves"] = int(np.count_nonzero(moved & (prior < 33900)))
    info["post_moves"] = int(np.count_nonzero(moved & (prior >= 54000)))
    info["replayed_ms"] = ",".join(map(str, ms[origins.to_numpy() == "replayed"]))
    wait = (ms >= 33960000) & (ms < 34200000)
    for origin in ("reported", "clock"):
        info[f"wait_{origin}_ms"] = ",".join(
            map(str, ms[wait & (origins.to_numpy() == origin)])
        )
    info["wait_prints"] = int(np.count_nonzero(wait & (snap.volume.to_numpy() > 0)))
    offset = snap.attrs.get("tdx_offset_ms")
    source_ms = np.rint(l2._time_sec(img.time_ms.to_numpy()) * 1000).astype(np.int64)
    step = 30 if symbol.endswith(".SH") else 60 if symbol.endswith(".SZ") else None
    info["offset_ms"] = offset
    source_wait = source_ms[(source_ms >= 33960000) & (source_ms < 34200000)]
    info["wait_raw_updates"] = len(source_wait)
    info["wait_omitted_times"] = len(np.setdiff1d(source_wait, ms[wait]))
    info["regressions"] = int((np.diff(source_ms) < 0).sum())
    info["lunch"] = int(((ms > 41403000) & (ms < 46800000)).sum())
    info["preopen_unset"] = len(
        img.attrs["header"].get("source", {}).get("preopen_unset", ())
    )
    if step and "tdx_phase" in snap.attrs:
        # Use the actual clock decision after deduplication and replay.
        phase = snap.attrs["tdx_phase"]
        delayed = snap.attrs["tdx_delayed"]
        info["phase"] = phase
        info["delayed"] = int(delayed)
        info["phase_ms"] = (
            (phase + int(delayed)) * 1000 + offset if offset is not None else None
        )
        info["wait_phase"] = snap.attrs["tdx_wait_phase"]
        mark = (34020 - step + info["wait_phase"]) * 1000
        info["raw_auction_updates"] = int((source_ms == mark).sum())
        info["auction_origin"] = next(iter(origins[ms == mark]), "absent")
    if info["version"] == 2:
        supplied, odd = 0, 0
        for side in ("bid", "ask"):
            for j in range(1, 11):
                mask = img[f"{side}_shares_valid_{j}"].to_numpy(dtype=bool)
                shares = img[f"{side}_shares_{j}"].to_numpy()
                supplied += int(mask.sum())
                odd += int(((shares % 100 != 0) & mask).sum())
        info.update(valid_sizes=supplied, odd_sizes=odd)
    for kind in ("tck", "img"):
        info[kind + "_sha256"] = _digest(root / f"dt={day}" / kind / f"{symbol}.bin.gz")
    return info, l2.compute_frames(snap, deal, order, symbol)


def replay(root, day, symbols, workers, *, require_v2=False, shared_tdx_clock=False):
    """No L1, reference, Wind, THS, overlays, or session-specific clock inputs."""
    if len(l2.L2_COLUMNS) != 211 or len(set(l2.L2_COLUMNS)) != 211:
        raise ValueError("Invalid L2 schema")
    require_v2 = require_v2 or shared_tdx_clock
    active, inactive = tdx_only.inventory(root, day, symbols, require_v2=require_v2)
    clocks = tdx_clock.session_clocks(root, day, active) if shared_tdx_clock else {}
    tasks = [(root, day, s) for s in active]
    details, result = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for info, row in pool.map(
            partial(_worker, require_v2=require_v2),
            tasks,
            (clocks.get(s) for s in active),
        ):
            details.append(info)
            result.append(row)
            if len(details) % 500 == 0:
                print(day, len(details), "/", len(active), flush=True)
    data = pd.DataFrame(result, index=active)[l2.L2_COLUMNS]
    l2.align_count_types(data)
    return data, pd.DataFrame(details).set_index("symbol"), inactive


def validate(data, details, day, out, symbols):
    # The optional verifier only receives completed results.
    from ashare_daily.common import data_dir, partition_path
    from audit_l1_l2 import compare, _read_reference

    path = partition_path(data_dir(), "6_ml_datasets/l1_l2_factors", day)
    ref = _read_reference(path)
    if not ref.date.eq(pd.Timestamp(day)).all() or not ref.symbol.is_unique:
        raise ValueError("Reference date or duplicate symbols")
    ref = ref.set_index("symbol")
    expected_symbols = set(ref.index)
    if symbols is not None:
        expected_symbols.intersection_update(symbols)
    missing = sorted(expected_symbols - set(data.index))
    extra = sorted(set(data.index) - set(ref.index))
    if missing or extra:
        raise ValueError(
            f"Reference key mismatch: missing={len(missing)} {missing[:3]}, extra={len(extra)} {extra[:3]}"
        )
    expected = ref.loc[data.index, data.columns]
    stats = compare(data, expected)
    stats.to_csv(out / f"compared_{day}.tsv", sep="\t", index_label="field")
    diff = (data.isna() != expected.isna()) | (
        data.ne(expected).fillna(False) & expected.notna()
    )
    details["different"] = diff.sum(axis=1)
    return {
        "reference_sha256": _digest(path),
        "exact_columns": int((stats.different.eq(0) & ~stats.dtype_diff).sum()),
        "different": int(stats.different.sum()),
        "affected_symbols": int((details.different > 0).sum()),
        "one_sided_null": int(stats.one_sided_null.sum()),
        "dtype_diff": int(stats.dtype_diff.sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dates", required=True, help="Comma-separated YYYYMMDD dates")
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--symbols-file", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--require-v2",
        action="store_true",
        help="Reject legacy or mixed snapshot versions",
    )
    parser.add_argument(
        "--shared-tdx-clock",
        action="store_true",
        help="Use corroborated same-day TDX times for inferred SH heartbeats (requires v2)",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Only after computing each day, check the local reference",
    )
    args = parser.parse_args()
    if args.workers <= 0:
        parser.error("Expected positive workers")
    symbols = None
    if args.symbols_file:
        symbols = args.symbols_file.read_text(encoding="utf-8-sig").split()
    out = args.report_dir
    out.mkdir(parents=True, exist_ok=True)
    failed = False
    for day in args.dates.split(","):
        if len(day) != 8 or datetime.strptime(day, "%Y%m%d").strftime("%Y%m%d") != day:
            parser.error("Expected YYYYMMDD dates")
        data, details, inactive = replay(
            args.raw_root,
            day,
            symbols,
            args.workers,
            require_v2=args.require_v2,
            shared_tdx_clock=args.shared_tdx_clock,
        )
        summary = {
            "date": day,
            "source": "tdx",
            "power_runtime": POWER_RUNTIME,
            "shared_tdx_clock": args.shared_tdx_clock,
            "shared_clock_moves": int(details.shared_clock_moves.sum()),
            "call_moves": int(details.call_moves.sum()),
            "post_moves": int(details.post_moves.sum()),
            "lunch_omitted": int(details.lunch_omitted.sum()),
            "lunch_added": int(details.lunch_added.sum()),
            "wait_omitted_times": int(details.wait_omitted_times.sum()),
            "selection": "sample" if symbols is not None else "raw_inventory",
            "no_trade_symbols": inactive,
            "stocks": len(data),
            "fields": len(data.columns),
            "values": data.size,
            "versions": details.version.value_counts().to_dict(),
            "rows": details[["reported", "clock", "replayed"]].sum().to_dict(),
            "result_digest": hashlib.sha256(
                pd.util.hash_pandas_object(data, index=True).values.tobytes()
            ).hexdigest(),
        }
        if args.compare:
            report = validate(data, details, day, out, symbols)
            summary["comparison"] = report
            failed |= bool(report["different"] or report["dtype_diff"])
        details.to_csv(out / f"inputs_{day}.tsv", sep="\t")
        (out / f"tdx_{day}.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print(day, summary, flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
