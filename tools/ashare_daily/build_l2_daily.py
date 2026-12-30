#!/usr/bin/env python3
"""Build `6_ml_datasets/l1_l2_factors` (329 columns) from L1 + Rust-collected L2.

Example:
  python tools/ashare_daily/build_l2_daily.py --date 20261218 \
      --symbols 600519.SH,000001.SZ --output-dir temp/l1_l2_20261218
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from functools import partial
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ashare_daily import l1, l2, tdx_clock, tdx_only  # noqa: E402
from ashare_daily.common import shadow_partition_path  # noqa: E402
from ashare_daily.common import atomic_write_parquet, data_dir, partition_path  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ashare_daily.l2_build")

L1_L2_COLUMNS = [c for c in l1.L1_COLUMNS if c != "time"] + list(l2.L2_COLUMNS)
L2_DATASET = "6_ml_datasets/l1_l2_factors"
_DATASETS = {
    "1_kline_data",
    "2_base_sector",
    "3_financial_data",
    "4_bond_etf",
    "5_technical_derived",
    "6_ml_datasets",
}


def _check_shadow(path: Path) -> None:
    if any(part.casefold() in _DATASETS for part in path.resolve().parts):
        raise ValueError("Clock output must be outside all QuantDB datasets")


def _publish_once(frame, path):
    """Expose a complete partition only if no other writer has published it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=".tdx-", suffix=".tmp", delete=False
    ) as stream:
        temp = Path(stream.name)
    try:
        frame.to_parquet(temp, index=False)
        digest = hashlib.sha256(temp.read_bytes()).hexdigest()
        # On Windows rename refuses an existing target. POSIX rename would
        # replace it, so create the destination link exclusively there.
        if os.name == "nt":
            os.rename(temp, path)
        else:
            os.link(temp, path)
        return digest
    finally:
        temp.unlink(missing_ok=True)


def _existing_partition(path, day):
    """Never infer ownership from a sidecar left by an older local build."""
    frame = pd.read_parquet(path)
    if (
        frame.columns.tolist() != L1_L2_COLUMNS
        or frame.empty
        or frame.symbol.isna().any()
        or not frame.symbol.is_unique
        or not frame.date.eq(pd.Timestamp(day)).fillna(False).all()
    ):
        raise ValueError(f"Invalid existing L1/L2 partition, left intact: {path}")
    return {
        "date": day,
        "output": str(path),
        "skipped": "existing partition preserved",
        "rows": len(frame),
        "columns": len(frame.columns),
    }


def _prior_days(days, target: str) -> tuple[str, ...]:
    """Accept only explicitly supplied, strictly earlier TDX sessions."""
    previous = ""
    result = []
    for day in days:
        if not isinstance(day, str) or len(day) != 8 or not day.isdigit():
            raise ValueError("Expected YYYYMMDD in --tdx-prior-days")
        datetime.strptime(day, "%Y%m%d")
        if not previous < day < target:
            raise ValueError("Expected unique chronological dates before the target")
        result.append(day)
        previous = day
    return tuple(result)


def _worker(
    task, *, wind_clock_root=None, tdx_static_clock=False
) -> tuple[str, dict | None, str | None]:
    if tdx_static_clock:
        task, proposal = task[:-1], task[-1]
    symbol, l1_row, raw_root_s, date_str, columns, gap, shared, evidence = task
    try:
        out = {c: l1_row.get(c) for c in columns if c not in l2.L2_COLUMNS}
        if wind_clock_root is not None:
            from ashare_daily import wind_clock

            info, factors = wind_clock.compute(
                Path(raw_root_s), date_str, symbol, evidence, wind_clock_root
            )
            if set(factors) != set(l2.L2_COLUMNS):
                raise ValueError("Incomplete Wind clock factor schema")
            out.update(factors)
            out["_wind_clock"] = info
            return symbol, out, None
        tck, img = tdx_only.load_active(
            Path(raw_root_s), date_str, symbol, require_v2=shared
        )
        if shared:
            snap, deal, order, _, _ = tdx_clock.factor_frames(
                tck, img, symbol, evidence
            )
            if tdx_static_clock:
                from ashare_daily import tdx_static

                snap, info = tdx_static.apply(snap, deal, order, symbol, proposal)
                out["_tdx_static"] = info
                snap = snap.drop(columns="_row_source")
            else:
                snap.pop("_row_source")
            factors = l2.compute_frames(snap, deal, order, symbol)
            if tdx_static_clock and set(factors) != set(l2.L2_COLUMNS):
                raise ValueError("Incomplete TDX static clock factor schema")
            out.update(factors)
        else:
            out.update(
                l2.compute_l2_factors(tck, img, symbol=symbol, auction_gap_ms=gap)
            )
        return symbol, out, None
    except Exception as exc:  # noqa: BLE001
        return symbol, None, f"{type(exc).__name__}: {exc}"


def build_l2_daily(
    date_str: str,
    *,
    root: Path | None = None,
    raw_root: Path | None = None,
    symbols: list[str] | None = None,
    output_dir: Path | None = None,
    workers: int = 8,
    limit: int = 0,
    auction_gap_ms: tuple[int, int] | None = None,
    shared_tdx_clock: bool = False,
    wind_clock_root: Path | None = None,
    tdx_static_clock: bool = False,
    tdx_prior_days: tuple[str, ...] = (),
    tdx_static_weights: bool = False,
) -> dict:
    # The production path always uses the full v2 universe and automatically
    # selected history. Manual plans and alternate sources stay isolated.
    publish = output_dir is None
    date_str = str(date_str).replace("-", "")
    if len(date_str) != 8 or not date_str.isdigit() or workers < 1:
        raise ValueError("Expected YYYYMMDD and positive workers")
    datetime.strptime(date_str, "%Y%m%d")
    if publish:
        if (
            symbols is not None
            or limit
            or auction_gap_ms is not None
            or wind_clock_root is not None
            or shared_tdx_clock
            or tdx_static_clock
            or tdx_static_weights
            or tdx_prior_days
        ):
            raise ValueError("Samples and explicit clock trials require --output-dir")
        tdx_static_weights = True
    tdx_static_clock = tdx_static_clock or tdx_static_weights
    mixed = wind_clock_root is not None
    if mixed and tdx_static_clock:
        raise ValueError(
            "Cannot combine --tdx-static-clock or --tdx-static-weights "
            "with --wind-clock-root"
        )
    if tdx_prior_days and not tdx_static_clock:
        raise ValueError(
            "--tdx-prior-days requires --tdx-static-clock or --tdx-static-weights"
        )
    if mixed:
        wind_clock_root = Path(wind_clock_root)
    full_peers = mixed or tdx_static_clock
    if full_peers:
        shared_tdx_clock = True
    if tdx_static_clock:
        tdx_prior_days = _prior_days(tdx_prior_days, date_str)
    if shared_tdx_clock and auction_gap_ms is not None:
        raise ValueError("Cannot combine TDX evidence with manual clock overrides")
    if auction_gap_ms is not None:
        start, end = auction_gap_ms
        if not 0 <= start < end <= 60000:
            raise ValueError("Expected 0 <= START < END <= 60000 ms")
    root = Path(root) if root else data_dir()
    raw_root = Path(raw_root) if raw_root else root.parent / "ashare_l2_raw"
    if publish:
        out_path = partition_path(root, L2_DATASET, date_str)
        if out_path.is_file():
            return _existing_partition(out_path, date_str)
    else:
        out_path = shadow_partition_path(output_dir, date_str)
        if full_peers:
            _check_shadow(out_path)
            inputs = {root.resolve(), raw_root.resolve()}
            if mixed:
                inputs.add(wind_clock_root.resolve())
            if out_path.parent.parent in inputs:
                raise ValueError("Clock trial requires a separate --output-dir")
    t0 = time.time()
    l1_path = partition_path(root, "6_ml_datasets/l1_factors", date_str)
    if not l1_path.is_file():
        raise FileNotFoundError(f"missing l1_factors partition: {l1_path}")
    if publish:
        l1_digest = hashlib.sha256(l1_path.read_bytes()).hexdigest()
    l1df = pd.read_parquet(l1_path)
    if publish and (changed := l1.changed_inputs(root, date_str, l1df.attrs)):
        raise ValueError(f"Rebuild L1 before publishing, changed {changed}")
    if publish and (
        set(l1df.columns) != set(l1.L1_COLUMNS)
        or len(l1df.columns) != 119
        or l1df.symbol.isna().any()
        or not l1df.time.eq(pd.Timestamp(date_str)).fillna(False).all()
    ):
        raise ValueError(f"{date_str}: incomplete L1 schema or invalid keys")
    l1df["symbol"] = l1df["symbol"].astype(str)
    if (
        l1df.empty
        or not l1df.symbol.is_unique
        or not l1df.date.eq(pd.Timestamp(date_str)).all()
    ):
        raise ValueError("Invalid L1 date or stock universe")
    if len(set(l2.L2_COLUMNS)) != 211 or len(l2.L2_COLUMNS) != 211:
        raise ValueError("Incomplete L2 factor specification")
    l1_record = {r["symbol"]: r for r in l1df.to_dict(orient="records")}
    requested = sorted(l1_record) if symbols is None else [s.strip() for s in symbols]
    if limit > 0:
        requested = requested[:limit]
    if set(requested) - l1_record.keys():
        raise ValueError("Requested stock missing from L1")
    # Static clock trials use the full raw session even for a one-stock sample.
    if full_peers and (not requested or len(set(requested)) != len(requested)):
        raise ValueError("Expected a nonempty unique stock universe")
    peers, inactive = tdx_only.inventory(
        raw_root,
        date_str,
        None if full_peers else requested,
        require_v2=shared_tdx_clock,
        **({"exclude_bj": True} if publish else {}),
    )
    if publish:
        tdx_only.check_universe(date_str, l1df, peers, inactive)
        features = partition_path(root, "6_ml_datasets/features_daily", date_str)
        if features.is_file():
            keys = pd.read_parquet(features, columns=["symbol"]).symbol
            if not keys.is_unique or set(keys) != set(l1_record):
                raise ValueError("L1 universe differs from features_daily")
    elif full_peers:
        missing = l1_record.keys() - set(peers) - set(inactive)
        if missing:
            raise ValueError(f"Incomplete TDX inputs for L1: {sorted(missing)[:10]}")
        inactive = [s for s in inactive if s in l1_record]
    if not publish and any(l1_record[s].get("volume") != 0 for s in inactive):
        raise ValueError("Missing TDX trades for a stock with L1 activity")
    valid_syms = peers
    worker = _worker
    if full_peers:
        active = set(peers)
        valid_syms = [s for s in requested if s in active]
        if not valid_syms:
            raise ValueError("No active TDX instruments in requested sample")
        inactive = [s for s in requested if s not in active]
    if mixed:
        worker = partial(_worker, wind_clock_root=wind_clock_root)
    rows: dict[str, dict] = {}
    errors: dict[str, str] = {}
    clocks = (
        tdx_clock.session_clocks(raw_root, date_str, peers) if shared_tdx_clock else {}
    )
    tasks = [
        (
            s,
            l1_record[s],
            str(raw_root),
            date_str,
            L1_L2_COLUMNS,
            auction_gap_ms,
            shared_tdx_clock,
            clocks.get(s),
        )
        for s in valid_syms
    ]
    if tdx_static_clock:
        from ashare_daily import tdx_static

        if publish:
            from ashare_daily import tdx_history

            history = tdx_history.load(raw_root, date_str)
            today = tdx_static.scan(raw_root, date_str, peers, workers)
            if today.symbol.tolist() != peers:
                raise ValueError("Incomplete TDX clock observations")
            proposals, plan = tdx_static.infer([*history, today], weighted=True)
            log.info("TDX weighted clock sessions: %s", plan["days"])
        else:
            proposals, plan = tdx_static.plan(
                raw_root,
                date_str,
                peers,
                workers,
                tdx_prior_days,
                **({"weighted": True} if tdx_static_weights else {}),
            )
        # Send each worker its own proposal, never the entire market plan.
        tasks = [(*task, proposals.get(task[0])) for task in tasks]
        worker = partial(_worker, tdx_static_clock=True)
    if workers <= 1:
        for t in tasks:
            sym, row, err = worker(t)
            if row is not None:
                rows[sym] = row
            else:
                errors[sym] = err or "unknown"
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(worker, t): t[0] for t in tasks}
            done = 0
            for fut in as_completed(futs):
                sym, row, err = fut.result()
                if row is not None:
                    rows[sym] = row
                else:
                    errors[sym] = err or "unknown"
                done += 1
                if done % 200 == 0:
                    log.info(
                        "l2 factors %d/%d (%d ok, %d err)",
                        done,
                        len(tasks),
                        len(rows),
                        len(errors),
                    )
    if errors or len(rows) != len(valid_syms):
        raise RuntimeError(
            f"Incomplete TDX build, no output written: {list(errors.items())[:5]}"
        )
    if mixed:
        from ashare_daily.wind_clock import summarize

        summary = summarize(
            {s: row.pop("_wind_clock") for s, row in rows.items()}, peers
        )
    if tdx_static_clock:
        changes = [row.pop("_tdx_static") for row in rows.values()]
        static_summary = {
            "mode": "weighted" if tdx_static_weights else "clock",
            # Parquet attrs and provenance use JSON arrays for timing
            # intervals. Return exactly the same structure to Python callers.
            "plan": json.loads(json.dumps(plan, allow_nan=False)),
            "changed_symbols": sum(bool(c["added"] or c["removed"]) for c in changes),
            **{
                key: sum(int(c[key]) for c in changes)
                for key in ("added", "removed", "reported_removed")
            },
        }
    ordered = [rows[s] for s in valid_syms]
    df = pd.DataFrame(ordered, columns=L1_L2_COLUMNS)
    if not df.empty:
        l2.align_count_types(df)
        df["symbol"] = df["symbol"].astype(str)
        df["date"] = pd.to_datetime(date_str)
        df = df.sort_values("symbol").reset_index(drop=True)
    source = "tdx_wind_clock" if mixed else "tdx"
    df.attrs.update(source="self_built_ashare_daily", l2_source=source)
    if shared_tdx_clock:
        df.attrs["shared_tdx_clock"] = True
    if mixed:
        df.attrs["wind_clock"] = summary
    if tdx_static_clock:
        df.attrs["tdx_static_clock"] = static_summary
    if publish:
        if (
            df.shape != (len(peers), 329)
            or not df.columns.is_unique
            or df.symbol.tolist() != peers
        ):
            raise ValueError("Incomplete daily L1/L2 result")
        patch = l1df.attrs.get("source") == "self_built_ashare_daily"
        if patch:
            l1.apply_netflow_ranks(root, date_str, l1df, df)
        cache = tdx_history.save(raw_root, date_str, today)
        if hashlib.sha256(l1_path.read_bytes()).hexdigest() != l1_digest:
            raise RuntimeError("L1 changed during L2 replay, publication cancelled")
        if patch:
            atomic_write_parquet(l1df, l1_path)
        published_digest = _publish_once(df, out_path)
    else:
        atomic_write_parquet(df, out_path)
    report = {
        "date": date_str,
        "auction_gap_ms": auction_gap_ms,
        "shared_tdx_clock": shared_tdx_clock,
        "rows": len(df),
        "columns": len(df.columns),
        "requested": len(requested),
        "skipped_no_raw": 0,
        "l2_source": source,
        "no_trade_symbols": inactive,
        "errors": len(errors),
        "error_sample": dict(list(errors.items())[:10]),
        "output": str(out_path),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    if mixed:
        report["wind_clock"] = summary
    if tdx_static_clock:
        report["source"] = df.attrs["source"]
        report["tdx_static_clock"] = static_summary
    if publish:
        report.update(
            sha256=published_digest,
            l1_netflow_patch=patch,
            clock_cache=str(cache),
        )
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Build l1_l2_factors for a date")
    ap.add_argument("--date", required=True)
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--raw-root", default="")
    ap.add_argument("--symbols", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--output-dir", default="")
    ap.add_argument("--audit-dir", default="")
    ap.add_argument("--auction-gap-ms", nargs=2, type=int, metavar=("START", "END"))
    ap.add_argument(
        "--shared-tdx-clock",
        action="store_true",
        help="Experimental same-day TDX v2 clock, requires --output-dir",
    )
    ap.add_argument(
        "--wind-clock-root",
        type=Path,
        help="Full Wind timestamps for static sampling with shared TDX v2 clocks. "
        "Requires a separate --output-dir.",
    )
    ap.add_argument(
        "--tdx-static-clock",
        action="store_true",
        help="Infer static slots from TDX v2 only, using all peers. "
        "Requires a separate --output-dir and enables --shared-tdx-clock.",
    )
    ap.add_argument(
        "--tdx-static-weights",
        action="store_true",
        help="Try weighted TDX static sampling. Implies --tdx-static-clock "
        "and requires a separate --output-dir.",
    )
    ap.add_argument(
        "--tdx-prior-days",
        nargs="+",
        default=(),
        metavar="YYYYMMDD",
        help="Earlier TDX sessions in ascending order for --tdx-static-clock",
    )
    args = ap.parse_args()
    root = Path(args.data_dir) if args.data_dir else None
    raw_root = Path(args.raw_root) if args.raw_root else None
    out_dir = Path(args.output_dir) if args.output_dir else None
    static_clock = args.tdx_static_clock or args.tdx_static_weights
    if (args.wind_clock_root is not None or static_clock) and args.audit_dir:
        _check_shadow(Path(args.audit_dir))
    syms = (
        [s.strip() for s in args.symbols.split(",") if s.strip()]
        if args.symbols
        else None
    )
    rep = build_l2_daily(
        args.date,
        root=root,
        raw_root=raw_root,
        symbols=syms,
        output_dir=out_dir,
        workers=args.workers,
        limit=args.limit,
        shared_tdx_clock=args.shared_tdx_clock,
        wind_clock_root=args.wind_clock_root,
        tdx_static_clock=args.tdx_static_clock,
        tdx_static_weights=args.tdx_static_weights,
        tdx_prior_days=tuple(args.tdx_prior_days),
        auction_gap_ms=tuple(args.auction_gap_ms) if args.auction_gap_ms else None,
    )
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    if args.audit_dir:
        ad = Path(args.audit_dir)
        ad.mkdir(parents=True, exist_ok=True)
        (ad / f"l2_dt={rep['date']}.json").write_text(
            json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
