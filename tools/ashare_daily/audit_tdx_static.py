"""Paired TDX-only replay. Score both views after computing all selected stocks."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ashare_daily import l2, tdx_clock, tdx_only, tdx_static
from ashare_daily.common import data_dir, partition_path
from ashare_daily.l2_ref.moments import POWER_RUNTIME


def _digest(t):
    return hashlib.sha256(
        np.rint(t.to_numpy() * 1000).astype("<i8").tobytes()
    ).hexdigest()


def compute(task):
    return _compute_pair(task, None)


def _compute_weighted(task):
    return _compute_pair(task[:-1], task[-1])


def _compute_pair(task, baseline):
    raw, day, symbol, evidence, proposal = task
    tape, img = tdx_only.load_active(raw, day, symbol, require_v2=True)
    frame, deals, orders, _, _ = tdx_clock.factor_frames(tape, img, symbol, evidence)
    original = frame
    if baseline is not None:
        original, _ = tdx_static.apply(frame, deals, orders, symbol, baseline)
    view, info = tdx_static.apply(frame, deals, orders, symbol, proposal)

    def factors(snap):
        return l2.compute_frames(
            snap.drop(columns="_row_source"), deals, orders, symbol
        )

    before = factors(original)
    after = before if original is view else factors(view)
    changes = set(original.seconds) ^ set(view.seconds)
    if baseline is not None:
        info["added"] = len(set(view.seconds) - set(original.seconds))
        info["removed"] = len(set(original.seconds) - set(view.seconds))
    info.update(
        symbol=symbol,
        base_sha256=_digest(original.seconds),
        final_sha256=_digest(view.seconds),
        edits=",".join(f"{key}@{at}" for at, _, key in proposal.slots if at in changes)
        if proposal
        else "",
    )
    return info, before, after


def _bad(values, ref):
    differing = values.isna().ne(ref.isna()) | (
        values.ne(ref).fillna(False) & ref.notna()
    )
    a, b = values.astype(float), ref.astype(float)
    return differing | (a.eq(0) & b.eq(0) & (np.signbit(a) != np.signbit(b)))


def score(root, day, active, results):
    from audit_l1_l2 import _read_reference, compare

    path = partition_path(root, "6_ml_datasets/l1_l2_factors", day)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    reference = _read_reference(path)
    if (
        not reference.date.eq(pd.Timestamp(day)).fillna(False).all()
        or not reference.symbol.is_unique
        or set(reference.symbol) != set(active)
        or len(active) != len(reference)
        or hashlib.sha256(path.read_bytes()).hexdigest() != digest
    ):
        raise ValueError(f"{day}: inconsistent reference keys or changed reference")
    meta = pd.DataFrame(
        [info for info, _, _ in results],
        columns=[
            "symbol",
            "base_sha256",
            "final_sha256",
            "edits",
            "added",
            "removed",
            "reported_removed",
        ],
    ).set_index("symbol")
    ref = reference.set_index("symbol").loc[meta.index, l2.L2_COLUMNS]
    if len(set(ref.columns)) != 211 or not meta.index.is_unique:
        raise ValueError("Invalid replay schema")
    fields = pd.DataFrame(index=ref.columns)
    comparisons = []
    for name, k in (("before", 1), ("after", 2)):
        if results:
            values = pd.DataFrame([row[k] for row in results], index=meta.index)[
                l2.L2_COLUMNS
            ]
            l2.align_count_types(values)
        else:
            values = ref.iloc[:0].copy()
        stats = compare(values, ref)
        for key in ("one_sided_null", "signed_zero_diff", "dtype_diff"):
            fields[name + "_" + key] = stats[key]
        comparisons.append(_bad(values, ref))
    base, new = comparisons
    for name, mask in [
        ("before", base),
        ("after", new),
        ("fixed", base & ~new),
        ("introduced", ~base & new),
    ]:
        fields[name] = mask.sum(axis=0)
        meta[name] = mask.sum(axis=1)
    summary = {
        "day": day,
        "reference_sha256": digest,
        "power_runtime": POWER_RUNTIME,
        "stocks": len(active),
        "evaluated": len(meta),
        "changed_symbols": int(meta.base_sha256.ne(meta.final_sha256).sum()),
    }
    summary.update({k: int(fields[k].sum()) for k in fields})
    summary.update(
        {k: int(meta[k].sum()) for k in ("added", "removed", "reported_removed")}
    )
    return summary, fields, meta


def replay(raw, history, day, workers, full, *, weighted=False):
    active = history[-1].symbol.tolist()
    proposals, plan = tdx_static.infer(history)
    paired = proposals
    if weighted:
        baseline = proposals
        proposals, plan = tdx_static.infer(history, weighted=True)
        paired = {
            s
            for s in baseline.keys() | proposals.keys()
            if baseline.get(s) != proposals.get(s)
        }
        plan["paired_candidates"] = len(paired)
        plan["baseline"] = "tdx_static_clock"
    selected = active if full else sorted(paired)
    evidence = tdx_clock.session_clocks(raw, day, active) if selected else {}
    tasks = [(raw, day, s, evidence.get(s), proposals.get(s)) for s in selected]
    if weighted:
        tasks = [(*task, baseline.get(task[2])) for task in tasks]
    results = []
    if tasks:
        with ProcessPoolExecutor(workers) as pool:
            for result in pool.map(
                _compute_weighted if weighted else compute, tasks, chunksize=3
            ):
                results.append(result)
                if len(results) % 500 == 0:
                    print(day, len(results), "/", len(tasks), flush=True)
    if [row[0]["symbol"] for row in results] != selected:
        raise ValueError("Incomplete paired replay")
    return plan, results


def report(root, out, history, day, plan, results, full):
    summary, fields, meta = score(root, day, history[-1].symbol.tolist(), results)
    summary.update(plan=plan, scope="full" if full else "candidates")
    if full:
        if set(meta.index) != set(history[-1].symbol):
            raise ValueError("A full replay requires every active stock")
        clocks = "".join(
            f"{symbol}\t{digest}\n"
            for symbol, digest in meta.sort_index().final_sha256.items()
        )
        summary.update(
            columns=len(fields),
            cells=len(fields) * len(meta),
            exact=int((fields.after.eq(0) & fields.after_dtype_diff.eq(0)).sum()),
            clock_sha256=hashlib.sha256(clocks.encode("utf-8")).hexdigest(),
        )
    fields.to_csv(out / f"fields_{day}.tsv", sep="\t", index_label="field")
    meta.to_csv(out / f"symbols_{day}.tsv", sep="\t")
    (out / f"summary_{day}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(summary, flush=True)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-root", type=Path, required=True)
    p.add_argument("--days", nargs="+", required=True)
    p.add_argument(
        "--tdx-prior-days",
        nargs="+",
        default=[],
        help="Earlier TDX sessions used only for timing, without reference scoring",
    )
    p.add_argument("--data-dir", type=Path, default=data_dir())
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument(
        "--tdx-static-weights",
        action="store_true",
        help="Test static sampling weights, including zero-weight verified repeats",
    )
    p.add_argument(
        "--full",
        action="store_true",
        help="Recompute every stock, including unchanged ones",
    )
    args = p.parse_args()
    sessions = [*args.tdx_prior_days, *args.days]
    if args.workers < 1 or sessions != sorted(set(sessions)):
        p.error("Expected unique increasing sessions and positive workers")
    for day in sessions:
        try:
            if len(day) != 8 or not day.isdigit():
                raise ValueError
            datetime.strptime(day, "%Y%m%d")
        except ValueError:
            p.error(f"Expected a valid YYYYMMDD session, got {day}")
    args.output.mkdir(parents=True, exist_ok=True)
    history = [
        tdx_static.read_session(args.raw_root, day, args.workers)
        for day in args.tdx_prior_days
    ]
    failed = False
    for day in args.days:
        history.append(tdx_static.read_session(args.raw_root, day, args.workers))
        plan, results = replay(
            args.raw_root,
            history,
            day,
            args.workers,
            args.full,
            weighted=args.tdx_static_weights,
        )
        stats = report(
            args.data_dir, args.output, history, day, plan, results, args.full
        )
        failed |= bool(stats["introduced"] or stats["after_dtype_diff"])
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
