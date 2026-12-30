"""Check how well raw continuous-session events determine an idle-slot phase.

The Wind timestamp is read only after the TDX event boundaries and cadence
are frozen. This audit never changes timestamps, quotes, or factors.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ashare_daily import book_replay as br
from ashare_daily import l2, l2_io
from audit_auction_sample import load_clocks
from audit_idle_sample import LUNCH, read_idle
from audit_tdx_only import _digest


def event_totals(tape):
    """Rebuild executed volume and outstanding bid/ask shares after each event."""
    new = tape.rec_type.to_numpy() == 0
    side = tape.exec_type_or_side.to_numpy()
    valid = side != 80
    traded = ~new & valid & (side != 67)
    prices = np.rint(tape.price.to_numpy() * 10000).astype(np.int64)
    size = tape.volume_shares.to_numpy(dtype=np.int64)
    states = np.zeros((len(tape) + 1, 3), dtype=np.int64)
    states[1:, 0] = np.where(traded, size, 0)
    for j, bid in enumerate((True, False), 1):
        rows, _, delta = br._events(tape, bid, new, valid, prices, size)
        states[rows + 1, j] = delta
    return states.cumsum(axis=0)


def resolution(times, states, marks, target, offset):
    """Compute the half-open interval supporting the same event cut at every mark."""
    if len(marks) < 100 or (np.diff(times) < 0).any() or (np.diff(marks) < 0).any():
        raise ValueError("Insufficient marks or unordered time series")
    if states.shape != (len(times) + 1, 3) or target.shape != (len(marks), 3):
        raise ValueError("Expected three book totals")

    def index(ms):
        return np.searchsorted(times, marks + ms, side="right")

    def errors(ms):
        return int(np.count_nonzero((states[index(ms)] != target).any(axis=1)))

    result = {"marks": len(marks), "offset_errors": errors(offset)}
    bounds = br._sz_clock_interval(times, marks, target, states, offset)
    if bounds is None:
        return dict(**result, status="unresolved")
    lo, hi = bounds
    # Event counts are monotone, so equal endpoint indices certify every
    # integer offset in the interval, not just a sample of the offsets.
    if not np.array_equal(index(lo), index(hi - 1)) or errors(lo):
        raise ValueError("Invalid event-cut interval")
    return dict(
        **result,
        status="matched",
        first_ms=lo,
        last_ms=hi - 1,
        before_errors=errors(lo - 1),
        after_errors=errors(hi),
    )


def raw_record(root, clock, hashes):
    symbol = clock.symbol
    day = clock.day
    folder = root / f"dt={day}"

    def read(kind, reader):
        p = folder / kind / f"{symbol}.bin.gz"
        if _digest(p) != hashes[kind + "_sha256"]:
            raise ValueError(f"TDX raw file changed for {symbol} on {day}")
        h, x = reader(p)
        if (
            h["kind"] != kind
            or h["symbol"] != symbol
            or str(h["date"]) != day
            or (kind == "img" and h["version"] != 2)
        ):
            raise ValueError("Inconsistent TDX headers")
        return x

    img = read("img", l2_io.read_colbin)
    tape = read("tck", l2_io.read_tck)
    if tape.empty or tape.channel.nunique() != 1:
        raise ValueError("Expected a unique Shenzhen channel")
    times = np.rint(l2._time_sec(tape.time_ms.to_numpy()) * 1000).astype(np.int64)
    raw = np.rint(l2._time_sec(img["time_ms"]) * 1000).astype(np.int64)
    ok = ((raw >= 34200000) & (raw < 41400000)) | ((raw >= 46800000) & (raw < 53820000))
    ok &= np.all(img["totals_valid"][:, 1:].astype(bool), axis=1)
    target = np.stack([img[k][ok] for k in br._TOTALS], axis=1)
    stats = resolution(times, event_totals(tape), raw[ok], target, clock.offset_ms)
    ticks = np.arange(45360, 46560, 60) * 1000
    cadence = np.bincount(
        (
            (raw[(raw >= ticks[0]) & (raw < ticks[-1] + 60000)] - ticks[0]) // 60000
        ).astype(int),
        minlength=len(ticks),
    )
    return dict(
        day=day,
        symbol=symbol,
        channel=int(tape.channel.iloc[0]),
        offset_ms=clock.offset_ms,
        sub_10ms_events=int(np.count_nonzero(times % 10)),
        lunch_events=int(((times > 41403000) & (times < 46800000)).sum()),
        native_1253=int((raw == LUNCH[0] * 1000).sum()),
        cadence=",".join(map(str, cadence)),
        **stats,
    )


def audit(root, inventory, wind, day, offset):
    path = inventory / f"inputs_{day}.tsv"
    clocks = [
        c
        for c in load_clocks(path, day)
        if c.step == 60 and c.phase == 0 and c.offset_ms == offset
    ]
    if not clocks:
        raise ValueError("No matching Shenzhen clocks")
    checks = pd.read_csv(
        path,
        sep="\t",
        usecols=["symbol", "tck_sha256", "img_sha256"],
        index_col="symbol",
    )
    records = [raw_record(root, c, checks.loc[c.symbol]) for c in clocks]
    for r in records:
        stamps = read_idle(wind / day / day, day, r["symbol"])
        r["wind_1253"] = int(LUNCH[0] in stamps)
    return pd.DataFrame(records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--days", nargs="+", required=True)
    p.add_argument("--raw-root", type=Path, required=True)
    p.add_argument("--inputs-dir", type=Path, required=True)
    p.add_argument("--wind-root", type=Path, required=True)
    p.add_argument("--offset-ms", type=int, required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    if (
        not 0 <= args.offset_ms < 3000
        or args.report.suffix != ".tsv"
        or len(set(args.days)) != len(args.days)
        or any(len(d) != 8 or not d.isdigit() for d in args.days)
    ):
        p.error("Expected dates, a millisecond offset and TSV report")
    rows = []
    for d in args.days:
        f = audit(args.raw_root, args.inputs_dir, args.wind_root, d, args.offset_ms)
        print(
            d,
            len(f),
            int(f.marks.sum()),
            int(f.offset_errors.sum()),
            int(f.wind_1253.sum()),
            flush=True,
        )
        rows.append(f)
    result = pd.concat(rows, ignore_index=True)
    for col in ("first_ms", "last_ms", "before_errors", "after_errors"):
        if col in result:
            result[col] = result[col].astype("Int64")
    result.to_csv(args.report, sep="\t", index=False)
    return int(result.status.ne("matched").any())


if __name__ == "__main__":
    raise SystemExit(main())
