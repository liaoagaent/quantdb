"""Holdout for two Shanghai post-close timing hypotheses.

Fit neither an order nor a time to Wind or the factor table. All changes affect
only an experimental copy. Evaluate counterexamples beyond the factor window.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from ashare_daily import l2, l2_io, tdx_clock, tdx_only
from ashare_daily.common import data_dir, partition_path
from audit_auction_effect import score
from audit_auction_sample import load_clocks
from audit_l1_l2 import _read_reference
from audit_tdx_only import _digest
from backend.shared.stock_utils import StockCodeUtil


def candidates(phase, group):
    """Return absent beats only. An actual tick on either second vetoes a move."""
    if len(group) < 3 or not 3 <= phase <= 28:
        return {}
    offsets = [ms for ms, _ in group.values()]
    if max(offsets) - min(offsets) > 20:
        return {}
    first = 54000 + phase
    ticks = [ts for ms, ts in group.values()]

    def count(at):
        return sum(at in t for t in ticks)

    if count(first + 1) or count(first) < 2:
        return {}
    results = {}
    for at in (first + 30, first + 60):
        if count(at) or count(at + 1):
            continue
        if (
            count(first) == len(ticks)
            and count(at - 30) >= 2
            and not count(at - 29)
            and not count(at + 31)
            and count(at + 30) == len(ticks)
        ):
            results[at] = "surrounding"
        elif at == first + 60 and count(at + 31) and not count(at + 30):
            # Include a negative control with the same first and fourth beats.
            eligible = any(
                first in t
                and at + 31 in t
                and np.any((t > 54060) & (t < at) & (t % 1 != 0))
                for t in ticks
            )
            results[at] = "fractional" if eligible else "no_fraction_control"
    return results


def later_checks(phase, group):
    """First, third and fourth beats slide together. Hide the third during selection."""
    if len(group) < 3 or not 3 <= phase <= 28:
        return
    offsets = [ms for ms, _ in group.values()]
    if max(offsets) - min(offsets) > 20:
        return
    ticks = [t for _, t in group.values()]
    union = np.unique(np.concatenate(ticks))
    for fourth in union[(union > 54120) & (union % 30 == phase + 1)]:
        if fourth - 1 in union:
            continue
        at = int(fourth - 31)
        first = at - 60
        if first + 1 in union or sum(first in t for t in ticks) < 2:
            continue
        if any(
            first in t
            and fourth in t
            and np.any((t > at - phase) & (t < at) & (t % 1 != 0))
            for t in ticks
        ):
            yield {"nominal": at, "on_time": at in union, "late": at + 1 in union}


def move(frame, at):
    """No retiming of real messages, prints, or a non-static book."""
    if not frame.seconds.is_monotonic_increasing or not frame.seconds.is_unique:
        raise ValueError("Unordered or duplicate ticks")
    i = frame.seconds.searchsorted(at)
    if not 0 < i < len(frame) or frame.seconds.iloc[i] != at:
        raise ValueError("No matching heartbeat")
    rows = frame.iloc[i - 1 : i + 1]
    if (
        frame._row_source.iloc[i] != "clock"
        or frame.volume.iloc[i] != 0
        or ("amount" in frame and frame.amount.iloc[i] != 0)
        or (i + 1 < len(frame) and frame.seconds.iloc[i + 1] <= at + 1)
    ):
        raise ValueError("Ineligible beat or collision")
    state = rows.drop(
        columns=["seconds", "_row_source", "amount", "volume"], errors="ignore"
    )
    if state.empty or not state.iloc[0].equals(state.iloc[1]):
        raise ValueError("Book changed")
    out = frame.copy()
    out.iloc[i, out.columns.get_loc("seconds")] = at + 1
    return out


def groups_for(root, inventory, day):
    path = inventory / f"inputs_{day}.tsv"
    stamps = load_clocks(path, day)
    active, _ = tdx_only.inventory(root, day, require_v2=True)
    if set(active) != {c.symbol for c in stamps}:
        raise ValueError("Clock inventory and raw universe differ")
    clocks = {c.symbol: c for c in stamps if c.delayed}
    digests = pd.read_csv(
        path, sep="\t", usecols=["symbol", "tck_sha256", "img_sha256"]
    ).set_index("symbol")
    result = defaultdict(dict)
    for symbol, clock in clocks.items():
        folder = root / f"dt={day}"
        for kind in ("tck", "img"):
            p = folder / kind / f"{symbol}.bin.gz"
            if _digest(p) != digests.at[symbol, kind + "_sha256"]:
                raise ValueError(f"Raw file changed: {p}")
        _, cols = l2_io.read_img_arrays(folder / "img" / f"{symbol}.bin.gz")
        sec = l2._time_sec(cols["time_ms"])
        edge = tdx_clock._edge_group(root, day, symbol, sec, cols)
        if edge is None or edge[0] != (clock.phase, clock.offset_ms, True):
            raise ValueError("Input inventory disagrees with raw clock")
        _, times, channel, _ = edge
        if channel is not None:
            result[channel, clock.phase][symbol] = (clock.offset_ms, times)
    return clocks, result


def trading_marks(times, phase):
    """Compare whole-second publications in unambiguous three-second slots."""
    t = np.unique(times)
    t = t[(((t >= 33300) & (t <= 41403)) | ((t >= 46800) & (t < 54000))) & (t % 1 == 0)]
    slots = t - (t - phase) % 3
    keys, first, counts = np.unique(slots, return_index=True, return_counts=True)
    valid = counts == 1
    return dict(zip(keys[valid], t[first[valid]], strict=True))


def cross_checks(root, controls, day, meta):
    """Measure matching channel/phase controls after prediction. Never cast votes."""
    folder = controls / f"dt={day}"
    for file in sorted((folder / "tck").glob("*.bin.gz")):
        symbol = file.name.removesuffix(".bin.gz")
        if StockCodeUtil.exchange(symbol) != "SH":
            continue
        img = folder / "img" / file.name
        header, cols = l2_io.read_img_arrays(img)
        _, tape = l2_io.read_tck(file)
        if header["version"] != 2 or tape.empty:
            raise ValueError("Expected v2 IMG and nonempty control tape")
        channels = tape.loc[tape.time_ms <= 150000000, "channel"].unique()
        times = np.unique(l2._time_sec(cols["time_ms"]))
        early = times[times < 33300]
        if len(channels) != 1 or not len(early) or early[-1] % 1:
            continue
        phase = int(early[-1] % 30)
        matches = meta[meta.channel.eq(channels[0]) & meta.phase.eq(phase)]
        marks = trading_marks(times, phase)
        for stock, r in matches.iterrows():
            if symbol == stock:
                continue
            _, a = l2_io.read_img_arrays(root / f"dt={day}/img/{stock}.bin.gz")
            native = trading_marks(l2._time_sec(a["time_ms"]), phase)
            common = marks.keys() & native.keys()
            yield {
                "day": day,
                "symbol": stock,
                "control": symbol,
                "channel": r.channel,
                "phase": phase,
                "nominal": r.nominal,
                "shared": len(common),
                "conflicts": sum(marks[k] != native[k] for k in common),
                "on_time": r.nominal in times,
                "late": r.nominal + 1 in times,
                "tck_sha256": _digest(file),
                "img_sha256": _digest(img),
            }


def predict(root, inventory, day):
    clocks, groups = groups_for(root, inventory, day)
    checks = []
    selected = {}
    for (channel, phase), group in groups.items():
        for probe in later_checks(phase, group):
            checks.append({"day": day, "channel": channel, "phase": phase, **probe})
        for at, rule in candidates(phase, group).items():
            for symbol in group:
                if symbol in selected:
                    raise ValueError("Multiple hypotheses on one symbol")
                selected[symbol] = (channel, phase, at, rule)
    print(day, len(clocks), "delayed", len(selected), "paired", flush=True)
    if not selected:
        return None, checks
    # All delayed SH names vote. If a mixed continuous signature applies, a
    # wider universe would be needed for the separate intraday consensus.
    votes = tdx_clock.session_clocks(root, day, clocks)
    before, after, meta = {}, {}, {}
    for symbol, (channel, phase, at, rule) in selected.items():
        tck, img = tdx_only.load_active(root, day, symbol, require_v2=True)
        if tdx_clock._signature(l2._time_sec(img.time_ms.to_numpy())) is not None:
            raise ValueError("Mixed continuous clock. Need full-session replay")
        snap, deal, order, _, _ = tdx_clock.factor_frames(
            tck, img, symbol, votes.get(symbol)
        )
        trial = move(snap, at)

        before[symbol] = l2.compute_frames(
            snap.drop(columns="_row_source"), deal, order, symbol
        )
        after[symbol] = l2.compute_frames(
            trial.drop(columns="_row_source"), deal, order, symbol
        )
        meta[symbol] = {
            "anchor": False,
            "day": day,
            "channel": channel,
            "phase": phase,
            "nominal": at,
            "rule": rule,
        }
    return (before, after, pd.DataFrame.from_dict(meta, orient="index")), checks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=data_dir())
    p.add_argument("--raw-root", type=Path, required=True)
    p.add_argument("--inputs-dir", type=Path, required=True)
    p.add_argument("--wind-root", type=Path, required=True)
    p.add_argument("--controls-root", type=Path, help="Optional independent v2 TCK/IMG")
    p.add_argument("--days", nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if len(set(args.days)) != len(args.days):
        p.error("Duplicate day")
    trials = {day: predict(args.raw_root, args.inputs_dir, day) for day in args.days}
    symbols, fields, checks, controls = [], [], [], []
    # Only after every proposed timestamp and all factor values are frozen.
    for day, (pair, extra) in trials.items():
        checks.extend(extra)
        if pair is None:
            continue
        before, after, meta = pair
        if args.controls_root:
            controls.extend(cross_checks(args.raw_root, args.controls_root, day, meta))
        folder = args.wind_root / day
        if (folder / day).is_dir():
            folder = folder / day
        for s, at in meta.nominal.items():
            raw = pd.read_csv(
                folder / s / "行情.csv", encoding="gbk", usecols=[0, 2, 3], dtype=str
            )
            if not raw.iloc[:, 0].eq(s).all() or not raw.iloc[:, 1].eq(day).all():
                raise ValueError("Wrong comparison input")
            secs = l2._time_sec(raw.iloc[:, 2].to_numpy(dtype=np.int64))
            if not len(secs) or (np.diff(secs) <= 0).any():
                raise ValueError("Unordered or empty comparison input")
            meta.loc[s, "wind_nominal"] = at in secs
            meta.loc[s, "wind_late"] = at + 1 in secs
        target = _read_reference(
            partition_path(args.data_dir, "6_ml_datasets/l1_l2_factors", day)
        ).set_index("symbol")
        if not target.date.eq(pd.Timestamp(day)).all() or not target.index.is_unique:
            raise ValueError("Unexpected factor reference")
        for rule, rows in meta.groupby("rule"):
            a, b = score(
                {s: before[s] for s in rows.index},
                {s: after[s] for s in rows.index},
                target,
                rows,
            )
            symbols.append(a.drop(columns="anchor"))
            fields.append(
                b[~b.anchor].drop(columns="anchor").assign(day=day, rule=rule)
            )
    if not symbols:
        p.error("No qualifying clock gaps")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if args.controls_root:
        if not controls:
            p.error("No matching independent controls")
        pd.DataFrame(controls).to_csv(out / "controls.tsv", index=False, sep="\t")
    pd.concat(symbols).to_csv(out / "symbols.tsv", index_label="symbol", sep="\t")
    pd.concat(fields).to_csv(out / "fields.tsv", index_label="field", sep="\t")
    pd.DataFrame(
        checks, columns=["day", "channel", "phase", "nominal", "on_time", "late"]
    ).to_csv(out / "holdout.tsv", index=False, sep="\t")
    print(
        pd.concat(symbols)
        .groupby("rule")[["tdx_diff", "trial_diff", "fixed", "introduced"]]
        .sum()
    )


if __name__ == "__main__":
    main()
