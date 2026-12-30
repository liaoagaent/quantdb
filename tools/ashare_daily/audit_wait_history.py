"""Historical 09:27 trial on verified Shanghai TDX packets.

Compare the same stocks over three sessions. Historical packet counts may
reflect a shift in phase composition rather than a missing snapshot. This
diagnostic only tests copies of the frames. No external data enter selection.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import audit_midday_1253 as lunch
import audit_midday_edges as edges
import audit_wait_stability as wait
from ashare_daily import tdx_clock
from ashare_daily.common import data_dir
from ashare_daily.tdx_wait import VOTES as VOTES
from ashare_daily.tdx_wait import historical_interval as interval
from ashare_daily.tdx_wait import historical_windows, paired
from audit_auction_sample import read_wait
from audit_midday_window import write_results


def windows(frame):
    return historical_windows(frame, find_peak=wait.peak)


def select(clocks, common, span, previous, midday):
    """Reserve prior trials, including native controls and restored slots."""
    selected = []
    counts = {"prior_wait": 0, "prior_1253": 0, "reserved_edge": 0}
    for c in clocks:
        # Both the original and historical 12:55 window trials are SZ only.
        if c.step != 30 or c.symbol not in common or not span[0] <= c.mark_ms < span[1]:
            continue
        if previous[0] <= c.mark_ms < previous[1]:
            counts["prior_wait"] += 1
        elif lunch.candidate(c, midday) is not None:
            counts["prior_1253"] += 1
        else:
            mark, _ = edges._position(c)
            # Reserve both possible edge bands even if no edge trial fired.
            if 0 <= mark < 1000 or 15000 <= mark < 16000:
                counts["reserved_edge"] += 1
            else:
                selected.append(c)
    return selected, counts


def plan(a, sample, table):
    jobs = []
    previous = wait.windows(sample)
    for day, rows in table.groupby("day"):
        span = interval(rows)
        if span[0] >= span[1]:
            continue
        clocks, meta = lunch._manifest(a.inputs_dir, day)
        i = a.days.index(day)
        common = set(paired(sample, a.days[i - 2 : i + 1]).symbol)
        prior = wait.interval(previous[previous.day == day])
        midday = None
        if span[0] < lunch.LAST + lunch.WIDTH and span[1] > lunch.FIRST:
            observed = lunch.scan(a.raw_root, a.inputs_dir, [day], a.workers)
            midday = lunch.bounds(observed, 53)
        picks, counts = select(clocks, common, span, prior, midday)
        for key, count in dict(candidates=len(picks), **counts).items():
            if key not in table:
                table[key] = 0
            table.loc[rows.index, key] = count
        phases = {c.phase for c in picks}
        peers = [c.symbol for c in clocks if c.step == 30 and c.phase in phases]
        evidence = tdx_clock.session_clocks(a.raw_root, day, peers) if peers else {}
        for c in picks:
            r = meta.loc[c.symbol]
            hashes = r.img_sha256, r.tck_sha256, r.clock_sha256
            jobs.append((a.raw_root, c, hashes, evidence.get(c.symbol)))
    return jobs


def replay(a, sample, table):
    jobs = plan(a, sample, table)
    print("Historical paired replays", len(jobs), flush=True)
    with ProcessPoolExecutor(a.workers) as pool:
        results = list(pool.map(wait.evaluate, jobs, chunksize=2))
    # No timing or reference comparisons before both factor vectors exist.
    for (_, c, _, _), (info, _, _) in zip(jobs, results, strict=True):
        info["historical_trial"] = True
        if a.wind_root:
            observed = read_wait(a.wind_root / c.day / c.day, c.day, c.symbol)
            info["wind_count_match"] = len(observed) == len(c.grid) - 1
            info["wind_clock_match"] = observed == tuple(
                t for t in c.grid if t != c.slot
            )
    write_results(a.days, results, table, a.data_dir, a.output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-root", type=Path, required=True)
    p.add_argument("--inputs-dir", type=Path, required=True)
    p.add_argument("--days", nargs="+", required=True)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--data-dir", type=Path, default=data_dir())
    p.add_argument("--wind-root", type=Path, help="Check wait times after replay only")
    p.add_argument("--replay", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.workers < 1 or len(a.days) < 3 or a.days != sorted(set(a.days)):
        p.error("Expected positive workers and three or more chronological sessions")
    sample = wait.scan(a.raw_root, a.inputs_dir, a.days, a.workers)
    print("Verified Shanghai stock-days", len(sample), flush=True)
    table = windows(sample)
    if a.replay:
        replay(a, sample, table)
    else:
        a.output.mkdir(parents=True, exist_ok=True)
        table.to_csv(a.output / "windows.tsv", sep="\t", index=False)
    print(table.groupby("day").first().to_string())


if __name__ == "__main__":
    main()
