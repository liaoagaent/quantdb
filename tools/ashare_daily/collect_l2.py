#!/usr/bin/env python3
"""Standalone A-share L2 raw collector wrapper (calls Rust ashare-collector).

Examples:
  # smoke (explicit codes)
  python tools/ashare_daily/collect_l2.py --date 20261221 \
      --codes 600519.SH,000001.SZ --out-root data/ashare_l2_raw --workers 2

  # full-market: use today's L1 list, falling back to available daily bars
  python tools/ashare_daily/collect_l2.py --date 20261221 --workers 8

Notes:
  - output staging: <out-root>/dt=YYYYMMDD/{tck,img}/<symbol>.bin.gz + manifest.jsonl/summary.json
  - Rust binary must be built first:
      cd tools/ashare_collector && cargo build --release
    or point ASHARE_COLLECTOR_BIN to the binary.
  - collector uses eltdx hishf historical channel (needs credentials dir, default D:\\l2capture
    or env ELTDX_L2_CREDENTIALS). It does not need the TDX desktop client running.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_ROOT = REPO_ROOT / "data" / "ashare_l2_raw"
DEFAULT_BIN = REPO_ROOT / "tools" / "ashare_collector" / "target" / "release" / "ashare-collector.exe"
DEFAULT_BIN_POSIX = REPO_ROOT / "tools" / "ashare_collector" / "target" / "release" / "ashare-collector"


def find_collector_bin() -> Path:
    env = os.getenv("ASHARE_COLLECTOR_BIN", "").strip()
    candidates = [Path(env)] if env else []
    candidates += [DEFAULT_BIN, DEFAULT_BIN_POSIX]
    for p in candidates:
        if p.is_file():
            return p
    raise SystemExit(
        "ashare-collector binary not found. Build it first:\n"
        "  cd tools/ashare_collector && cargo build --release\n"
        "or set ASHARE_COLLECTOR_BIN"
    )


def build_universe_from_lake(data_dir: Path, target_date: str) -> list[str]:
    """Use the exact L1 universe when available, including new listings.

    Otherwise use daily_forward or, if absent, daily_unadjusted.
    """
    target = int(target_date)
    l1 = data_dir / "6_ml_datasets/l1_factors" / f"dt={target_date}" / "data.parquet"
    if l1.is_file():
        symbols = pd.read_parquet(l1, columns=["symbol"]).symbol
        if symbols.empty or symbols.isna().any() or not symbols.is_unique:
            raise ValueError(f"{target_date}: invalid L1 collection universe")
        return sorted(symbols.astype(str))
    for sub in ("daily_forward", "daily_unadjusted"):
        root = data_dir / "1_kline_data" / sub
        if not root.is_dir():
            continue
        candidates = []
        for p in root.glob("dt=*"):
            dt = p.name[3:]
            if len(dt) == 8 and dt.isdigit() and int(dt) <= target:
                candidates.append((dt, p / "data.parquet"))
        for dt, pq in sorted(candidates, reverse=True):
            if not pq.is_file():
                continue
            cols = ["symbol"]
            try:
                df = pd.read_parquet(pq, columns=cols)
            except Exception:
                continue
            syms = sorted({str(s).strip().upper() for s in df["symbol"].dropna().tolist() if str(s).strip()})
            if syms:
                print(f"[universe] {sub} dt={dt} symbols={len(syms)} (target={target_date})", file=sys.stderr)
                return syms
    raise SystemExit(f"failed to build universe from {data_dir}/1_kline_data (target={target_date})")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Collect A-share L2 raw data via Rust collector")
    ap.add_argument("--date", required=True, help="交易日 YYYYMMDD 或 YYYY-MM-DD")
    ap.add_argument("--codes", default="", help="逗号分隔代码（可选）")
    ap.add_argument("--codes-file", default="", help="代码文件（每行一个，可选）")
    ap.add_argument("--data-dir", default=str(REPO_ROOT / "data" / "quantdb"), help="官方数据湖目录（用于生成股票池）")
    ap.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT), help="输出根目录")
    ap.add_argument("--kinds", default="tck,img")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--credentials", default="", help="eltdx L2 凭证目录（默认 env 或 D:\\l2capture）")
    ap.add_argument("--hosts", default="", help="覆盖 hishf 服务器列表（逗号分隔 ip:port）")
    ap.add_argument("--timeout-ms", type=int, default=15000)
    ap.add_argument("--delay-ms", type=int, default=0)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--progress-every", type=int, default=100)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    date = "".join(ch for ch in args.date if ch.isdigit())
    if len(date) != 8:
        raise SystemExit(f"invalid --date {args.date!r}")

    collector = find_collector_bin()
    cmd = [
        str(collector), "l2",
        "--date", date,
        "--out-root", args.out_root,
        "--kinds", args.kinds,
        "--workers", str(args.workers),
        "--timeout-ms", str(args.timeout_ms),
        "--delay-ms", str(args.delay_ms),
        "--retries", str(args.retries),
        "--progress-every", str(args.progress_every),
    ]
    if args.credentials:
        cmd += ["--credentials", args.credentials]
    if args.hosts:
        cmd += ["--hosts", args.hosts]
    if args.limit:
        cmd += ["--limit", str(args.limit)]
    if args.force:
        cmd += ["--force"]

    tmp_codes: Path | None = None
    try:
        if args.codes.strip():
            cmd += ["--codes", args.codes.strip()]
        elif args.codes_file:
            cmd += ["--codes-file", args.codes_file]
        else:
            syms = build_universe_from_lake(Path(args.data_dir), date)
            fd, tmp_path = tempfile.mkstemp(prefix=f"ashare_universe_{date}_", suffix=".txt")
            os.close(fd)
            tmp_codes = Path(tmp_path)
            tmp_codes.write_text("\n".join(syms) + "\n", encoding="utf-8")
            cmd += ["--codes-file", str(tmp_codes)]
        print("[collect_l2] run:", " ".join(cmd), file=sys.stderr)
        return subprocess.call(cmd)
    finally:
        if tmp_codes is not None:
            tmp_codes.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
