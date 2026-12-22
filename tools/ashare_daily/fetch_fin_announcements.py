#!/usr/bin/env python3
"""Build an announcement-date cache (Symbol, m_timetag, m_anntime).

Primary path uses Tushare Pro ``balancesheet_vip`` (fields only, 43 quarterly
calls) with the token from ``TUSHARE_TOKEN`` / ``.env``.  Recent periods are
merged with local ``D:\\tushare-data`` statements.  ``--provider eastmoney``
uses the slower EastMoney bulk datacenter API as a fallback.

Token is never printed.  Output defaults to
``data/ashare_fin_cache/announcements.parquet``.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ashare_daily.eastmoney_fin import EastMoneyClient  # noqa: E402
from ashare_daily.fin_schema import cache_dir  # noqa: E402
from ashare_daily.tushare_fin import (  # noqa: E402
    DEFAULT_TUSHARE_DIR,
    load_tushare_announcements,
)

log = logging.getLogger("fetch_fin_announcements")
TUSHARE_API = "http://api.tushare.pro"


def _read_token() -> str:
    token = os.getenv("TUSHARE_TOKEN", "").strip()
    if token:
        return token
    env_path = REPO_ROOT / ".env"
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            if key.strip() == "TUSHARE_TOKEN":
                return value.strip().strip('"').strip("'")
    raise RuntimeError("TUSHARE_TOKEN not found in environment or .env")


def _quarter_periods(start: str, end: str) -> list[str]:
    periods: list[str] = []
    for year in range(int(start[:4]), int(end[:4]) + 1):
        for mmdd in ("0331", "0630", "0930", "1231"):
            period = f"{year}{mmdd}"
            if start <= period <= end:
                periods.append(period)
    return periods


def _fetch_tushare_period(token: str, period: str) -> pd.DataFrame:
    payload = {
        "api_name": "balancesheet_vip",
        "token": token,
        "params": {"period": period},
        "fields": "ts_code,ann_date,f_ann_date,end_date",
    }
    for attempt in range(3):
        try:
            resp = requests.post(TUSHARE_API, json=payload, timeout=60)
            data = resp.json()
            if data.get("code") == 0:
                inner = data.get("data") or {}
                frame = pd.DataFrame(
                    inner.get("items") or [], columns=inner.get("fields") or []
                )
                frame["period"] = period
                return frame
            message = str(data.get("msg") or "")
            if "每分钟" in message or "频" in message:
                time.sleep(2 + attempt)
                continue
            log.warning("%s API error: %s", period, message[:80])
            return pd.DataFrame()
        except Exception as exc:  # pragma: no cover - network
            log.warning("%s fetch failed: %s", period, exc)
            time.sleep(1)
    return pd.DataFrame()


def fetch_tushare_api_announcements(periods: list[str]) -> pd.DataFrame:
    token = _read_token()
    frames: list[pd.DataFrame] = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for frame in pool.map(
            lambda p: _fetch_tushare_period(token, p), periods
        ):
            if len(frame):
                frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=["Symbol", "m_timetag", "m_anntime"])
    raw = pd.concat(frames, ignore_index=True)
    raw["ts_code"] = raw["ts_code"].astype(str).str.upper()
    raw["end_date"] = raw["end_date"].astype(str)
    raw["ann_date"] = raw["ann_date"].fillna("").astype(str)
    raw = raw[raw["ann_date"].str.len() == 8]
    raw = raw.sort_values(["ts_code", "end_date", "ann_date"]).drop_duplicates(
        ["ts_code", "end_date"], keep="first"
    )
    return raw[["ts_code", "end_date", "ann_date"]].rename(
        columns={
            "ts_code": "Symbol",
            "end_date": "m_timetag",
            "ann_date": "m_anntime",
        }
    )


def fetch_eastmoney_announcements(periods: list[str]) -> pd.DataFrame:
    client = EastMoneyClient()
    frames = [
        client.fetch_announcements_for_period(period, statement="income")
        for period in periods
    ]
    frames = [f for f in frames if len(f)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["Symbol", "m_timetag", "m_anntime"]
    )


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=["tushare_api", "eastmoney"], default="tushare_api")
    parser.add_argument("--start", default="20160331")
    parser.add_argument("--end", default="20260930")
    parser.add_argument("--tushare-root", default=str(DEFAULT_TUSHARE_DIR))
    parser.add_argument(
        "--out", default=str(cache_dir() / "announcements.parquet")
    )
    args = parser.parse_args()
    periods = _quarter_periods(args.start, args.end)
    if args.provider == "tushare_api":
        primary = fetch_tushare_api_announcements(periods)
    else:
        primary = fetch_eastmoney_announcements(periods)
    local = load_tushare_announcements(args.tushare_root)
    merged = pd.concat([primary, local], ignore_index=True)
    merged = merged.dropna(subset=["Symbol", "m_timetag", "m_anntime"])
    merged = merged[
        (merged["m_anntime"].astype(str).str.len() == 8)
        & (merged["m_timetag"].astype(str).str.len() == 8)
    ]
    merged = merged.drop_duplicates(["Symbol", "m_timetag"], keep="first")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(out, index=False)
    log.info("wrote %s rows=%d symbols=%d", out, len(merged), merged["Symbol"].nunique())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
