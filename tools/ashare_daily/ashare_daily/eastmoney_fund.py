"""Fetch ETF/fund dividend & split events from EastMoney F10 ``FHSP`` pages.

The F10 ``FHSP_<code>.html`` page exposes two tables:

* 分红送配详情 (dividends): 年份 / 权益登记日 / 除息日 / 每10份分红 / 分红发放日
* 拆分详情 (splits): 年份 / 拆分折算日 / 拆分类型 / 拆分折算比例

We use the 除息日 as event date and the per-10-share cash amount as
``interest`` (the legacy ``etf_adjust_factors`` convention).  Responses are
cached as JSON under ``data/ashare_fin_cache/eastmoney_etf_fhsp`` so repeated
builds don't refetch every fund page.
"""

from __future__ import annotations

import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from .fin_schema import cache_dir

log = logging.getLogger(__name__)

BASE_URL = "https://fundf10.eastmoney.com/FHSP_{code}.html"
DEFAULT_CACHE_DIR = cache_dir() / "eastmoney_etf_fhsp"
_HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Referer": "https://fundf10.eastmoney.com/",
}
_DIV_TABLE_RE = re.compile(
    r"<table[^>]*class=['\"][^'\"]*cfxq[^'\"]*['\"][^>]*>(.*?)</table>",
    re.S | re.I,
)
_SPLIT_TABLE_RE = re.compile(
    r"<table[^>]*class=['\"][^'\"]*fhxq[^'\"]*['\"][^>]*>(.*?)</table>",
    re.S | re.I,
)
_ROW_RE = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S | re.I)
_CELL_RE = re.compile(r"<t[dh][^>]*>(.*?)</t[dh]>", re.S | re.I)
_TAG_RE = re.compile(r"<[^>]+>")
_CASH_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)")


def _clean_cells(row_html: str) -> list[str]:
    cells = []
    for cell in _CELL_RE.findall(row_html):
        text = _TAG_RE.sub("", cell)
        text = re.sub(r"\s+", " ", text).strip()
        cells.append(text)
    return cells


def parse_fhsp_html(html: str) -> dict[str, list[dict[str, Any]]]:
    """Parse dividend/split tables from a fund F10 ``FHSP`` page."""
    dividends: list[dict[str, Any]] = []
    splits: list[dict[str, Any]] = []

    div_match = _DIV_TABLE_RE.search(html)
    if div_match:
        for row in _ROW_RE.findall(div_match.group(1)):
            cells = _clean_cells(row)
            if len(cells) < 4 or cells[0] == "年份":
                continue
            if "暂无" in "".join(cells):
                continue
            # columns: 年份, 权益登记日, 除息日, 每10份分红, 分红发放日
            record_date = cells[1].replace("-", "")
            ex_date = cells[2].replace("-", "")
            if len(ex_date) != 8 or not ex_date.isdigit():
                continue
            m = re.search(r"派现金\s*([0-9]+(?:\.[0-9]+)?)", cells[3])
            if not m:
                m = re.search(
                    r"每10份[^0-9]*([0-9]+(?:\.[0-9]+)?)\s*元", cells[3]
                )
            if not m:
                continue
            interest = float(m.group(1))
            pay_date = cells[4].replace("-", "") if len(cells) > 4 else ""
            dividends.append(
                {
                    "record_date": record_date,
                    "ex_date": ex_date,
                    "interest": interest,
                    "pay_date": pay_date if len(pay_date) == 8 else "",
                }
            )

    split_match = _SPLIT_TABLE_RE.search(html)
    if split_match:
        for row in _ROW_RE.findall(split_match.group(1)):
            cells = _clean_cells(row)
            if len(cells) < 4 or cells[0] == "年份":
                continue
            if "暂无" in "".join(cells):
                continue
            # columns: 年份, 拆分折算日, 拆分类型, 拆分折算比例
            split_date = cells[1].replace("-", "")
            if len(split_date) != 8 or not split_date.isdigit():
                continue
            ratio_text = cells[3]
            ratio = 1.0
            if ":" in ratio_text:
                try:
                    ratio = float(ratio_text.split(":", 1)[1])
                except ValueError:
                    ratio = 1.0
            else:
                m = _CASH_RE.search(ratio_text)
                if m:
                    ratio = float(m.group(1))
            splits.append(
                {
                    "date": split_date,
                    "type": cells[2],
                    "ratio": ratio,
                }
            )
    return {"dividends": dividends, "splits": splits}


def _cache_path(symbol: str, cache_root: Path) -> Path:
    code = symbol.split(".", 1)[0]
    return cache_root / f"{code}.json"


def _cache_is_fresh(path: Path, max_age_days: float) -> bool:
    if not path.is_file():
        return False
    if max_age_days <= 0:
        return True
    age = time.time() - path.stat().st_mtime
    return age <= max_age_days * 86400.0


def _fetch_one(
    symbol: str,
    *,
    session: requests.Session,
    timeout: float,
    retries: int,
) -> dict[str, list[dict[str, Any]]] | None:
    code = symbol.split(".", 1)[0]
    url = BASE_URL.format(code=code)
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            resp = session.get(url, headers=_HEADERS, timeout=timeout)
            if resp.status_code == 404:
                return {"dividends": [], "splits": []}
            resp.raise_for_status()
            html = resp.text
            if "每10份" not in html and "暂无" not in html:
                # Unexpected/error page; treat as parse failure and retry once.
                raise RuntimeError("unexpected FHSP page")
            return parse_fhsp_html(html)
        except Exception as exc:  # pragma: no cover - network
            last_error = exc
            if attempt < retries:
                time.sleep(0.5 + attempt)
    log.warning("EastMoney FHSP fetch failed for %s: %s", symbol, last_error)
    return None


def load_em_fund_events(
    symbol: str,
    *,
    cache_root: str | Path | None = None,
    refresh: bool = False,
    max_age_days: float = 7.0,
    timeout: float = 15.0,
    retries: int = 1,
    session: requests.Session | None = None,
    offline: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Load (and cache) EastMoney dividend/split events for one fund."""
    root = Path(cache_root) if cache_root else DEFAULT_CACHE_DIR
    root.mkdir(parents=True, exist_ok=True)
    path = _cache_path(symbol, root)
    if path.is_file() and (
        offline or (not refresh and _cache_is_fresh(path, max_age_days))
    ):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            return {
                "dividends": payload.get("dividends", []),
                "splits": payload.get("splits", []),
            }
        except (OSError, json.JSONDecodeError):
            pass
    if offline:
        return {"dividends": [], "splits": []}
    own_session = session is None
    sess = session or requests.Session()
    try:
        parsed = _fetch_one(
            symbol, session=sess, timeout=timeout, retries=retries
        )
    finally:
        if own_session:
            sess.close()
    if parsed is None:
        if path.is_file():
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                return {
                    "dividends": payload.get("dividends", []),
                    "splits": payload.get("splits", []),
                }
            except (OSError, json.JSONDecodeError):
                pass
        return {"dividends": [], "splits": []}
    payload = {
        "symbol": symbol,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        **parsed,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return parsed


def load_em_fund_events_batch(
    symbols: list[str],
    *,
    cache_root: str | Path | None = None,
    refresh: bool = False,
    max_age_days: float = 7.0,
    workers: int = 8,
    timeout: float = 15.0,
    offline: bool = False,
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Fetch cached EastMoney events for many funds concurrently."""
    if not symbols:
        return {}
    if workers <= 1 or offline:
        session = requests.Session()
        try:
            return {
                sym: load_em_fund_events(
                    sym,
                    cache_root=cache_root,
                    refresh=refresh,
                    max_age_days=max_age_days,
                    timeout=timeout,
                    session=session,
                    offline=offline,
                )
                for sym in symbols
            }
        finally:
            session.close()

    def fetch(sym: str) -> tuple[str, dict[str, list[dict[str, Any]]]]:
        session = requests.Session()
        try:
            return sym, load_em_fund_events(
                sym,
                cache_root=cache_root,
                refresh=refresh,
                max_age_days=max_age_days,
                timeout=timeout,
                session=session,
            )
        finally:
            session.close()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(fetch, symbols))
