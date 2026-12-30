"""Observe first-page margin disclosures without writing daily partitions.

rows counts all securities reported by the exchange, including ETFs. Only the
first page is validated. The SZSE JSON report includes the session in its
metadata and uses rounded display units, so it is only a publication signal.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone

import requests

SHANGHAI = timezone(timedelta(hours=8))
_VALUES = ("rzye", "rzmre", "rqyl")
_SZ_VALUES = ("jrrzye", "jrrzmr", "jrrjyl")
_NUMBER = re.compile(r"(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?")


def _sample(day, rows, total, size, code="zqdm", fields=_VALUES):
    if (
        not isinstance(rows, list)
        or type(total) is not int
        or type(size) is not int
        or size <= 0
        or len(rows) != min(total, size)
    ):
        raise ValueError("inconsistent margin page counts")
    seen = set()
    for row in rows:
        symbol = row[code]
        if not re.fullmatch(r"[0-9]{6}", symbol) or symbol in seen:
            raise ValueError("invalid or duplicate margin security")
        seen.add(symbol)
        for field in fields:
            if not _NUMBER.fullmatch(str(row[field])):
                raise ValueError(f"invalid margin value for {field}")
    return {
        "date": day,
        "rows": total,
        "sample_rows": len(rows),
        "date_verified": bool(rows),
    }


def _headers(referer):
    return {
        "Referer": referer,
        "User-Agent": "Mozilla/5.0",
        "Cache-Control": "no-cache",
    }


def _sse(day, _iso, timeout):
    response = requests.get(
        "https://query.sse.com.cn/marketdata/tradedata/queryMargin.do",
        params={
            "jsonCallBack": "callback",
            "isPagination": "true",
            "tabType": "mxtype",
            "detailsDate": day,
            "stockCode": "",
            "beginDate": "",
            "endDate": "",
            "pageHelp.pageSize": "25",
            "pageHelp.pageCount": "50",
            "pageHelp.pageNo": "1",
            "pageHelp.beginPage": "1",
            "pageHelp.cacheSize": "1",
            "pageHelp.endPage": "5",
        },
        headers=_headers("https://www.sse.com.cn/market/othersdata/margin/detail/"),
        timeout=timeout,
    )
    response.raise_for_status()
    match = re.fullmatch(r"callback\((.*)\);?", response.text.strip(), re.DOTALL)
    if not match:
        raise ValueError("unexpected SSE margin response")
    data = json.loads(match[1])
    if (
        data.get("error")
        or data.get("actionErrors")
        or data.get("fieldErrors")
        or str(data.get("success")).lower() == "false"
        or data["tabType"] != "mxtype"
        or data["pageHelp"]["pageNo"] != 1
    ):
        raise ValueError("SSE margin report unavailable or invalid")
    rows = data["result"]
    if data["detailsDate"] != day or any(row["opDate"] != day for row in rows):
        raise ValueError("wrong SSE margin date")
    page = data["pageHelp"]
    return _sample(day, rows, page["total"], page["pageSize"], code="stockCode")


def _szse(day, iso, timeout):
    response = requests.get(
        "https://www.szse.cn/api/report/ShowReport/data",
        params={
            "SHOWTYPE": "JSON",
            "CATALOGID": "1837_xxpl",
            "txtDate": iso,
            "tab2PAGENO": 1,
            "TABKEY": "tab2",
        },
        headers=_headers("https://www.szse.cn/disclosure/margin/margin/index.html"),
        timeout=timeout,
    )
    response.raise_for_status()
    (report,) = response.json()
    meta, rows = report["metadata"], report["data"]
    if (
        meta["catalogid"] != "1837_xxpl"
        or meta["tabkey"] != "tab2"
        or meta["pageno"] != 1
    ):
        raise ValueError("unexpected SZSE margin report")
    if meta["subname"] != iso and (rows or meta["subname"] != ""):
        raise ValueError("wrong SZSE margin date")
    return _sample(day, rows, meta["recordcount"], meta["pagesize"], fields=_SZ_VALUES)


def _bse_time(value):
    return datetime.fromtimestamp(value["time"] / 1000, SHANGHAI)


def _bse(day, iso, timeout):
    response = requests.post(
        "https://www.bse.cn/rzrqjyyexxController/detailInfoResult.do",
        params={"callback": "cb"},
        data={"transDate": iso, "page": "0"},
        headers=_headers("https://www.bse.cn/disclosure/rzrq_trans_list.html"),
        timeout=timeout,
    )
    response.raise_for_status()
    # The outer JSONP includes a single-quoted date alongside the JSON page.
    match = re.fullmatch(
        r"""cb\(\[\[(\{.*\})\],\s*['"]([0-9-]+)['"]\]\);?""",
        response.text.strip(),
        re.DOTALL,
    )
    if not match:
        raise ValueError("unexpected BSE margin response")
    page = json.loads(match[1])
    rows = page["content"]
    if page["number"] != 0 or page["numberOfElements"] != len(rows):
        raise ValueError("inconsistent BSE margin page")
    if match[2] != iso or any(
        _bse_time(row["sxrq"]).strftime("%Y%m%d") != day for row in rows
    ):
        raise ValueError("wrong BSE margin date")
    result = _sample(day, rows, page["totalElements"], page["size"])
    if rows and rows[0].get("createTime"):
        result["record_created_at"] = _bse_time(rows[0]["createTime"]).isoformat()
    return result


def probe_exchange(source: str, day: str, timeout: float = 8) -> dict:
    """Return a validated first-page observation. Network/schema errors propagate."""
    if not re.fullmatch(r"[0-9]{8}", day):
        raise ValueError("expected a YYYYMMDD margin date")
    iso = datetime.strptime(day, "%Y%m%d").date().isoformat()
    probe = {"sse": _sse, "szse": _szse, "bse": _bse}.get(source)
    if not probe:
        raise ValueError(f"unknown margin exchange {source}")
    try:
        return probe(day, iso, timeout)
    except (KeyError, AttributeError, TypeError) as exc:
        raise ValueError(f"malformed {source} margin response") from exc
