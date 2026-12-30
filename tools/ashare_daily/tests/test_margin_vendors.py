"""Offline publication checks for Tushare and Eastmoney."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ashare_daily import margin_vendors as mv  # noqa: E402

DAY = "20261229"
EMPTY = {"SH": 0, "SZ": 0, "BJ": 0}
ROW = [DAY, "510050.SH", 0, 100, 50]


def _ts_page(*rows, more=False):
    return {
        "code": 0,
        "data": {
            "fields": ["trade_date", "ts_code", "rqyl", "rzye", "rzmre"],
            "items": list(rows),
            "count": 0,
            "has_more": more,
        },
    }


def _serve_ts(monkeypatch, *pages):
    monkeypatch.setattr(mv.tushare_api, "_read_token", lambda: "test-secret")
    responses = []
    for page in pages:
        response = Mock(status_code=200)
        response.json.return_value = page
        responses.append(response)
    post = Mock(side_effect=responses)
    monkeypatch.setattr(mv.requests, "post", post)
    return post


def test_tushare_empty_then_paginated_without_cache(monkeypatch):
    post = _serve_ts(
        monkeypatch,
        _ts_page(),
        _ts_page(ROW, [DAY, "600036.SH", 0, 0, 0], more=True),
        _ts_page([DAY, "920001.BJ", 1, 2, 3]),
    )
    assert mv.probe_vendor("tushare", DAY) == EMPTY
    assert mv.probe_vendor("tushare", DAY, timeout=3) == {"SH": 2, "SZ": 0, "BJ": 1}
    opts = post.call_args.kwargs
    assert opts["timeout"] == 3 and opts["allow_redirects"] is False
    assert opts["json"]["api_name"] == "margin_detail"
    assert opts["json"]["params"]["offset"] == 2
    assert opts["json"]["params"]["trade_date"] == DAY


@pytest.mark.parametrize(
    "pages",
    [
        [{"code": 0, "data": None}],
        [{"code": 0, "data": {"items": []}}],
        [_ts_page(more=True)],
        [_ts_page(ROW, more=True), _ts_page()],
        [_ts_page(ROW, more=True), _ts_page(ROW)],
        [_ts_page(ROW[:-1])],
        [_ts_page(["20261228", "600036.SH", 0, 10, 1])],
        [_ts_page([DAY, "wrong.SH", 0, 10, 1])],
        [_ts_page([DAY, "600036.SH", float("inf"), 10, 1])],
        [_ts_page([DAY, "600036.SH", 0, None, 1])],
        [_ts_page([DAY, "600036.SH", 0, 10, -1])],
    ],
)
def test_tushare_invalid_or_incomplete_raises(monkeypatch, pages):
    _serve_ts(monkeypatch, *pages)
    with pytest.raises(ValueError):
        mv.probe_vendor("tushare", DAY)


def test_tushare_error_does_not_expose_token(monkeypatch):
    _serve_ts(monkeypatch, {"code": -2001, "msg": "bad token test-secret"})
    with pytest.raises(RuntimeError) as error:
        mv.probe_vendor("tushare", DAY)
    assert "test-secret" not in str(error.value)


def test_eastmoney_uses_all_pages_and_includes_funds(monkeypatch):
    def page(symbol, **changes):
        row = dict.fromkeys(mv.margin_update.WIRE_FIELDS.values(), 0)
        row.update(DATE="2026-12-29", SECUCODE=symbol, **changes)
        return {"result": {"data": [row], "pages": 2, "count": 2}}

    get = Mock(
        side_effect=[
            {"success": False, "code": 9201, "result": None},
            page("159001.SZ"),
            page("920001.BJ"),
            page("159001.SZ", RZYE=None),
            page("920001.BJ"),
        ]
    )
    monkeypatch.setattr(mv.margin_update, "_fetch_page", get)
    monkeypatch.setattr(mv.margin_update.time, "sleep", lambda _: None)
    assert mv.probe_vendor("eastmoney", DAY) == EMPTY
    assert mv.probe_vendor("eastmoney", DAY) == {"SH": 0, "SZ": 1, "BJ": 1}
    with pytest.raises(ValueError, match="Invalid margin"):
        mv.probe_vendor("eastmoney", DAY)
