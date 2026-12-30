"""Offline checks for the exchanges' three distinct margin report envelopes."""

import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ashare_daily import margin_exchanges as probes  # noqa: E402

DAY = "20261229"
ISO = "2026-12-29"
SAMPLE = {"date": DAY, "rows": 1, "sample_rows": 1, "date_verified": True}
EMPTY = {"date": DAY, "rows": 0, "sample_rows": 0, "date_verified": False}


@pytest.fixture
def client(monkeypatch):
    # Patch both methods to prevent any fallback network access.
    request = Mock()
    monkeypatch.setattr(probes.requests, "get", request)
    monkeypatch.setattr(probes.requests, "post", request)
    return request


def test_sse_sample_counts_dates_and_errors(client):
    row = {"stockCode": "510050", "opDate": DAY, "rzye": 1, "rzmre": 0, "rqyl": 2}
    page = {"pageNo": 1, "total": 13, "pageSize": 1}
    report = {
        "tabType": "mxtype",
        "detailsDate": DAY,
        "pageHelp": page,
        "result": [row],
    }

    def read():
        client.return_value.text = f"callback({json.dumps(report)})"
        return probes.probe_exchange("sse", DAY, timeout=3)

    assert read() == {**SAMPLE, "rows": 13}
    assert client.call_args.kwargs["params"]["detailsDate"] == DAY
    assert client.call_args.kwargs["timeout"] == 3
    row["opDate"] = "20261228"
    with pytest.raises(ValueError, match="date"):
        read()
    report["result"] = []
    with pytest.raises(ValueError, match="counts"):
        read()
    page["total"] = 0
    assert read() == EMPTY
    report["success"] = "false"
    with pytest.raises(ValueError, match="unavailable"):
        read()


def test_szse_display_values_and_session_metadata(client):
    meta = {
        "catalogid": "1837_xxpl",
        "tabkey": "tab2",
        "pageno": 1,
        "subname": ISO,
        "recordcount": 1,
        "pagesize": 20,
    }
    row = {"zqdm": "000001", "jrrzye": "40.47", "jrrzmr": "2.00", "jrrjyl": "1,956.77"}
    report = {"metadata": meta, "data": [row]}
    client.return_value.json.return_value = [report]
    assert probes.probe_exchange("szse", DAY) == SAMPLE
    assert client.call_args.kwargs["params"]["txtDate"] == ISO
    meta["subname"] = ""
    with pytest.raises(ValueError, match="date"):
        probes.probe_exchange("szse", DAY)
    report["data"] = []
    meta["recordcount"] = 0
    assert probes.probe_exchange("szse", DAY) == EMPTY
    meta["tabkey"] = "tab1"
    with pytest.raises(ValueError, match="report"):
        probes.probe_exchange("szse", DAY)


def test_bse_session_and_record_creation_are_distinct(client):
    row = {
        "sxrq": {"time": 1798473600000},
        "createTime": {"time": 1798588802000},
        "zqdm": "920000",
        "rqyl": 0,
        "rzye": 12865043,
        "rzmre": 88268,
    }

    def read(rows):
        page = {
            "number": 0,
            "size": 20,
            "totalElements": len(rows),
            "numberOfElements": len(rows),
            "content": rows,
        }
        client.return_value.text = f"cb([[{json.dumps(page)}], '{ISO}'])"
        return probes.probe_exchange("bse", DAY)

    assert read([row]) == {**SAMPLE, "record_created_at": "2026-12-30T08:00:02+08:00"}
    assert client.call_args.kwargs["data"]["transDate"] == ISO
    assert read([]) == EMPTY
    with pytest.raises(ValueError, match="duplicate"):
        read([row, row])
    with pytest.raises(ValueError, match="date"):
        read([{**row, "sxrq": row["createTime"]}])
    for key, value in (("zqdm", "bad"), ("rzye", -1), ("rqyl", None), ("rzmre", "--")):
        with pytest.raises(ValueError, match="invalid"):
            read([{**row, key: value}])


@pytest.mark.parametrize("source", ["sse", "szse", "bse"])
def test_transport_error_is_not_an_empty_report(client, source):
    client.return_value.raise_for_status.side_effect = probes.requests.HTTPError("503")
    with pytest.raises(probes.requests.HTTPError):
        probes.probe_exchange(source, DAY)
