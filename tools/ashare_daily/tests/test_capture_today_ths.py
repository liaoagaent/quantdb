"""Synthetic THS day capture. No credentials, external sessions or production input."""

import json
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import capture_today_ths as cap  # noqa: E402

DAY = "20250305"
STAMP = int(datetime(2025, 3, 5, 9, 31, tzinfo=cap.SH_TIME).timestamp())
STOCKS = ("600001.SH", "000002.SZ", "920001.BJ")


@pytest.fixture
def offline(monkeypatch, tmp_path):
    calls = []
    listing = tmp_path / "symbols.txt"
    listing.write_text("\n".join((*STOCKS, "sh600001")), encoding="utf-8-sig")
    args = [
        "--out-root",
        str(tmp_path),
        "--symbols-file",
        str(listing),
        "--date",
        DAY,
        "--workers",
        "1",
        "--timeout",
        "9",
    ]
    folder = tmp_path / f"dt={DAY}"

    def query(client, symbol, day, period, timeout):
        assert timeout == 9 and day == DAY
        calls.append((symbol, period))
        return f"{day}/{symbol}/{period}".encode(), {"rows": 5}

    monkeypatch.setattr(
        cap, "_connect", lambda _: SimpleNamespace(disconnect=lambda: None)
    )
    monkeypatch.setattr(cap, "_request", query)
    monkeypatch.setattr(cap.Throttle, "wait", lambda _: None)
    return calls, args, folder


def entries(path):
    return [json.loads(row) for row in path.read_text().splitlines() if row]


def test_events_first_then_lossless_depth_and_resume(offline, monkeypatch):
    calls, args, folder = offline
    assert cap.main(args) == 0
    assert calls == [(s, p) for s in STOCKS for p in cap.EVENTS] + [
        (s, 4096) for s in STOCKS
    ]
    log = folder / "manifest.jsonl"
    records = entries(log)
    assert len(records) == 15
    for e in records:
        assert (
            cap.read_response(folder, e)
            == f"{DAY}/{e['symbol']}/{e['period']}".encode()
        )
    calls.clear()
    item = records[0]
    corrupt = cap._path(folder, item["symbol"], item["period"])
    corrupt.write_bytes(bytes(item["bytes"]))
    with pytest.raises(ValueError, match="Damaged"):
        cap.read_response(folder, item)
    cap._path(folder, STOCKS[1], 4096).unlink()
    assert cap.main(args) == 0
    assert calls == [(STOCKS[0], 7169), (STOCKS[1], 4096)]
    monkeypatch.setattr(
        cap, "_connect", lambda _: pytest.fail("Should skip verified captures")
    )
    assert cap.main(args) == 0
    report = json.loads((folder / "summary_all.json").read_text())
    assert report["counts"] == {"resumed": 15}


def test_shards_disjoint_and_reusable(offline):
    calls, args, folder = offline
    for i in (0, 1):
        assert (
            cap.main(
                [*args, "--phase", "depth", "--shards", "2", "--shard-index", str(i)]
            )
            == 0
        )
        assert (folder / f"manifest_{i}_of_2.jsonl").is_file()
    assert calls == [(s, 4096) for s in (STOCKS[0], STOCKS[2], STOCKS[1])]
    calls.clear()
    assert cap.main([*args, "--phase", "depth"]) == 0
    assert not calls


def test_empty_and_error_are_distinct_and_both_retry(offline, monkeypatch):
    calls, args, folder = offline
    original = cap._request

    def request(client, symbol, *args):
        if symbol == STOCKS[1]:
            raise cap.InvalidResponse("empty")
        if symbol == STOCKS[2]:
            raise TimeoutError("private transport details")
        return original(client, symbol, *args)

    monkeypatch.setattr(cap, "_request", request)
    flags = [*args, "--phase", "depth", "--retries", "0"]
    assert cap.main(flags) == 1
    log = folder / "manifest.jsonl"
    assert [e["status"] for e in entries(log)] == ["ok", "empty", "error"]
    assert "private" not in log.read_text()
    assert not cap._path(folder, STOCKS[1], 4096).exists()
    with log.open("a") as f:
        f.write('{"interrupted"')
    calls.clear()
    monkeypatch.setattr(cap, "_request", original)
    assert cap.main(flags) == 0
    assert calls == [(s, 4096) for s in STOCKS[1:]]
    assert json.loads(log.read_text().splitlines()[-1])["status"] == "ok"


def test_raw_depth_duplicates_headers_and_day():
    rows = [{"dt1": 2**31}, {"dt1": STAMP}, {"dt1": STAMP}]
    assert cap._validate(rows, "600001", DAY, 4096, 3) == {
        "rows": 2,
        "first_sec": 34260,
        "last_sec": 34260,
        "headers": 1,
        "duplicate_times": 1,
    }
    with pytest.raises(cap.InvalidResponse, match="empty"):
        cap._validate(rows[:1], "600001", DAY, 4096, 1)
    with pytest.raises(cap.InvalidResponse, match="hd1_count_mismatch"):
        cap._validate(rows, "600001", DAY, 4096, 4)
    with pytest.raises(cap.InvalidResponse, match="wrong_date"):
        cap._validate(rows, "600001", "20250304", 4096, 3)
    with pytest.raises(cap.InvalidResponse, match="wrong_symbol"):
        cap._validate([{"dt1": STAMP, "code": "000002"}], "600001", DAY, 4096, 1)


@pytest.mark.parametrize(
    "period,key", [(7169, "dt56"), (7175, "dt56"), (7170, "dt82"), (7171, "dt82")]
)
def test_event_clock(period, key):
    stats = cap._validate([{key: STAMP}], "600001", DAY, period, 1)
    assert stats["rows"] == 1 and stats["first_sec"] == 34260
    with pytest.raises(cap.InvalidResponse, match="invalid_time"):
        cap._validate([{key: STAMP + 0.1}], "600001", DAY, period, 1)


def test_market22_retried_only_on_empty_shanghai(offline, monkeypatch):
    calls, args, folder = offline

    def query(client, symbol, day, period, timeout, *, market_id=None):
        calls.append((symbol, market_id))
        if market_id is None:
            raise cap.InvalidResponse("empty")
        return b"ok", {"rows": 1, "request": {"market": market_id}}

    monkeypatch.setattr(cap, "_request", query)
    assert cap.main([*args, "--phase", "depth", "--retries", "0"]) == 1
    assert calls == [
        (STOCKS[0], None),
        (STOCKS[0], 22),
        (STOCKS[1], None),
        (STOCKS[2], None),
    ]
    record = entries(folder / "manifest.jsonl")[0]
    assert record["request"]["market"] == 22 and record["attempts"] == 2
    assert cap.valid_market("SH", 22)
    assert not cap.valid_market("SZ", 22)
    with pytest.raises(SystemExit):
        cap.main([*args, "--market22-only"])


def test_after_hours_separate_manifest_and_fixed_route(offline, monkeypatch, tmp_path):
    calls, args, folder = offline
    table = tmp_path / "market22.txt"
    table.write_text("600001.SH\n")

    def query(client, s, day, p, timeout, *, market_id=None, after_hours=False):
        assert after_hours
        calls.append((s, market_id))
        raise cap.InvalidResponse("empty")

    monkeypatch.setattr(cap, "_request", query)
    assert (
        cap.main(
            [*args, "--phase", "depth", "--market22-file", str(table), "--after-hours"]
        )
        == 1
    )
    assert calls == [(STOCKS[0], 22), (STOCKS[1], None), (STOCKS[2], None)]
    assert not (folder / "manifest.jsonl").exists()
    log = entries(folder / "after_1505" / "manifest.jsonl")
    assert all(row["interval"] == "15:05:01-16:05:00" for row in log)


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--date", "20250230"),
        ("--workers", "0"),
        ("--rps", "nan"),
        ("--shard-index", "1"),
        ("--symbols", "../bad"),
    ],
)
def test_invalid_options_stop_before_connect(monkeypatch, tmp_path, flag, value):
    monkeypatch.setattr(cap, "_connect", lambda _: pytest.fail("No session expected"))
    with pytest.raises(SystemExit):
        cap.main(["--date", DAY, "--out-root", str(tmp_path), flag, value])
    assert not list(tmp_path.iterdir())
