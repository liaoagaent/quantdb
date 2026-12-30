"""Offline checks of the limited, read-only margin release monitor."""

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import watch_margin as watch

DAY = "20261231"
PLAN = {DAY: "20270104", "20270104": "20270105"}
NOW = datetime.fromisoformat("2027-01-04T08:00:00+08:00")


def test_calendar_and_windows(tmp_path):
    cal = tmp_path / "days.parquet"
    pd.DataFrame(
        {
            "TradingDate": [20261230, 20261231, 20270101, 20270104, 20270105],
            "IsTradingDay": [1, 1, 0, 1, 1],
        }
    ).to_parquet(cal)
    assert watch.sessions(DAY, 2, cal) == PLAN
    for day, count in [("20270101", 1), (DAY, 3), (DAY, 0)]:
        with pytest.raises(ValueError):
            watch.sessions(day, count, cal)
    assert watch.target(PLAN, NOW) == DAY
    assert watch.target(PLAN, NOW - timedelta(days=3)) == DAY
    assert watch.target(PLAN, NOW - timedelta(days=3, hours=9)) == DAY
    assert watch.target(PLAN, NOW - timedelta(days=3, hours=11)) is None
    assert watch.target(PLAN, NOW + timedelta(hours=2)) is None
    assert watch.target(PLAN, NOW + timedelta(hours=14)) == "20270104"
    assert watch.target(PLAN, NOW + timedelta(days=2)) is None


def test_tick_recovers_by_market_and_preserves_first_result(tmp_path, monkeypatch):
    moment = NOW
    calls = []

    def exchange(source, day):
        calls.append(source)
        assert day == DAY
        n = int(moment != NOW)
        return {"rows": n, "date_verified": bool(n), "date": day, "sample_rows": n}

    def vendor(source, day):
        calls.append(source)
        if moment == NOW:
            return dict.fromkeys(watch.EXCHANGES, 0)
        if moment == NOW + timedelta(minutes=1):
            if source == "eastmoney":
                raise RuntimeError("must not store private info")
            return {"SH": 1, "SZ": 0, "BJ": 0}
        return {"SH": 1, "SZ": 1, "BJ": 1}

    monkeypatch.setattr(watch, "probe_exchange", exchange)
    monkeypatch.setattr(watch, "probe_vendor", vendor)
    monkeypatch.setattr(watch, "timestamp", lambda: moment.isoformat())
    assert watch.tick(tmp_path, DAY, moment) == 0
    moment += timedelta(minutes=1)
    assert watch.tick(tmp_path, DAY, moment) == 1
    calls.clear()
    moment += timedelta(minutes=1)
    assert watch.tick(tmp_path, DAY, moment) == 0
    assert sorted(calls) == sorted(watch.VENDORS)
    calls.clear()
    assert watch.tick(tmp_path, DAY, moment + timedelta(minutes=1)) == 0
    assert not calls
    state = watch.read_state(tmp_path, DAY)
    sh = state["SH", "tushare"]
    assert sh["first"] == (NOW + timedelta(minutes=1)).isoformat()
    assert state["BJ", "tushare"]["first"] == moment.isoformat()
    em = state["SZ", "eastmoney"]
    assert em["errors"] == 1 and em["empty"] == NOW.isoformat()
    assert "RuntimeError" in watch.report(tmp_path, PLAN)
    assert not list(tmp_path.rglob("*.parquet"))
    for path in tmp_path.rglob("*.json"):
        content = path.read_text(encoding="utf-8")
        assert json.loads(content)["day"] == DAY and "private info" not in content


def test_bad_session_is_not_an_empty_or_successful_sample(monkeypatch):
    def bad(*args):
        return {"date": "20261230", "date_verified": True, "rows": 1}

    monkeypatch.setattr(watch, "probe_exchange", bad)
    obs = watch.observe("sse", DAY)
    assert obs["error"] == "ValueError" and "counts" not in obs


def test_only_demonstrable_lead_counts():
    sample = {
        "sse": {"first": "08:00:02", "rows": 100},
        "tushare": {"first": "08:02:02", "empty": "08:01:00", "rows": 100},
        "eastmoney": {"first": "08:02:12", "empty": "08:01:00", "rows": 100},
    }
    assert watch.leader(sample) == "上交所"
    sample["tushare"]["empty"] = "08:00:00"
    assert watch.leader(sample) == "无法区分"
    del sample["tushare"]["empty"]
    assert watch.leader(sample) == "无法区分"
    sample["tushare"]["rows"] = 99
    assert watch.leader(sample) == "首次数量有差异"
    del sample["tushare"]["first"]
    assert watch.leader(sample) == "未齐"


@pytest.mark.parametrize(
    "when", [NOW - timedelta(days=1), NOW - timedelta(minutes=21), NOW.replace(hour=23)]
)
def test_watch_does_not_start_outside_morning(tmp_path, monkeypatch, when):
    monkeypatch.setattr(watch, "clock", lambda: when)
    assert watch.watch_morning(tmp_path, PLAN) == 2
    assert not list(tmp_path.iterdir())


def test_watch_waits_only_for_missing_channels(tmp_path, monkeypatch):
    moment = NOW + timedelta(seconds=15)
    waits = []

    def wait(seconds):
        nonlocal moment
        waits.append(seconds)
        assert len(waits) == 1
        moment += timedelta(seconds=seconds)

    def probe(source, day):
        if source in watch.VENDORS:
            counts = dict.fromkeys(watch.EXCHANGES, int(moment.minute > 0))
        else:
            assert moment.minute == 0
            counts = {next(m for m, s in watch.EXCHANGES.items() if s == source): 1}
        return {
            "source": source,
            "started": moment.isoformat(),
            "received": moment.isoformat(),
            "counts": counts,
        }

    monkeypatch.setattr(watch, "clock", lambda: moment)
    monkeypatch.setattr(watch.time, "sleep", wait)
    monkeypatch.setattr(watch, "observe", probe)
    assert watch.watch_morning(tmp_path, PLAN) == 0
    assert waits == [45]
    assert len(list((tmp_path / DAY).glob("*.json"))) == 2
    assert "未采样" in (tmp_path / "report.md").read_text(encoding="utf-8")


def test_watch_stops_at_cutoff_and_detects_blocked_network(tmp_path, monkeypatch):
    moment = NOW.replace(hour=9, minute=15)
    monkeypatch.setattr(watch, "clock", lambda: moment)
    monkeypatch.setattr(watch.time, "sleep", lambda _: pytest.fail("unexpected sleep"))

    def fail(source, day):
        return {"source": source, "error": "TimeoutError"}

    monkeypatch.setattr(watch, "observe", fail)
    assert watch.watch_morning(tmp_path, PLAN) == 1
    moment = NOW
    monkeypatch.setattr(
        watch, "observe", lambda s, d: {"source": s, "error": "ConnectionError"}
    )
    assert watch.watch_morning(tmp_path, PLAN) == 3
    assert len(list((tmp_path / DAY).glob("*.json"))) == 2
