"""Offline integration checks for the three Codex daily phases."""

import json
import os
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest
from filelock import FileLock, Timeout

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scheduled_daily as schedule
from ashare_daily.common import atomic_write_parquet, partition_path

DAY = "20261231"
NEXT = "20270104"
EVENING = datetime.fromisoformat("2026-12-31T18:00:00+08:00")
MORNING = datetime.fromisoformat("2027-01-04T09:05:00+08:00")
PENDING = {
    "ok": False,
    "counts": {"checked": 25, "pending": 1},
    "run_issues": {"margin_trading": "awaiting publication"},
    "check_issues": ["2_base_sector/margin_trading: missing target margin data"],
}


@pytest.fixture
def lake(tmp_path):
    atomic_write_parquet(
        pd.DataFrame(
            {
                "TradingDate": [20261228, 20261229, 20261230, 20261231, 20270104],
                "IsTradingDay": 1,
            }
        ),
        tmp_path / "2_base_sector/trading_calendar/trading_days.parquet",
    )
    return tmp_path


def pending_run(root, *, extra=None):
    run = {
        "date": DAY,
        "root": str(root),
        "steps": {
            "reference_pre": {"datasets": {"dividend_factors": {"source": "gbbq"}}},
            "margin_trading": {"available": False},
        },
        "issues": {**PENDING["run_issues"], **(extra or {})},
        "ok": False,
    }
    schedule.job.save_report(root / "_audit" / f"run_dt={DAY}.json", run)
    schedule.job.save_report(
        root / "_audit/latest.json",
        {"root": str(root), "days": {DAY: PENDING}, "ok": False},
    )
    return run


def test_trading_day_guard_and_lock(lake):
    report = schedule.execute(lake, lake, MORNING, "margin", preview=True)
    assert report["prior"] == ["20261229", "20261230", DAY]
    for phase in ("close", "retry", "margin"):
        holiday = MORNING.replace(day=1)
        assert schedule.execute(lake, lake, holiday, phase)["status"] == "closed"
    assert not (lake / "_audit").exists()
    with pytest.raises(ValueError, match="not closed"):
        schedule.plan(lake, MORNING, "close")
    with pytest.raises(ValueError, match="calendar"):
        schedule.plan(lake, MORNING.replace(day=5), "margin")
    with pytest.raises(ValueError, match="independent"):
        schedule.execute(schedule.REPO_ROOT / "data/quantdb", lake, MORNING, "margin")
    with FileLock(lake / ".refresh_daily.lock"), pytest.raises(Timeout):
        schedule.execute(lake, lake, EVENING, "close")


def test_wait_for_inputs_then_collect_once(lake, monkeypatch):
    calls = []
    path = lake / "T0002/hq_cache/gbbq"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"sample")
    yesterday = EVENING.replace(day=30).timestamp()
    os.utime(path, (yesterday, yesterday))
    monkeypatch.setattr(schedule, "GBBQ", (lake,))

    def bars(*args, **kwargs):
        calls.append("bars")
        return {"rows": 5500, "skipped": "partition already exists"}

    def sector(*args, **kwargs):
        return {
            "concept_archive": {"status": "exists"},
            "industry_archive": {"status": "archived"},
        }

    def refresh(days, *args, **kwargs):
        assert days == [DAY] and kwargs["collect"]
        assert kwargs["gbbq_path"] == path and kwargs["margin_lookback"] == 0
        calls.append("full")
        return {"days": {DAY: PENDING}}

    monkeypatch.setattr(schedule.ref, "update_daily_unadjusted", bars)
    monkeypatch.setattr(schedule.ref, "update_etf_kline", bars)
    monkeypatch.setattr(schedule.ref, "update_sector_concept", sector)
    monkeypatch.setattr(schedule.job, "refresh", refresh)
    early = schedule.close(lake, lake, DAY)
    assert early["waiting"] == ["gbbq"] and calls == ["bars", "bars"]
    os.utime(path, (EVENING.timestamp(), EVENING.timestamp()))
    assert schedule.only_margin(schedule.close(lake, lake, DAY))
    assert calls.count("full") == 1
    monkeypatch.setattr(schedule.ref, "update_sector_concept", lambda *a, **kw: {})
    assert "concept_archive" in schedule.close(lake, lake, DAY)["waiting"]
    assert calls.count("full") == 1


def test_retry_does_not_rebuild_for_normal_disclosure_delay(lake, monkeypatch):
    pending_run(lake)
    monkeypatch.setattr(schedule, "recheck", lambda *a: PENDING)
    monkeypatch.setattr(schedule, "prepare", lambda *a: pytest.fail("unexpected build"))
    assert schedule.close(lake, lake, DAY) == PENDING
    assert not schedule.only_margin({**PENDING, "check_issues": ["bad raw coverage"]})
    assert not schedule.only_margin(
        {**PENDING, "run_issues": {"margin_trading": "503"}}
    )


@pytest.mark.parametrize("extra", [{}, {"l1_l2_factors": "missing input"}])
def test_morning_rechecks_26_with_original_source_evidence(lake, monkeypatch, extra):
    original = pending_run(lake, extra=extra)
    symbol = "600036.SH"
    atomic_write_parquet(
        pd.DataFrame({"Symbol": [symbol], "BelongRZRQ": [1], "HqDate": [DAY]}),
        lake / f"2_base_sector/instrument_detail/history/dt={DAY}.parquet",
    )
    frame = pd.DataFrame(
        [[symbol, pd.Timestamp(DAY), *([1.0] * 7)]],
        columns=schedule.margin.MARGIN_COLUMNS,
    )
    monkeypatch.setattr(schedule.margin, "fetch_margin", lambda *a, **k: frame)

    def check(day, root, *, raw_root, report):
        assert day == DAY and root == lake
        assert report["steps"]["reference_pre"] == original["steps"]["reference_pre"]
        assert report["issues"] == extra
        return {
            "delivery_checked": 26,
            "ok": True,
            "counts": {"checked": 26},
            "issues": [],
        }

    monkeypatch.setattr(schedule.job.check_daily, "check", check)
    monkeypatch.setattr(schedule, "close", lambda *a: pytest.fail("unexpected close"))
    result = schedule.execute(lake, lake, MORNING, "margin")
    assert result["backfill"][DAY]["ok"] == (not extra)
    assert schedule.read_run(lake, DAY)["ok"] == (not extra)
    output = partition_path(lake, schedule.margin.MARGIN_REL, DAY)
    assert output.with_name("provenance.json").is_file()
    assert not partition_path(lake, schedule.margin.MARGIN_REL, NEXT).exists()
    latest = json.loads((lake / "_audit/latest.json").read_text())
    assert latest["ok"] == (not extra)
    assert latest["days"][DAY] == result["backfill"][DAY]
    monkeypatch.setattr(
        schedule.margin, "fetch_margin", lambda *a, **k: pytest.fail("refetch")
    )
    assert schedule.backfill(lake, lake, [DAY]) == {}


def test_absent_data_and_mismatched_history_cannot_clear_pending(lake, monkeypatch):
    original = pending_run(lake)
    monkeypatch.setattr(
        schedule.margin, "update_margin", lambda *a: {"available": False}
    )
    result = schedule.execute(lake, lake, MORNING, "margin")
    assert result["status"] == "failed"
    assert result["backfill"][DAY]["status"] == "awaiting publication"
    assert original == schedule.read_run(lake, DAY)
    original["date"] = NEXT
    schedule.job.save_report(lake / f"_audit/run_dt={DAY}.json", original)
    assert "wrong audit" in schedule.backfill(lake, lake, [DAY])[DAY]["error"]
