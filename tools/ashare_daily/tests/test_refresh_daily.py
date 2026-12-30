"""Integration boundaries for scheduled shadow runs and sparse input days."""

import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import refresh_daily as job  # noqa: E402
import run_daily  # noqa: E402
from ashare_daily import l1, readiness  # noqa: E402
from ashare_daily.common import partition_path  # noqa: E402
from ashare_daily.factor_dictionary import base_columns  # noqa: E402

DAY = "20261230"


def put(path, frame):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


def test_closed_sessions_and_unfinished_core(tmp_path):
    put(
        tmp_path / "2_base_sector/trading_calendar/trading_days.parquet",
        pd.DataFrame(
            {
                "TradingDate": ["20261225", "20261226", "20261228", "20261229", DAY],
                "IsTradingDay": [1, 0, 1, 1, 1],
            }
        ),
    )
    now = datetime(2026, 12, 30, 14, 59, tzinfo=job.SHANGHAI)
    core = pd.DataFrame({"symbol": ["000001.SZ"]})
    put(partition_path(tmp_path, readiness.L2, "20261225"), core)
    assert job.plan(tmp_path, now=now) == ["20261228", "20261229"]
    with pytest.raises(ValueError, match="not closed"):
        job.plan(tmp_path, through=DAY, now=now)
    core.attrs["source"] = "self_built_ashare_daily"
    put(partition_path(tmp_path, readiness.L2, "20261229"), core)
    later = now.replace(hour=18)
    assert job.plan(tmp_path, now=later) == ["20261228", "20261229", DAY]
    put(partition_path(tmp_path, readiness.DICTIONARY, "20261229"), core)
    assert job.plan(tmp_path, now=later) == ["20261228", DAY]
    put(partition_path(tmp_path, readiness.L2, "20261228"), core)
    assert job.plan(tmp_path, now=later) == ["20261228", DAY]
    put(partition_path(tmp_path, readiness.DICTIONARY, "20261228"), core)
    assert job.plan(tmp_path, now=later) == [DAY]
    assert job.plan(tmp_path, start="2026-12-26", now=later) == [
        "20261228",
        "20261229",
        DAY,
    ]
    with pytest.raises(ValueError, match="calendar"):
        job.plan(tmp_path, now=later.replace(day=31))


def test_failure_still_refreshes_independent_sources(tmp_path, monkeypatch):
    calls = []

    def references(root, day, *, datasets, **kwargs):
        calls.extend(datasets)
        return {"datasets": {name: {} for name in datasets}}

    def fail(*args, **kwargs):
        raise ValueError("incomplete raw session")

    monkeypatch.setattr(
        run_daily, "update_daily_unadjusted", lambda *a, **k: {"rows": 5500}
    )
    monkeypatch.setattr(run_daily, "update_reference_datasets", references)
    monkeypatch.setattr(run_daily.bd, "build_daily", lambda *a, **k: {})
    monkeypatch.setattr(run_daily.bl2, "build_l2_daily", fail)
    monkeypatch.setattr(run_daily.mu, "update_margin", lambda *a: {"available": False})
    monkeypatch.setattr(
        run_daily.mu,
        "backfill_margin",
        lambda *a, **k: {"20261229": {"error": "timeout"}},
    )
    report = run_daily.run(DAY, root=tmp_path, margin_lookback=3)
    assert not report["ok"]
    assert {"etf_factors", "instrument_detail"}.issubset(calls)
    assert "factor_dictionary" not in calls
    assert "incomplete raw" in report["issues"]["l1_l2_factors"]
    assert report["issues"]["margin_trading_20261229"] == "timeout"
    assert set(report["issues"]) == {
        "factor_dictionary",
        "l1_l2_factors",
        "margin_trading",
        "margin_trading_20261229",
    }


def test_collector_cannot_use_previous_stock_list(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("must not run without target L1")

    monkeypatch.setattr(run_daily, "_collect", fail)
    monkeypatch.setattr(run_daily.bl2, "build_l2_daily", fail)
    report = run_daily.run(
        DAY,
        root=tmp_path,
        collect=True,
        skip_l1=True,
        skip_reference=True,
        skip_margin=True,
    )
    assert not report["ok"] and "target L1" in report["issues"]["l1_l2_factors"]


def test_failed_day_does_not_hide_later_results(tmp_path, monkeypatch):
    def run(day, **kwargs):
        if day != DAY:
            raise ValueError("broken reference")
        return {"date": day, "root": str(tmp_path), "issues": {}, "ok": True}

    monkeypatch.setattr(job.run_daily, "run", run)
    monkeypatch.setattr(
        job.check_daily,
        "check",
        lambda *a, **k: {
            "delivery_checked": 26,
            "counts": {"checked": 26},
            "ok": True,
            "issues": [],
        },
    )
    audit = tmp_path / "audit"
    result = job.refresh(["20261229", DAY], tmp_path, tmp_path / "raw", audit)
    assert not result["ok"] and result["days"][DAY]["ok"]
    assert "broken reference" in result["days"]["20261229"]["run_issues"]["run"]
    assert json.loads((audit / "latest.json").read_text()) == result
    assert len(list(audit.glob("check_dt=*.json"))) == 2


def test_concepts_never_use_future_additions(tmp_path):
    folder = tmp_path / "2_base_sector/sector_concept"
    current = folder / "history/dt=20261230.parquet"
    current.parent.mkdir(parents=True)
    current.touch()
    with pytest.raises(ValueError, match="avoid future data"):
        l1._concept_input(tmp_path, "20261228")
    prior = folder / "baseline/dt=20261225.parquet"
    prior.parent.mkdir()
    prior.touch()
    assert l1._concept_input(tmp_path, "20261228") == prior
    assert l1._concept_input(tmp_path, DAY) == current
    attrs = {
        "source": "self_built_ashare_daily",
        "concept_input": str(prior.relative_to(tmp_path)),
    }
    assert l1.changed_inputs(tmp_path, "20261228", attrs) == []
    assert l1.changed_inputs(tmp_path, DAY, attrs) == ["concept_input"]
    with pytest.raises(ValueError, match="no concept baseline"):
        l1._concept_input(tmp_path, "20261224")


def test_stale_l1_never_replaces_an_existing_core(tmp_path):
    daily = run_daily.bd
    root = tmp_path / "2_base_sector/sector_concept"
    current = root / "history/dt=20261230.parquet"
    current.parent.mkdir(parents=True)
    current.touch()
    original = pd.DataFrame({"symbol": ["000001.SZ"]})
    original.attrs.update(source="self_built_ashare_daily", concept_input="old")
    put(partition_path(tmp_path, readiness.L1, DAY), original)
    put(partition_path(tmp_path, readiness.L2, DAY), original)
    with pytest.raises(ValueError, match="together"):
        daily.build_daily(DAY, root=tmp_path, datasets=["l1"])
    pd.testing.assert_frame_equal(
        pd.read_parquet(partition_path(tmp_path, readiness.L1, DAY)), original
    )


def test_dictionary_checks_all_copied_values_even_if_keys_match(tmp_path):
    base = pd.DataFrame({c: [0, 1] for c in base_columns()})
    base["symbol"] = ["000001.SZ", "600000.SH"]
    base["date"] = pd.Timestamp(DAY)
    put(partition_path(tmp_path, readiness.L2, DAY), base)
    target = base.iloc[::-1].reset_index(drop=True)
    row = {}
    readiness._link_factors(tmp_path, readiness.DICTIONARY, DAY, target, row)
    assert row["core_values_checked"] == 229
    target.loc[0, "flow_net_amount"] = 99
    with pytest.raises(ValueError, match="flow_net_amount"):
        readiness._link_factors(tmp_path, readiness.DICTIONARY, DAY, target, row)


def test_margin_outage_differs_from_not_yet_published(tmp_path):
    report = {
        "date": DAY,
        "root": str(tmp_path),
        "issues": {
            "margin_trading": "awaiting publication",
            "margin_trading_20261229": "timeout",
        },
    }
    name = "2_base_sector/margin_trading"
    result = readiness.inspect_sources(tmp_path, DAY, report=report)
    assert result["datasets"][name]["status"] == "pending"
    assert "margin_trading_20261229: timeout" in result["issues"]
    report["issues"]["margin_trading"] = "connection failed"
    result = readiness.inspect_sources(tmp_path, DAY, report=report)
    assert result["datasets"][name]["status"] == "failed"


def test_shared_raw_staging_excludes_only_beijing(tmp_path):
    from ashare_daily.tdx_only import inventory

    directory = tmp_path / f"dt={DAY}"
    for kind in ("img", "tck"):
        folder = directory / kind
        folder.mkdir(parents=True)
        for sym in ("600000.SH", "000001.SZ"):
            (folder / f"{sym}.bin.gz").touch()
    (directory / "tck/920001.BJ.bin.gz").touch()
    assert inventory(tmp_path, DAY, exclude_bj=True) == (["000001.SZ", "600000.SH"], [])
    with pytest.raises(ValueError, match="920001"):
        inventory(tmp_path, DAY)
    (directory / "tck/000002.SZ.bin.gz").touch()
    with pytest.raises(ValueError, match="000002"):
        inventory(tmp_path, DAY, exclude_bj=True)


def test_complete_staging_avoids_overwriting_shared_manifest(tmp_path, monkeypatch):
    import collect_l2

    raw = tmp_path / "raw"
    for kind in ("tck", "img"):
        folder = raw / f"dt={DAY}" / kind
        folder.mkdir(parents=True)
        (folder / "600000.SH.bin.gz").write_bytes(bytes(32))
    manifest = folder.parent / "manifest.jsonl"
    manifest.write_text("other collector", encoding="utf-8")
    put(
        partition_path(tmp_path, readiness.L1, DAY),
        pd.DataFrame(
            {"symbol": ["600000.SH"], "date": [pd.Timestamp(DAY)], "volume": [100]}
        ),
    )
    calls = []
    monkeypatch.setattr(collect_l2, "main", lambda args: calls.append(args) or 0)
    assert run_daily._collect(tmp_path, raw, DAY, 2)["active"] == 1
    assert not calls and manifest.read_text(encoding="utf-8") == "other collector"
    (folder / "600000.SH.bin.gz").write_bytes(b"")
    assert run_daily._collect(tmp_path, raw, DAY, 2)["returncode"] == 0
    assert len(calls) == 1


def test_selected_event_file_applies_and_requires_today_factor(tmp_path, monkeypatch):
    from ashare_daily import derive, reference_update

    symbol = "000001.SZ"
    previous = "20261229"
    for day in (previous, DAY):
        bars = pd.DataFrame(
            [
                {
                    "symbol": symbol,
                    "time": pd.Timestamp(day),
                    "open": 2.0,
                    "close": 2.0,
                    "low": 2.0,
                    "high": 2.0,
                    "volume": 100,
                    "amount": 200.0,
                }
            ]
        )
        put(partition_path(tmp_path, "1_kline_data/daily_unadjusted", day), bars)
        if day == previous:
            put(partition_path(tmp_path, "1_kline_data/daily_backward", day), bars)

    selected = tmp_path / "gbbq"

    def events(path):
        assert path == selected
        return pd.DataFrame({"Symbol": [symbol], "time": [pd.Timestamp(DAY)]})

    monkeypatch.setattr(reference_update, "_load_gbbq_dividend_cached", events)
    path = tmp_path / f"3_financial_data/dividend_factors/{symbol}.parquet"
    put(path, pd.DataFrame({"time": [pd.Timestamp(previous)], "adj_factor": [3.0]}))
    with pytest.raises(ValueError, match="invalid dividend factor"):
        derive.ensure_adjusted_daily(tmp_path, DAY, gbbq_path=selected)
    put(path, pd.DataFrame({"time": [pd.Timestamp(DAY)], "adj_factor": [4.0]}))
    _, back = derive.ensure_adjusted_daily(tmp_path, DAY, gbbq_path=selected)
    assert back.close.iloc[0] == 8.0
