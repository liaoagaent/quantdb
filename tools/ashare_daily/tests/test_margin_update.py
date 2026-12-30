"""Offline tests for the Eastmoney T+1 margin delivery path."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import margin_update as mu  # noqa: E402
from ashare_daily.common import atomic_write_parquet, partition_path  # noqa: E402

DAY = "20261229"
BASE = "2_base_sector/instrument_detail"


def _row(symbol="600036.SH", **overrides):
    return {
        "DATE": "2026-12-29 00:00:00",
        "SECUCODE": symbol,
        "RZYE": 123456,
        "RQYL": 67,
        "RZMRE": 30000,
        "RZCHE": 50000,
        "RQCHL": 25,
        "RZJME": -20000,
        "RQJMG": -7,
        **overrides,
    }


def _page(*data, pages=1, count=None):
    return {
        "success": True,
        "result": {
            "data": list(data),
            "pages": pages,
            "count": len(data) if count is None else count,
        },
    }


def _serve(monkeypatch, *responses):
    iterator = iter(responses)

    def get(day, page, timeout):
        assert day == "2026-12-29"
        return next(iterator)

    monkeypatch.setattr(mu, "_fetch_page", get)
    monkeypatch.setattr(mu.time, "sleep", lambda _: None)


def _snapshot(tmp_path, symbols, day=DAY, *, archive=True):
    file = f"history/dt={day}.parquet" if archive else "instrument_list.parquet"
    frame = pd.DataFrame({"Symbol": symbols, "BelongRZRQ": 1, "HqDate": day})
    atomic_write_parquet(frame, tmp_path / BASE / file)


def test_same_day_archive_excludes_funds_and_reuses_partition(tmp_path, monkeypatch):
    _snapshot(tmp_path, ["000001.SZ"], "20261230", archive=False)
    _snapshot(tmp_path, ["600036.SH", "510300.SH"])
    _serve(
        monkeypatch,
        _page(_row(), _row("000001.SZ"), pages=2, count=3),
        _page(_row("510300.SH"), pages=2, count=3),
    )
    report = mu.update_margin(tmp_path, "2026-12-29")
    assert report["rows"] == 1 and report["available"]
    df = pd.read_parquet(report["output"])
    assert list(df) == mu.MARGIN_COLUMNS
    assert df.iloc[0].tolist() == [
        "600036.SH",
        pd.Timestamp(DAY),
        12.35,
        67,
        3,
        5,
        25,
        -2,
        -7,
    ]
    second = mu.update_margin(tmp_path, DAY)
    assert second["available"] and second["skipped"]


@pytest.mark.parametrize(
    "empty",
    [
        {"success": False, "code": 9201, "result": None},
        _page(pages=0),
    ],
)
def test_unpublished_day_writes_nothing(tmp_path, monkeypatch, empty):
    _serve(monkeypatch, empty)
    report = mu.update_margin(tmp_path, DAY)
    assert not report["available"] and not Path(report["output"]).exists()


@pytest.mark.parametrize(
    "pages",
    [
        [{"success": False, "code": 500, "result": None}],
        [_page(_row(), count=2)],
        [_page(_row(), pages=2, count=2), _page(pages=0)],
        [_page(_row(), pages=2, count=2), _page(_row("000001.SZ"), count=3, pages=2)],
        [_page(_row(), pages=2, count=2), _page(_row(), pages=2, count=2)],
        [_page(_row(DATE="2026-12-28 00:00:00"))],
        [_page(_row(RZYE="bad"))],
        [_page(_row(RZYE=float("inf")))],
        [_page(_row("510300.SH"))],
        [_page({"SECUCODE": "600036.SH"})],
    ],
)
def test_bad_payload_cannot_replace_good_file(tmp_path, monkeypatch, pages):
    _serve(monkeypatch, _page(_row()), *pages)
    stored = mu.update_margin(tmp_path, DAY, filter_universe=False)
    file = Path(stored["output"])
    original = file.read_bytes()
    with pytest.raises(ValueError):
        mu.update_margin(tmp_path, DAY, filter_universe=False, force=True)
    assert file.read_bytes() == original


def test_partial_exchange_or_future_eligibility_rejected(tmp_path, monkeypatch):
    _serve(monkeypatch, _page(_row()), _page(_row()))
    _snapshot(tmp_path, ["600036.SH"], "20261230", archive=False)
    with pytest.raises(ValueError, match="instrument date"):
        mu.update_margin(tmp_path, DAY)
    _snapshot(tmp_path, ["600036.SH", "000001.SZ"], archive=False)
    with pytest.raises(ValueError, match="coverage"):
        mu.update_margin(tmp_path, DAY)
    assert not partition_path(tmp_path, mu.MARGIN_REL, DAY).exists()


def test_stale_eligibility_cannot_authorize_a_new_partition(tmp_path, monkeypatch):
    _snapshot(tmp_path, ["600036.SH"], "20261228", archive=False)
    _serve(monkeypatch, _page(_row()))
    with pytest.raises(ValueError, match="instrument date"):
        mu.update_margin(tmp_path, DAY)
    assert not partition_path(tmp_path, mu.MARGIN_REL, DAY).is_file()


def test_invalid_existing_file_is_not_a_success(tmp_path):
    file = partition_path(tmp_path, mu.MARGIN_REL, DAY)
    atomic_write_parquet(pd.DataFrame({"symbol": ["000001.SZ"]}), file)
    with pytest.raises(ValueError, match="malformed"):
        mu.update_margin(tmp_path, DAY)


@pytest.mark.parametrize("missing", ["600036.SH", "000001.SZ", "920001.BJ"])
def test_one_exchange_absent_despite_high_total_coverage(
    tmp_path, monkeypatch, missing
):
    pool = {
        "SH": [f"600{i:03}.SH" for i in range(10)],
        "SZ": [f"000{i:03}.SZ" for i in range(10)],
        "BJ": [f"920{i:03}.BJ" for i in range(10)],
    }
    market = missing.split(".")[1]
    del pool[market]
    covered = [s for symbols in pool.values() for s in symbols]
    _snapshot(tmp_path, [*covered, missing])
    page = _page(*(_row(s) for s in covered))
    _serve(monkeypatch, page, page)
    with pytest.raises(ValueError, match=f"coverage {market} 0/1"):
        mu.update_margin(tmp_path, DAY)
    assert not partition_path(tmp_path, mu.MARGIN_REL, DAY).exists()

    # Explicitly unfiltered research output must not pass a later normal check.
    result = mu.update_margin(tmp_path, DAY, filter_universe=False)
    assert result["available"] and not result["coverage_checked"]
    assert mu.update_margin(tmp_path, DAY, filter_universe=False)["skipped"]
    original = Path(result["output"]).read_bytes()
    with pytest.raises(ValueError, match=f"coverage {market} 0/1"):
        mu.update_margin(tmp_path, DAY)
    atomic_write_parquet(
        pd.DataFrame({"symbol": covered}), partition_path(tmp_path, mu.DAILY_REL, DAY)
    )
    backfill = mu.backfill_margin(tmp_path, "20261230")
    assert f"coverage {market} 0/1" in backfill[DAY]["error"]
    assert Path(result["output"]).read_bytes() == original


def test_market_threshold_inclusive_and_failed_refresh_preserves_file(
    tmp_path, monkeypatch
):
    bj = [f"920{i:03}.BJ" for i in range(10)]
    sh = [f"600{i:03}.SH" for i in range(20)]
    _snapshot(tmp_path, [*sh, *bj])
    _serve(
        monkeypatch,
        _page(*(_row(s) for s in [*sh, *bj[:9]])),
        _page(*(_row(s) for s in [*sh, *bj[:8], "920100.BJ"])),
    )
    result = mu.update_margin(tmp_path, DAY)
    assert result["coverage_checked"] and result["rows"] == 29
    assert mu.update_margin(tmp_path, DAY)["coverage_checked"]
    original = Path(result["output"]).read_bytes()
    with pytest.raises(ValueError, match="coverage BJ 8/10"):
        mu.update_margin(tmp_path, DAY, force=True)
    assert Path(result["output"]).read_bytes() == original


def test_old_partition_cannot_use_future_eligibility(tmp_path, monkeypatch):
    _serve(monkeypatch, _page(_row()))
    mu.update_margin(tmp_path, DAY, filter_universe=False)
    assert not mu.update_margin(tmp_path, DAY)["coverage_checked"]
    _snapshot(tmp_path, ["920001.BJ"], "20261230", archive=False)
    report = mu.update_margin(tmp_path, DAY)
    assert report["skipped"] and not report["coverage_checked"]
    _snapshot(tmp_path, ["920001.BJ"], DAY, archive=False)
    with pytest.raises(ValueError, match="coverage BJ 0/1"):
        mu.update_margin(tmp_path, DAY)


def test_backfill_uses_calendar_window_and_continues_after_failure(
    tmp_path, monkeypatch
):
    calls = []

    def update(root, day):
        calls.append(day)
        if day == "20261225":
            raise TimeoutError("offline")
        return {"date": day, "available": False}

    monkeypatch.setattr(mu, "update_margin", update)
    cal = pd.DataFrame(
        {
            "TradingDate": [
                20261223,
                20261224,
                20261225,
                20261226,
                20261228,
                20261229,
                20261230,
            ],
            "IsTradingDay": [1, 1, 1, 0, 1, 1, 1],
        }
    )
    atomic_write_parquet(
        cal, tmp_path / "2_base_sector/trading_calendar/trading_days.parquet"
    )
    for day in cal.TradingDate.astype(str):
        if day != "20261228":
            atomic_write_parquet(
                pd.DataFrame({"symbol": ["600036.SH"]}),
                partition_path(tmp_path, mu.DAILY_REL, day),
            )
    atomic_write_parquet(
        pd.DataFrame({"symbol": ["600036.SH"]}),
        partition_path(tmp_path, mu.MARGIN_REL, "20261224"),
    )
    result = mu.backfill_margin(tmp_path, "20261230", lookback=4)
    assert calls == list(result) == ["20261225", "20261229"]
    assert "TimeoutError" in result["20261225"]["error"]
    assert result["20261229"] == {"date": "20261229", "available": False}
    assert mu.backfill_margin(tmp_path, "20261230", lookback=0) == {}
    with pytest.raises(ValueError, match="lookback"):
        mu.backfill_margin(tmp_path, "20261230", lookback=-1)


def test_missing_calendar_uses_only_existing_earlier_bars(tmp_path, monkeypatch):
    _snapshot(tmp_path, ["600036.SH"])
    _serve(monkeypatch, _page(_row()))
    for day in [DAY, "20261230"]:
        atomic_write_parquet(
            pd.DataFrame({"symbol": ["600036.SH"]}),
            partition_path(tmp_path, mu.DAILY_REL, day),
        )
    report = mu.backfill_margin(tmp_path, "20261230")
    assert list(report) == [DAY] and report[DAY]["available"]
    assert mu.backfill_margin(tmp_path, "20261230") == {}
