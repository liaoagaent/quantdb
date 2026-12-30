"""Point-in-time checks for the daily index constituent history."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ashare_daily import reference_update as ru  # noqa: E402
from ashare_daily.index_weights import (  # noqa: E402
    INDEX_REL_DIR,
    WEIGHT_COLUMNS,
    build_index_weights,
)
from ashare_daily.tushare_api import TushareApiClient  # noqa: E402
from validate_reference_sources import _compare_index_weights  # noqa: E402

CODE = "000300.SH"


def _snapshot(day: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "trade_date": day,
            "con_code": ["000001.SZ", "600036.SH"],
            "index_code": CODE,
            "weight": [40.0, 60.0],
        }
    )


class _Client:
    def __init__(self, day: str = ""):
        self.day = day
        self.raw = _snapshot(day) if day else pd.DataFrame()
        self.calls = 0

    def latest_index_weight(self, code: str, *, as_of: str, refresh: bool):
        assert code == CODE
        self.calls += 1
        return self.raw, self.day


@pytest.fixture
def history(tmp_path, monkeypatch):
    monkeypatch.setattr(ru, "INDEX_CODES", (CODE,))
    path = tmp_path / INDEX_REL_DIR / f"{CODE}.parquet"
    path.parent.mkdir(parents=True)
    old = pd.DataFrame(
        [
            [CODE, "沪深300", "20261126", "000001.SZ", "平安银行", 63.0],
            [CODE, "沪深300", "20261126", "600036.SH", "招商银行", 37.0],
        ],
        columns=WEIGHT_COLUMNS,
    )
    old.to_parquet(path, index=False)
    cal = tmp_path / "2_base_sector/trading_calendar/trading_days.parquet"
    cal.parent.mkdir()
    pd.DataFrame(
        {
            "TradingDate": ["20261126", "20261127", "20261128", "20261130", "20261201"],
            "IsTradingDay": [1, 1, 0, 1, 1],
        }
    ).to_parquet(cal, index=False)
    return path


def test_history_carries_only_until_next_month_end(tmp_path, history):
    client = _Client("20261030")
    report = ru.update_index_weights(tmp_path, "20261127", client=client)
    assert report["indices"][CODE]["source"] == "history_carry"
    assert report["changed"] == [CODE]
    saved = history.read_bytes()
    df = pd.read_parquet(history)
    assert df["Weight"].tolist() == [63, 37, 63, 37]
    assert df["Enddt"].tolist() == ["20261126"] * 2 + ["20261127"] * 2
    blocked = ru.update_index_weights(tmp_path, "20261201", client=client)
    assert blocked["skipped"] == [CODE]
    assert "20261130" in blocked["indices"][CODE]["error"]
    assert history.read_bytes() == saved


def test_rebalance_respects_effective_date_and_keeps_history(tmp_path, history):
    client = _Client("20261130")
    before = pd.read_parquet(history)
    report = ru.update_index_weights(tmp_path, "20261201", client=client)
    assert report["indices"][CODE]["rows_added"] == 6
    df = pd.read_parquet(history)
    pd.testing.assert_frame_equal(df.iloc[:2], before)
    pd.testing.assert_frame_equal(df.dtypes.to_frame(), before.dtypes.to_frame())
    assert df["Enddt"].unique().tolist() == [
        "20261126",
        "20261127",
        "20261130",
        "20261201",
    ]
    assert df["Weight"].tolist() == [63, 37, 63, 37, 40, 60, 40, 60]
    assert df["Name"].tolist() == ["平安银行", "招商银行"] * 4
    again = ru.update_index_weights(tmp_path, "20261201", client=client)
    assert not again["changed"] and not again["skipped"]
    assert client.calls == 1
    match = _compare_index_weights(tmp_path, tmp_path)[CODE]
    assert match["date_matched"] and match["overlap"] == 8
    assert match["max_abs_diff"] == 0


@pytest.mark.parametrize("issue", ["future", "duplicate", "partial", "holiday"])
def test_reject_invalid_data_without_mutating_history(tmp_path, history, issue):
    target = "20261128" if issue == "holiday" else "20261130"
    client = _Client("20261231" if issue == "future" else "20261130")
    if issue == "duplicate":
        client.raw["con_code"] = "600036.SH"
    if issue == "partial":
        client.raw = client.raw.iloc[:1]
    before = history.read_bytes()
    report = ru.update_index_weights(tmp_path, target, client=client)
    assert report["skipped"] == [CODE]
    assert history.read_bytes() == before


def test_standalone_dry_run_and_undated_legacy_snapshot(tmp_path, history):
    before = history.read_bytes()
    report = build_index_weights(
        tmp_path,
        trade_date="20261130",
        client=_Client("20261130"),
        index_codes=(CODE,),
        write=False,
    )
    assert report[CODE]["rows_added"] == 4
    assert history.read_bytes() == before
    df = pd.read_parquet(history, columns=["IndexCode", "Symbol", "Weight"])
    df.to_parquet(history, index=False)
    before = history.read_bytes()
    report = ru.update_index_weights(tmp_path, "20261130", client=_Client("20261130"))
    assert report["skipped"] == [CODE]
    assert history.read_bytes() == before


def test_first_snapshot_uses_dated_schema_without_future_instrument_names(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(ru, "INDEX_CODES", (CODE,))
    path = tmp_path / "2_base_sector/instrument_detail/instrument_list.parquet"
    path.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "Symbol": ["000001.SZ", "600036.SH"],
            "Name": ["平安银行", "未来名称"],
            "HqDate": ["20261130", "20261201"],
        }
    ).to_parquet(path, index=False)
    report = ru.update_index_weights(tmp_path, "20261130", client=_Client("20261130"))
    assert report["changed"] == [CODE]
    df = pd.read_parquet(tmp_path / INDEX_REL_DIR / f"{CODE}.parquet")
    assert df.columns.tolist() == WEIGHT_COLUMNS
    assert df["Name"].iloc[0] == "平安银行"
    assert pd.isna(df["Name"].iloc[1])


def test_comparison_detects_missing_day_and_handles_null_names(tmp_path, history):
    ru.update_index_weights(tmp_path, "20261201", client=_Client("20261130"))
    ref = pd.read_parquet(history)
    ref.loc[0, "Name"] = None
    ref.to_parquet(history, index=False)
    src = ref.loc[ref["Enddt"] != "20261127"].copy()
    src.loc[1, "Name"] = "新名称"
    dst = tmp_path / "sample" / INDEX_REL_DIR / history.name
    dst.parent.mkdir(parents=True)
    src.to_parquet(dst, index=False)
    stats = _compare_index_weights(tmp_path / "sample", tmp_path)[CODE]
    assert stats["missing"] == 2
    assert stats["overlap"] == 6
    assert stats["name_mismatch"] == 1


def test_month_lookup_skips_future_month_end_and_offline_holes(tmp_path, monkeypatch):
    client = TushareApiClient(cache_root=tmp_path, offline=True)
    calls = []

    def lookup(code, start, end, *, refresh):
        assert code == CODE and not refresh
        calls.append((start, end))
        if start == "20261101":
            raise RuntimeError("offline mode: no cached Tushare response")
        return _snapshot("20261231" if start == "20261201" else "20261030")

    monkeypatch.setattr(client, "index_weight", lookup)
    _, day = client.latest_index_weight(CODE, as_of="20261218", refresh=True)
    assert day == "20261030"
    assert calls == [
        ("20261201", "20261231"),
        ("20261101", "20261130"),
        ("20261001", "20261031"),
    ]
