"""Offline tests for the 7719 archive. No SDK, credentials or network needed."""

import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import capture_today_tdx as cap  # noqa: E402

DAY = "20261230"
A = "000001.SZ"
B = "600000.SH"


def sample(n=3):
    common = {
        "time_seconds": np.array([12300, 12500, 32400], dtype="<u2")[:n],
        "price": np.array([12.35, 13.56, 12.35])[:n],
        "price_raw": np.array([1235, 1356, 1235], dtype="<i8")[:n],
        "volume": np.array([0, 10000, 888], dtype="<u8")[:n],
        "odd_lot_shares": np.array([13, 0, 33], dtype="<u2")[:n],
    }
    return SimpleNamespace(
        trades=SimpleNamespace(
            **common,
            direction=np.array([0, 1, 2], dtype="u1")[:n],
            buy_order_id=np.array([1000, 101, 105], dtype="<i8")[:n],
            sell_order_id=np.array([10, 11, 12], dtype="<i8")[:n],
        ),
        orders=SimpleNamespace(
            **common,
            action=np.array([66, 83, 67], dtype="u1")[:n],
            side=np.array([66, 83, 66], dtype="u1")[:n],
            order_id=np.array([101, 105, 101], dtype="<u8")[:n],
        ),
    )


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setattr(
        cap, "now", lambda: datetime(2026, 12, 30, 16, tzinfo=cap.SHANGHAI)
    )
    return cap.parse_args(
        [
            "--date",
            DAY,
            "--out-root",
            str(tmp_path),
            "--workers",
            "1",
            "--codes",
            "SZ000001,600000",
            "--retries",
            "0",
            "--credentials",
            "test",
        ]
    )


def test_archive_and_resume(config):
    s = Mock(host="offline")
    s.day.return_value = sample()
    s.init_tail.return_value = (3, 3)
    connect = Mock(return_value=s)
    result = cap.capture(config, connect)
    assert result["ok"] and result["counts"]["saved"] == 2
    connect.assert_called_once_with(credentials="test", timeout_ms=15000)
    assert [c.args[0] for c in s.day.call_args_list] == ["000001", "600000"]
    s.close.assert_called_once()
    folder = config.out_root / f"dt={DAY}" / "symbols" / A
    assert cap.existing(folder, DAY, A)["cancels"] == 1
    for key in cap.FIELDS:
        table = pq.ParquetFile(folder / f"{key}.parquet").read()
        for col, values in vars(getattr(sample(), key)).items():
            restored = table[col].to_numpy()
            assert values.dtype == restored.dtype
            np.testing.assert_array_equal(values, restored)
    assert cap.capture(config, connect)["counts"]["resumed"] == 2
    (folder / "orders.parquet").write_bytes(b"damaged")
    report = cap.capture(config, connect)
    assert not report["ok"] and report["unresolved"] == [A]
    assert report["counts"]["invalid_saved"] == 1
    assert connect.call_count == 1


@pytest.mark.parametrize(("n", "kind"), [(0, "empty"), (2, "partial"), (3, "error")])
def test_incomplete_not_published(config, n, kind):
    config.limit = 1
    s = Mock(host="offline")
    s.day.return_value = sample(n)
    s.init_tail.return_value = (3, 3)
    if n == 3:
        s.day.side_effect = TimeoutError("socket")
    report = cap.capture(config, Mock(return_value=s))
    assert not report["ok"] and report["counts"][kind] == 1
    assert not (config.out_root / f"dt={DAY}" / "symbols" / A).exists()
    s.close.assert_called_once()


def test_login_failure_stops_all_workers_and_redacts(config, capsys):
    config.retries = 2
    config.workers = 2
    connect = Mock(side_effect=ValueError("hidden-credentials"))
    result = cap.capture(config, connect)
    assert not result["ok"] and result["not_attempted"] == 1
    assert result["counts"]["connect_error"] == 1 and connect.call_count == 1
    manifest = config.out_root / f"dt={DAY}" / "manifest.jsonl"
    visible = capsys.readouterr()
    assert "hidden-credentials" not in (
        manifest.read_text() + visible.out + visible.err + str(result)
    )


def test_new_stock_universe_and_date_guard(config, tmp_path):
    config.codes = None
    config.data_dir = tmp_path / "lake"
    for rel, day, names in [
        ("daily_forward", "20261229", [B]),
        ("daily_unadjusted", DAY, ["920001.BJ", A, B]),
    ]:
        path = cap.partition_path(config.data_dir, "1_kline_data/" + rel, day)
        path.parent.mkdir(parents=True)
        pd.DataFrame({"symbol": names}).to_parquet(path)
    assert cap.universe(config) == ([A, B], "1_kline_data/daily_unadjusted")
    config.date = "20261229"
    with pytest.raises(ValueError, match="Shanghai"):
        cap.capture(config, None)


def test_existing_hishf_archive_protected(config):
    path = config.out_root / f"dt={DAY}" / "manifest.jsonl"
    path.parent.mkdir()
    path.write_text("existing")
    with pytest.raises(FileExistsError):
        cap.capture(config, None)
    assert path.read_text() == "existing"


def test_explicit_beijing_list_is_not_silently_discarded(config):
    config.codes = "920001.BJ"
    assert cap.universe(config) == (["920001.BJ"], "explicit")
