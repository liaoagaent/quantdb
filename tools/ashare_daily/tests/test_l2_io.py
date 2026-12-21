"""Unit tests for the ashare-collector columnar binary reader."""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ashare_daily.l2_io import MAGIC, read_colbin, read_img, read_tck, summarize_tck  # noqa: E402


def _write_tck_fixture(path: Path) -> None:
    header = {
        "version": 1,
        "kind": "tck",
        "date": 20261221,
        "symbol": "600519.SH",
        "record_count": 2,
        "columns": [
            {"name": "rec_type", "dtype": "u2"},
            {"name": "time_ms", "dtype": "u4"},
            {"name": "price", "dtype": "f8"},
            {"name": "volume_shares", "dtype": "u4"},
            {"name": "channel", "dtype": "u4"},
            {"name": "seq", "dtype": "u4"},
            {"name": "order_type_or_side", "dtype": "u1"},
            {"name": "exec_type_or_side", "dtype": "u1"},
            {"name": "buy_order_id", "dtype": "u4"},
            {"name": "sell_order_id", "dtype": "u4"},
        ],
    }
    hb = json.dumps(header).encode("utf-8")
    with gzip.open(path, "wb") as fh:
        fh.write(MAGIC)
        fh.write(np.asarray([len(hb)], dtype="<u4").tobytes())
        fh.write(hb)
        fh.write(np.asarray([0, 1], dtype="<u2").tobytes())
        fh.write(np.asarray([91500000, 92500000], dtype="<u4").tobytes())
        fh.write(np.asarray([1500.0, 1501.0], dtype="<f8").tobytes())
        fh.write(np.asarray([100, 200], dtype="<u4").tobytes())
        fh.write(np.asarray([1, 1], dtype="<u4").tobytes())
        fh.write(np.asarray([1, 2], dtype="<u4").tobytes())
        fh.write(np.asarray([ord("B"), ord("S")], dtype="u1").tobytes())
        fh.write(np.asarray([ord("B"), ord("0")], dtype="u1").tobytes())
        fh.write(np.asarray([11, 12], dtype="<u4").tobytes())
        fh.write(np.asarray([21, 22], dtype="<u4").tobytes())


def _write_img_fixture(path: Path) -> None:
    header = {
        "version": 1,
        "kind": "img",
        "date": 20261221,
        "symbol": "600519.SH",
        "record_count": 1,
        "columns": [
            {"name": "time_ms", "dtype": "u4"},
            {"name": "last", "dtype": "f8"},
            {"name": "bid_px[10]", "dtype": "f8"},
            {"name": "ask_px[10]", "dtype": "f8"},
            {"name": "bid_vol[10]", "dtype": "u8"},
            {"name": "ask_vol[10]", "dtype": "u8"},
        ],
    }
    hb = json.dumps(header).encode("utf-8")
    with gzip.open(path, "wb") as fh:
        fh.write(MAGIC)
        fh.write(np.asarray([len(hb)], dtype="<u4").tobytes())
        fh.write(hb)
        fh.write(np.asarray([93000000], dtype="<u4").tobytes())
        fh.write(np.asarray([1500.0], dtype="<f8").tobytes())
        fh.write(np.asarray(list(range(10)), dtype="<f8").tobytes())
        fh.write(np.asarray(list(range(10, 20)), dtype="<f8").tobytes())
        fh.write(np.asarray(list(range(100, 110)), dtype="<u8").tobytes())
        fh.write(np.asarray(list(range(200, 210)), dtype="<u8").tobytes())


def test_read_tck(tmp_path: Path) -> None:
    p = tmp_path / "600519.SH.bin.gz"
    _write_tck_fixture(p)
    header, df = read_tck(p)
    assert header["symbol"] == "600519.SH"
    assert len(df) == 2
    assert df["time_ms"].tolist() == [91500000, 92500000]
    assert df["price"].tolist() == [1500.0, 1501.0]
    stats = summarize_tck(df)
    assert stats["order_events"] == 1
    assert stats["trade_records"] == 1
    assert stats["trade_volume_shares"] == 200


def test_read_img(tmp_path: Path) -> None:
    p = tmp_path / "600519.SH.bin.gz"
    _write_img_fixture(p)
    header, df = read_img(p)
    assert header["record_count"] == 1
    assert df["bid_px_1"].tolist() == [0.0]
    assert df["ask_px_10"].tolist() == [19.0]
    assert df["bid_vol_10"].tolist() == [109]
    assert df["ask_vol_1"].tolist() == [200]


def test_bad_magic(tmp_path: Path) -> None:
    p = tmp_path / "bad.bin.gz"
    with gzip.open(p, "wb") as fh:
        fh.write(b"BADMAGIC" + b"\x00" * 8)
    try:
        read_colbin(p)
    except ValueError as exc:
        assert "bad magic" in str(exc)
    else:
        raise AssertionError("expected ValueError")
