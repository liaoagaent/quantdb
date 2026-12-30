"""Synthetic tests for the local TDX-only history used in daily updates."""

import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ashare_daily import tdx_history as history  # noqa: E402

DAY = "20250106"
NEXT = "20250107"


def _scan(day=DAY):
    return pd.DataFrame(
        {
            "day": day,
            "symbol": ["600001.SH", "000001.SZ"],
            "channel": [1, 2011],
            "step": [30, 60],
            "phase": 0,
            "delayed": 0,
            "offset_ms": 294,
            "offset_min": 290,
            "offset_max": 299,
            "wait_phase": 0,
            "mark": 294,
            "slot": 34020,
            "joint": 294,
            "shift": 0,
            "pulse60": [-1, 3],
            "pulse30": [0, 2],
            "delay_ms": [151, None],
            "terminal_repeat": [True, False],
            "terminal_gap": False,
            "bracketed_count": [2, -1],
            **{i: [True, i % 2 == 0] for i in range(60)},
            "repeat53": False,
            "repeat55": [True, False],
        }
    )


def test_roundtrip_preserves_types_and_integer_minute_columns(tmp_path):
    frame = _scan()
    before = frame.copy()
    path = history.save(tmp_path, DAY, frame)
    assert path == tmp_path / "_tdx_clock_v1" / f"{DAY}.parquet"
    assert pq.read_metadata(path).row_group(0).column(0).compression == "ZSTD"
    pd.testing.assert_frame_equal(frame, before)
    (loaded,) = history.load(tmp_path, NEXT)
    pd.testing.assert_frame_equal(loaded, before)
    assert loaded[53].tolist() == [True, False]
    replacement = frame.assign(pulse30=4, delay_ms=None)
    assert history.save(tmp_path, DAY, replacement) == path
    pd.testing.assert_frame_equal(history.load(tmp_path, NEXT)[0], replacement)


def test_only_open_requested_history_in_order(tmp_path):
    assert history.load(tmp_path, NEXT) == []
    dates = ["20241226", "20241227", "20241230", "20241231", "20250102", "20250103"]
    for day in reversed(dates):
        path = history.save(tmp_path, day, _scan(day))
    # None of these files may be opened, even if it would be convenient to
    # fill a short or incomplete history.
    for day in (dates[0], DAY, NEXT):
        (path.parent / f"{day}.parquet").write_bytes(b"unreadable")
    (path.parent / ".work-in-progress.tmp").touch()
    assert [x.day.iat[0] for x in history.load(tmp_path, DAY)] == dates[-5:]
    assert [x.day.iat[0] for x in history.load(tmp_path, DAY, limit=2)] == dates[-2:]
    assert history.load(tmp_path, DAY, limit=0) == []
    with pytest.raises(ValueError, match="Invalid TDX clock history"):
        history.load(tmp_path, NEXT)


@pytest.mark.parametrize("limit", [-1, 6, 1.0, True])
def test_invalid_limit(tmp_path, limit):
    with pytest.raises(ValueError):
        history.load(tmp_path, DAY, limit=limit)


@pytest.mark.parametrize("day", ["20250230", "2025011", "../abc", 20250101])
def test_invalid_day(tmp_path, day):
    with pytest.raises(ValueError):
        history.save(tmp_path, day, _scan())
    with pytest.raises(ValueError):
        history.load(tmp_path, day)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "malform",
    [
        lambda f: f.iloc[:0],
        lambda f: f.assign(symbol="600001.SH"),
        lambda f: f.assign(symbol="invalid"),
        lambda f: f.assign(day=NEXT),
        lambda f: f.assign(day=pd.Timestamp(DAY)),
        lambda f: f.rename(columns={59: "59"}),
        lambda f: f.drop(columns="terminal_gap"),
        lambda f: f.assign(extra=0),
        lambda f: f.assign(offset_ms=3000),
        lambda f: f.assign(pulse30=0.1),
        lambda f: f.assign(repeat53=1),
        lambda f: f.assign(delay_ms=float("inf")),
        lambda f: f.assign(mark=None),
        lambda f: f.assign(step=30),
    ],
)
def test_invalid_scan_is_not_published(tmp_path, malform):
    with pytest.raises(ValueError):
        history.save(tmp_path, DAY, malform(_scan()))
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("field", [b"source", b"version", b"day", b"rows"])
def test_invalid_provenance_prevents_fallback(tmp_path, field):
    history.save(tmp_path, "20250103", _scan("20250103"))
    path = history.save(tmp_path, DAY, _scan())
    table = pq.read_table(path)
    metadata = {**table.schema.metadata, field: b"wrong"}
    pq.write_table(table.replace_schema_metadata(metadata), path)
    with pytest.raises(ValueError, match="metadata mismatch"):
        history.load(tmp_path, NEXT)


def test_revalidate_columns_on_load(tmp_path):
    path = history.save(tmp_path, DAY, _scan())
    table = pq.read_table(path)
    pq.write_table(table.drop(["phase"]), path)
    with pytest.raises(ValueError, match="schema"):
        history.load(tmp_path, NEXT)


def test_reject_invalid_cache_name(tmp_path):
    path = history.save(tmp_path, DAY, _scan())
    path.rename(path.with_name("20240231.parquet"))
    with pytest.raises(ValueError):
        history.load(tmp_path, NEXT)


def test_interrupted_write_preserves_prior_cache(tmp_path, monkeypatch):
    frame = _scan()
    path = history.save(tmp_path, DAY, frame)

    def fail(table, pending, **kwargs):
        Path(pending).write_bytes(b"partial")
        raise OSError("scan write interrupted")

    monkeypatch.setattr(pq, "write_table", fail)
    with pytest.raises(OSError, match="interrupted"):
        history.save(tmp_path, DAY, frame.assign(pulse30=10))
    assert list(path.parent.iterdir()) == [path]
    pd.testing.assert_frame_equal(history.load(tmp_path, NEXT)[0], frame)
