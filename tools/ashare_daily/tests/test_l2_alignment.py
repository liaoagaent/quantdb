"""Source order, integer shares and conservative THS coverage."""

import gzip
import json
import struct
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ashare_daily import l2, l2_io  # noqa: E402
from build_l2_elths import _build_elths_frames, _overlay_elths_on_img  # noqa: E402


def _fixture(
    tmp_path, *, day=20261221, width=10, units="shares", flag=1, symbol="000001.SZ"
):
    file = tmp_path / "dt=20261221" / "img" / "000001.SZ.bin.gz"
    file.parent.mkdir(parents=True, exist_ok=True)
    columns = {}
    for name in l2_io.IMG_SCALAR_COLUMNS:
        kind = "u8" if name == "total_trades" or name.endswith("_shares") else "f8"
        columns[name] = np.zeros(3, dtype=kind)
    columns["time_ms"] = np.array([91500000, 91500000, 91503000], dtype="u4")
    for side in ("bid", "ask"):
        columns[f"{side}_px[10]"] = np.full((3, 10), 10.0)
        columns[f"{side}_vol[10]"] = np.ones((3, 10), dtype="u8")
        columns[f"{side}_shares[{width}]"] = np.full((3, width), 165, dtype="u8")
        columns[f"{side}_shares_valid[10]"] = np.zeros((3, 10), dtype="u1")
    columns[f"bid_shares[{width}]"][0, 0] = 123
    columns["bid_shares_valid[10]"][:, 0] = flag
    columns["totals_valid[4]"] = np.ones((3, 4), dtype="u1")
    header = {
        "version": 2,
        "date": day,
        "symbol": symbol,
        "kind": "img",
        "record_count": 3,
        "units": {
            "bid_vol": "lots",
            "ask_vol": "lots",
            "bid_shares": units,
            "ask_shares": units,
        },
        "columns": [{"name": k, "dtype": v.dtype.str[1:]} for k, v in columns.items()],
    }
    data = json.dumps(header).encode()
    with gzip.open(file, "wb") as stream:
        stream.write(l2_io.MAGIC + struct.pack("<I", len(data)) + data)
        for v in columns.values():
            stream.write(v.tobytes())
    return file


@pytest.mark.parametrize(
    "kwargs",
    [
        {"day": 20261222},
        {"width": 9},
        {"units": "lots"},
        {"flag": 2},
        {"symbol": "600025.SH"},
    ],
)
def test_v2_rejects_inconsistent_inputs(tmp_path, kwargs):
    with pytest.raises(ValueError):
        l2_io.read_img(_fixture(tmp_path, **kwargs))


def _row():
    tz = timezone(timedelta(hours=8))
    ts = int(datetime(2026, 12, 21, 9, 15, tzinfo=tz).timestamp())

    def level(i, price, qty):
        return SimpleNamespace(
            level=i, price=price, shares=qty, valid=price > 0, unit="shares"
        )

    empty = [level(i, 0, 0) for i in range(1, 11)]
    bids, asks = empty.copy(), empty.copy()
    bids[0] = level(1, 10, 101)
    bids[2] = level(3, 10, 166)
    asks[0] = level(1, 10.01, 199)
    asks[1] = level(2, 10, 0)
    return SimpleNamespace(
        code="000001", timestamp=ts, price=10.5, bid_levels=bids, ask_levels=asks
    )


def test_share_priority_and_auction(tmp_path):
    _, img = l2_io.read_img(_fixture(tmp_path))
    tck = pd.DataFrame(columns=l2_io.TCK_COLUMNS)
    stats = {}
    snap, _, _ = _build_elths_frames(tck, img, [_row()], "000001.SZ", stats=stats)
    assert snap.price.tolist() == [0, 0]
    assert snap.bid_vol1.tolist() == [165, 165]
    assert snap.bid_vol2.tolist() == [100, 100]
    assert snap.bid_vol3.tolist() == [166, 100]
    assert snap.ask_vol1.tolist() == [100, 100]
    assert snap.ask_vol2.tolist() == [0, 100]
    assert stats["price_conflicts"] == 1 and stats["protected_levels"] == 1
    assert stats["covered_levels"] == 2 and stats["fallback_levels"] == 38


def test_time_boundaries_and_distinct_multiplicity():
    from audit_l2_alignment import elapsed_ms, profile, time_diff, values

    times = elapsed_ms([92657000, 113003000, 113003001, 150130000, 150130001])
    assert times[0] == 34_017_000
    sessions = profile(times)
    assert [v["rows"] for v in sessions.values()] == [0, 1, 1, 1, 0, 1, 1]
    diff = time_diff([1, 2, 2], [2, 3])
    assert diff["multiplicity"] == [(2, 2, 1)]
    assert diff["only_wind"] == [1] and diff["only_source"] == [3]
    w = pd.DataFrame({"price": [0]}, index=[1])
    assert not values(w, pd.DataFrame())["verified"]


def test_factor_changes_do_not_net_out():
    from audit_l2_alignment import factor_changes

    expected = pd.DataFrame({"value": [1.0, np.nan, 3.0, np.nan]})
    base = pd.DataFrame({"value": [2.0, np.nan, 4.0, np.nan]})
    merged = pd.DataFrame({"value": [1.0, 0.0, 5.0, np.nan]})
    changes = factor_changes(base, merged, expected)
    assert changes.loc["value"].to_dict() == {
        "resolved": 1,
        "introduced": 1,
        "still_different": 1,
    }
    with pytest.raises(ValueError):
        factor_changes(base.iloc[::-1], merged, expected)


def test_empty_wrong_day_and_ambiguous_rows(tmp_path):
    _, img = l2_io.read_img(_fixture(tmp_path))
    tck = pd.DataFrame(columns=l2_io.TCK_COLUMNS)
    snap, _, _ = l2._build_frames(tck, img, "000001.SZ")
    for rows, day in [
        ([], "20261221"),
        ([_row()], "20261222"),
        ([_row(), _row()], "20261221"),
    ]:
        stats = {}
        out = _overlay_elths_on_img(
            snap.copy(), rows, symbol="000001.SZ", date=day, stats=stats
        )
        assert stats["stock_fallback"] == 1
        pd.testing.assert_frame_equal(out, snap)
