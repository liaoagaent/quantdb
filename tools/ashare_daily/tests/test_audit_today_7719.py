"""7719 coverage and exact comparisons with synthetic offline events."""

import json
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import audit_today_7719 as audit  # noqa: E402


def raw():
    trades = {
        "time_seconds": np.array([32400, 32700]),
        "price_raw": np.array([123400, 123400]),
        "price": np.array([12.34, 12.34]),
        "volume": np.array([1, 2], dtype="u8"),
        "odd_lot_shares": np.array([9, 15]),
        "buy_order_id": np.array([100, 200]),
        "sell_order_id": np.array([101, 201]),
    }
    orders = {
        "time_seconds": np.array([12300, 12400, 12404, 12407]),
        "price_raw": np.full(4, 123400),
        "price": np.full(4, 12.34),
        "volume": np.array([3, 2, 1, 0]),
        "odd_lot_shares": np.array([0, 0, 2, 98]),
        "action": np.array([66, 83, 67, 67]),
        "side": np.array([50, 49, 66, 83]),
        "order_id": np.array([100, 101, 100, 101]),
    }
    return trades, orders


def test_time_units_and_unambiguous_actions():
    out = {"daily_volume": 109}
    views = audit._streams(*raw(), out)
    assert views[7169]["second"].tolist() == [54000]
    assert views[audit.POST]["shares"].tolist() == [215]
    assert out["live_daily_equal"] and out["live_post_volume"] == 215
    assert views[7175]["side"].tolist() == [1, 2]
    assert views[7175]["order_type"].tolist() == [50, 49]
    assert views[7170]["shares"].tolist() == [102]
    assert views[7171]["shares"].tolist() == [98]


@pytest.mark.parametrize(
    "field,value",
    [
        ("time_seconds", 65000),
        ("price_raw", 1234),
        ("odd_lot_shares", 100),
        ("action", 72),
    ],
)
def test_invalid_7719_payload(field, value):
    t, o = raw()
    o[field][0] = value
    with pytest.raises(ValueError):
        audit._streams(t, o, {"daily_volume": 109})


def test_trade_pairs_require_both_ids_no_ambiguous_matching():
    keys = audit._pair_key(np.array([7, 7, 7, 0, 2]), np.array([3, 3, 5, 5, 0]))
    a = {"id": keys, "second": np.ones(5), "price": np.ones(5), "shares": np.ones(5)}
    scores = audit._match(a, a)
    assert scores["paired"] == scores["exact"] == 1
    assert scores["live_duplicate"] == scores["live_invalid"] == 2
    assert not scores["complete_exact"]
    zero = {k: v[:0] for k, v in a.items()}
    assert not audit._match(zero, zero)["complete_exact"]
    with pytest.raises(ValueError):
        audit._pair_key(np.array([2**32]), np.array([1]))


def test_stock_matched_but_different_price_tracks_original_order():
    views = audit._streams(*raw(), {"daily_volume": 109})
    cancel = views[7170]
    tck = {**cancel, "price": np.zeros(1)}
    stats = audit._match(cancel, tck, views[7175])
    assert stats["price_equal"] == stats["exact"] == 0
    assert stats["original_exact"] == stats["second_shares_equal"] == 1
    assert json.loads(stats["first_difference"])["price"] == [12.34, 0]
    ths = {**cancel, "created": np.array([33901])}
    stats = audit._match(cancel, ths, views[7175])
    assert stats["exact"] == 1 and stats["original_exact"] == 0


def test_raw_tck_sh_post_and_order_type(tmp_path, monkeypatch):
    path = tmp_path / "tck"
    path.write_bytes(b"offline")
    info = {
        "kind": "tck",
        "date": 20261230,
        "symbol": "600000.SH",
        "record_count": 3,
        "units": {"volume_shares": "shares"},
    }
    cols = {
        "time_ms": np.array([92500000, 150000999, 150500100]),
        "rec_type": np.array([0, 1, 1]),
        "exec_type_or_side": np.array([66, 48, 80]),
        "order_type_or_side": np.array([50, 48, 48]),
        "price": np.full(3, 12.34),
        "seq": np.array([3, 4, 5]),
        "buy_order_id": np.array([100, 100, 200]),
        "sell_order_id": np.array([0, 101, 201]),
        "volume_shares": np.array([300, 109, 215]),
    }
    monkeypatch.setattr(audit.ev.l2_io, "read_colbin", lambda _: (info, cols))
    out = {
        "market": "SH",
        "daily_volume": 109,
        "symbol": "600000.SH",
        "date": "20261230",
    }
    tck = audit._tck(path, out)
    view = audit._streams(*raw(), out)
    assert tck[7175]["id"].tolist() == [100]
    assert audit._match(view[7169], tck[7169])["complete_exact"]
    assert audit._match(view[audit.POST], tck[audit.POST])["complete_exact"]
    with pytest.raises(ValueError, match="identity"):
        audit._tck(path, {**out, "symbol": "600001.SH"})


def test_missing_live_skips_hd1_and_missing_tck_keeps_independent_ths(monkeypatch):
    views = audit._streams(*raw(), {"daily_volume": 109})
    loader = Mock(
        return_value={
            **views[7169],
            "buy_id": np.array([100]),
            "sell_id": np.array([101]),
        }
    )
    monkeypatch.setattr(audit.ev, "_load_ths", loader)
    monkeypatch.setattr(audit, "_live", lambda *_: views)
    entry = {7169: {"status": "ok", "sha256": "abc"}}
    task = ("20261230", "000001.SZ", 109, True, None, None, None, entry)
    out, pairs, gaps = audit._one(task)
    loader.assert_not_called()
    assert not pairs and gaps[0]["source"] == "live"
    out, pairs, gaps = audit._one((*task[:4], Path("offline"), *task[5:]))
    loader.assert_called_once()
    assert len(pairs) == 1 and pairs[0]["complete_exact"]
    assert not out["all_regular_available"] and len(gaps) == 4


def test_missing_files_do_not_count_as_validated(tmp_path):
    path = tmp_path / "universe.csv"
    pd.DataFrame(
        {
            "symbol": ["000001.SZ", "920001.BJ"],
            "time": ["2026-12-30"] * 2,
            "volume": [123, 456],
            "active": [True, True],
        }
    ).to_csv(path, index=False)
    audit.main(
        [
            "--date",
            "20261230",
            "--workers",
            "1",
            "--universe",
            str(path),
            "--tdx-root",
            str(tmp_path),
            "--live-root",
            str(tmp_path),
            "--ths-root",
            str(tmp_path),
            "--output-dir",
            str(tmp_path),
        ]
    )
    report = json.loads(next(tmp_path.glob("*/summary.json")).read_text())
    assert report["live_ok"] == report["all_regular_available"] == 0
    assert report["gaps_by_source"] == {"market": 1, "live": 1}
