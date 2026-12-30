"""Synthetic exchange IDs, market-specific messages and report isolation."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import audit_today_events as audit  # noqa: E402


def sample():
    return {
        "rec_type": np.array([0, 0, 0, 1, 1, 1]),
        "exec_type_or_side": np.array([66, 83, 66, 48, 67, 80]),
        "order_type_or_side": np.array([50, 49, 85, 48, 66, 48]),
        "time_ms": np.array(
            [93000100, 93000200, 93000300, 93001090, 93002999, 150500010]
        ),
        "seq": np.array([11, 12, 13, 14, 15, 16]),
        "buy_order_id": np.array([91, 0, 13, 11, 11, 55]),
        "sell_order_id": np.array([0, 12, 0, 12, 0, 56]),
        "price": np.array([12.34, 12.35, 12.36, 12.34, 0.0, 12.34]),
        "volume_shares": np.array([200, 400, 100, 100, 100, 300]),
    }


def test_market_specific_exchange_ids_and_formula_counts():
    out = {"daily_volume": 100}
    sz = audit._tdx(sample(), "SZ", out)
    assert sz[7175]["id"].tolist() == [11, 12, 13]
    assert sz[7170]["id"].tolist() == [11]
    assert sz[7170]["second"].item() == 34202
    assert out["tdx_order_count"] == 3
    assert out["formula_A"] == out["formula_D"] == out["formula_U"] == 1
    assert out["tdx_post_count"] == 1 and out["tdx_post_volume"] == 300
    assert out["tdx_trade_volume"] == 100 and out["tdx_daily_equal"]
    sh = audit._tdx(sample(), "SH", out)
    assert sh[7175]["id"].tolist() == [91, 12, 13]
    assert out["formula_A"] == 3 and out["formula_D"] == 1


def test_trade_post_close_and_order_number_mismatch():
    out = {"daily_volume": 100}
    t = audit._tdx(sample(), "SZ", out)
    common = {
        "dt1": 14,
        "dt56": 34201,
        "dt10": 12.34,
        "dt13": 100,
        "dt74": 11,
        "dt75": 12,
    }
    h = audit._ths([common, {**common, "dt56": 54300}], 7169, 0, out)
    assert out["ths_trade_volume"] == 100 and out["ths_post_volume"] == 100
    assert audit._compare(t[7169], h)["complete_exact"]
    h["buy_id"][0] += 1
    scores = audit._compare(t[7169], h)
    assert scores["paired"] == scores["second_shares_equal"] == 1
    assert scores["exact"] == scores["buy_id_equal"] == 0
    assert not scores["complete_exact"]
    with pytest.raises(ValueError, match="wrong_hd1_day"):
        audit._ths([common], 7169, 86400, out)


def test_cancellation_price_lookup_does_not_change_raw_comparison():
    out = {"daily_volume": 100}
    t = audit._tdx(sample(), "SZ", out)
    h = audit._ths(
        [{"dt37": 11, "dt82": 34202, "dt20": 12.34, "dt13": 100, "dt56": 34200}],
        7170,
        0,
        out,
    )
    stats = audit._compare(t[7170], h, t[7175])
    assert stats["exact"] == stats["price_equal"] == 0
    assert stats["original_exact"] == stats["paired"] == 1
    assert t[7170]["price"][0] == 0


def test_duplicate_ids_are_never_implicitly_paired():
    a = {"id": np.array([0, 7, 7, 9, 10]), "shares": np.ones(5), "second": np.ones(5)}
    b = {"id": np.array([7, 9, 12]), "shares": np.ones(3), "second": np.ones(3)}
    stats = audit._compare(a, b)
    assert stats["tdx_missing_id"] == 1
    assert stats["tdx_duplicate_id_rows"] == 2
    assert stats["paired"] == stats["exact"] == 1
    assert stats["ths_unpaired_unique"] == 2
    assert stats["tdx_unpaired_unique"] == 1
    assert not stats["complete_exact"]


def test_daily_float32_equivalence_is_not_exact():
    stats = {"daily_volume": 2**24}
    audit._volume(stats, "tdx", np.array([2**24, 1]))
    assert stats["tdx_daily_diff"] == 1
    assert stats["tdx_float32_only"] and not stats["tdx_daily_equal"]


def test_post_totals_are_separate_and_require_nonoverlap(monkeypatch, tmp_path):
    def load(folder, entry, midnight, out):
        assert folder == tmp_path / "after_1505"
        out.update(ths_post_count=33, ths_raw_trade_count=33, ths_post_volume=17600)

    monkeypatch.setattr(audit, "_load_ths", load)
    sample = {
        "daily_volume": 1,
        "ths_post_count": 21,
        "ths_post_volume": 7800,
        "tdx_post_count": 54,
        "tdx_post_volume": 25400,
    }
    item = {"status": "ok", "first_sec": 54301, "last_sec": 55400}
    out = sample.copy()
    audit._post(item, tmp_path, 0, out)
    assert out["post_totals_equal"]
    assert out["ths_post_count"] == 21
    audit._post({"status": "empty"}, tmp_path, 0, out)
    assert not out["post_totals_equal"]
    with pytest.raises(ValueError, match="overlapping"):
        audit._post({**item, "first_sec": 54300}, tmp_path, 0, out)
    with pytest.raises(ValueError, match="incomplete"):
        audit._post({"status": "error"}, tmp_path, 0, out)


def test_reports_are_separate_and_gaps_do_not_become_zero(tmp_path):
    day = "20250304"
    universe = tmp_path / "u.csv"
    universe.write_text(
        "symbol,time,volume,active\n000001.SZ,2025-03-04,100,True\n920001.BJ,2025-03-04,800,True\n"
    )
    folder = tmp_path / f"dt={day}"
    folder.mkdir()
    manifest = folder / "manifest.jsonl"
    manifest.write_text(
        json.dumps(
            {"symbol": "000001.SZ", "date": day, "period": 7169, "status": "empty"}
        )
        + '\n{"interrupted"'
    )
    reports = tmp_path / "reports"
    argv = [
        "--date",
        day,
        "--universe",
        str(universe),
        "--workers",
        "1",
        "--tdx-root",
        str(tmp_path),
        "--ths-root",
        str(tmp_path),
        "--output-dir",
        str(reports),
    ]
    for _ in range(2):
        assert audit.main(argv) == 0
    assert len(list(reports.iterdir())) == 2
    for run in reports.iterdir():
        missing = pd.read_csv(run / "gaps.tsv", sep="\t")
        assert set(missing.status) == {"unsupported", "missing", "empty"}
        assert pd.read_csv(run / "matches.tsv", sep="\t").empty
        stats = json.loads((run / "summary.json").read_text())
        assert stats["all_four_streams_available"] == stats["pair_streams"] == 0
        assert stats["symbols_with_gaps"] == 2
