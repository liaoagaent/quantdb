"""No market files, official factors or network are involved in these tests."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import audit_today_factors as audit  # noqa: E402

DAY = "20250218"
A, B, PAUSED, OUTSIDE = "000001.SZ", "600001.SH", "600002.SH", "920001.BJ"
F1, F2, F3, F4 = [c for c in audit.FIELDS if c not in audit.l2.INTEGER_COLUMNS][:4]


def test_event_fields_compare_sequence_and_do_not_truncate():
    tdx = pd.DataFrame({"price": [12, 12, 13], "volume": [50, 100, 100]})
    wind = tdx.iloc[[1, 0, 2]]
    result = audit._event_check("trade", tdx, wind, ["price", "volume"])
    assert result["trade_positional_diff"] == result["trade_volume_diff"] == 2
    assert result["trade_price_diff"] == 0
    assert result["trade_tdx_shares"] == result["trade_wind_shares"] == 250
    missing = audit._event_check("trade", tdx, wind.iloc[:2], ["price", "volume"])
    assert missing["trade_wind_rows"] == 2
    assert "trade_positional_diff" not in missing


def _csv(folder, name, columns, records):
    pd.DataFrame(records, columns=columns).to_csv(
        folder / name, index=False, encoding="gbk"
    )


def _wind(folder, symbol):
    folder.mkdir(parents=True)
    step = 60 if symbol == A else 30
    rows = []
    for sec in range(33240, 54061, step):
        if sec == 34020:
            continue
        tick = (sec // 3600 * 10000 + (sec // 60 % 60) * 100 + sec % 60) * 1000
        row = dict.fromkeys(audit.wind_io.SNAP_COLS, 0)
        row.update(
            wind_code=symbol, exchange_code=1, trade_date=DAY, time=tick, price=100000
        )
        rows.append(row)
    _csv(folder, "行情.csv", audit.wind_io.SNAP_COLS, rows)
    _csv(
        folder,
        "逐笔成交.csv",
        audit.wind_io.DEAL_COLS,
        [[symbol, 1, DAY, 93000000, 1, 0, 0, "B", 100000, 100, 2, 1]],
    )
    _csv(
        folder,
        "逐笔委托.csv",
        audit.wind_io.ORDER_COLS,
        [[symbol, 1, DAY, 93000000, 1, 1, "A", "B", 100000, 100]],
    )


@pytest.fixture
def replay(tmp_path, monkeypatch):
    raw, wind, output = (tmp_path / name for name in ("raw", "wind", "reports"))
    universe = tmp_path / "universe.csv"
    pd.DataFrame(
        {
            "symbol": [B, A, PAUSED, OUTSIDE],
            "time": "2025-02-18",
            "active": [True, True, False, True],
            "factor_pool": [True, True, True, False],
        }
    ).to_csv(universe, index=False)
    for s in (A, B):
        for kind in ("tck", "img"):
            path = raw / f"dt={DAY}" / kind / f"{s}.bin.gz"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"synthetic")
        _wind(wind / s, s)
    calls = []

    def prior(root, day, *, limit):
        assert (root, day, limit) == (raw, DAY, 5)
        return [pd.DataFrame({"day": ["20250217"]})]

    def scan(root, day, peers, workers):
        assert (root, day, peers, workers) == (raw, DAY, [A, B], 1)
        calls.append("scan")
        return pd.DataFrame({"symbol": peers, "day": day})

    def infer(history, *, weighted):
        assert weighted and [p.day.iat[0] for p in history] == ["20250217", DAY]
        return {}, {"days": ["20250217", DAY]}

    def load(root, day, symbol, *, require_v2):
        assert require_v2 and (root, day) == (raw, DAY)
        return symbol, "img"

    def frames(tape, img, symbol, evidence):
        assert tape == symbol and img == "img" and evidence == "clock"
        step = 60 if symbol == A else 30
        snap = pd.DataFrame(
            {
                "seconds": range(33240, 54061, step),
                "price": 10.0,
                "volume": 0.0,
                "amount": 0.0,
                "_row_source": "clock",
            }
        )
        return snap, "tdx_deals", "tdx_orders", None, False

    def compute(snap, deal, order, symbol):
        data = dict.fromkeys(audit.FIELDS, 0.0)
        if "wind_code" in snap:
            assert deal.volume.iat[0] == order.volume.iat[0] == 100
            assert deal.price.iat[0] == 10
            calls.append("wind")
        else:
            assert "_row_source" not in snap
            assert (deal, order) == ("tdx_deals", "tdx_orders")
            if snap.seconds.eq(34020).any():
                data.update({F1: -0.0, F2: np.nan, F3: 1e-16})
                calls.append("daily")
            else:
                data[F4] = 1.0
                calls.append("diagnostic")
        return data

    monkeypatch.setattr(audit.tdx_history, "load", prior)
    monkeypatch.setattr(
        audit.tdx_history, "save", lambda *a: pytest.fail("wrote history")
    )
    monkeypatch.setattr(audit.tdx_static, "scan", scan)
    monkeypatch.setattr(audit.tdx_static, "infer", infer)
    monkeypatch.setattr(audit.tdx_only, "load_active", load)
    monkeypatch.setattr(
        audit.tdx_clock,
        "session_clocks",
        lambda r, d, peers: dict.fromkeys(peers, "clock"),
    )
    monkeypatch.setattr(audit.tdx_clock, "factor_frames", frames)
    monkeypatch.setattr(audit.l2, "compute_frames", compute)
    args = [
        "--date",
        DAY,
        "--workers",
        "1",
        "--universe",
        str(universe),
        "--tdx-root",
        str(raw),
        "--output-dir",
        str(output),
        "--wind-root",
        str(wind),
    ]
    return args, calls, output, raw, wind


def _report(output):
    (folder,) = output.iterdir()
    assert not list(folder.glob("*.parquet"))
    return folder, json.loads((folder / "summary.json").read_text(encoding="utf-8"))


def test_all_active_symbols_and_exact_counts(replay):
    args, calls, out, *_ = replay
    assert audit.main(args) == 0
    folder, report = _report(out)
    assert calls == ["scan", "daily", "wind", "daily", "wind"]
    assert report["active"] == report["requested"] == 2
    assert report["full_pool"] and "diagnostic" not in report
    assert report["tdx"]["values"] == 422
    assert report["tdx"]["exact_fields"] == 208
    assert report["tdx"]["unequal"] == 6
    assert report["tdx"]["signed_zero_diff"] == report["tdx"]["one_sided_null"] == 2
    fields = pd.read_csv(folder / "fields.tsv", sep="\t")
    assert len(fields) == 211 and fields.unequal.sum() == 6
    details = pd.read_csv(folder / "details.tsv", sep="\t")
    assert set(details.field) == {F1, F2, F3} and len(details) == 6
    stocks = pd.read_csv(folder / "stocks.tsv", sep="\t")
    assert set(stocks.symbol) == {A, B} and stocks.unequal.sum() == 6


def test_sample_keeps_market_and_separates_static_diagnostic(replay):
    args, calls, out, *_ = replay
    assert audit.main([*args, "--diagnostic", "--symbols", A]) == 0
    _, report = _report(out)
    assert calls == ["scan", "daily", "wind", "diagnostic"]
    assert report["active"] == 2 and report["requested"] == 1
    assert not report["full_pool"]
    assert report["tdx"]["unequal"] == 3
    assert report["diagnostic"]["fixed"] == 3
    assert report["diagnostic"]["introduced"] == report["diagnostic"]["unequal"] == 1


@pytest.mark.parametrize("symbols", [PAUSED, OUTSIDE, f"{A},{A}", ""])
def test_disallow_invalid_samples(replay, symbols):
    args, calls, out, *_ = replay
    with pytest.raises(SystemExit):
        audit.main([*args, "--symbols", symbols])
    assert not calls and not out.exists()


def test_no_implicit_wind_or_dataset_output(replay):
    args, calls, out, *_ = replay
    with pytest.raises(SystemExit):
        audit.main(args[:-2])
    with pytest.raises(SystemExit):
        audit.main([*args[:-1], ""])
    with pytest.raises(ValueError, match="QuantDB"):
        audit.main([*args, "--output-dir", str(out / "6_ml_datasets")])
    assert not calls and not out.exists()


@pytest.mark.parametrize(
    "field,value",
    [("time", "2025-02-17"), ("factor_pool", "bad"), ("active", 1), ("symbol", A)],
)
def test_invalid_universe_fails_before_scan(replay, field, value):
    args, calls, out, *_ = replay
    path = Path(args[args.index("--universe") + 1])
    table = pd.read_csv(path)
    table[field] = value
    table.to_csv(path, index=False)
    with pytest.raises(ValueError):
        audit.main(args)
    assert not calls and not out.exists()


def test_missing_unrequested_tdx_peer_vetoes_plan(replay):
    args, calls, out, raw, _ = replay
    (raw / f"dt={DAY}/tck/{B}.bin.gz").unlink()
    assert audit.main([*args, "--symbols", A]) == 1
    folder, report = _report(out)
    assert report["tdx"]["compared"] == 0 and not calls
    gaps = pd.read_csv(folder / "gaps.tsv", sep="\t")
    assert gaps.symbol.tolist() == [B] and gaps.source.tolist() == ["tdx"]


@pytest.mark.parametrize("name", audit.WIND)
def test_wrong_wind_day_or_missing_input_is_a_gap(replay, name):
    args, calls, out, _, wind = replay
    p = wind / A / name
    p.write_bytes(p.read_bytes().replace(DAY.encode(), b"20250217"))
    assert audit.main([*args, "--diagnostic"]) == 1
    folder, report = _report(out)
    assert not report["tdx"]["complete"] and report["tdx"]["compared"] == 1
    assert report["requested"] == 2 and calls.count("diagnostic") == 1
    gaps = pd.read_csv(folder / "gaps.tsv", sep="\t")
    assert gaps.symbol.tolist() == [A] and gaps.source.tolist() == ["wind"]


def test_missing_wind_folder_is_not_silently_skipped(replay):
    args, _, out, _, wind = replay
    (wind / A / "逐笔委托.csv").unlink()
    assert audit.main(args) == 1
    folder, report = _report(out)
    assert report["tdx"]["compared"] == 1 and report["gaps"] == 1
    assert "逐笔委托.csv" in (folder / "gaps.tsv").read_text(encoding="utf-8")


def test_different_dtypes_are_visible_without_counting_a_value_error(tmp_path):
    same = dict.fromkeys(audit.FIELDS, 1.0)
    records = {A: {"tdx": {**same, F1: 1}, "wind": same}}
    summary = {}
    audit._report(tmp_path, summary, [A], records, [], {}, False)
    assert summary["tdx"]["dtype_diff"] == 1
    assert summary["tdx"]["exact_fields"] == 210
    assert summary["tdx"]["unequal"] == 0
    fields = pd.read_csv(tmp_path / "fields.tsv", sep="\t", index_col="field")
    assert fields.loc[F1, "actual_dtype"] == "int64"
    assert fields.loc[F1, "wind_dtype"] == "float64"


def test_wrong_day_in_filtered_cancel_invalidates_replay(replay):
    args, calls, out, _, wind = replay
    with (wind / A / "逐笔成交.csv").open("a", encoding="gbk") as f:
        f.write(f"{A},1,20250217,93000000,1,C,0,B,0,100,2,1\n")
    assert audit.main([*args, "--symbols", A, "--diagnostic"]) == 1
    _, summary = _report(out)
    assert summary["gaps_by_source"] == {"wind": 1}
    assert summary["diagnostic"]["compared"] == 0
    assert calls == ["scan", "daily"]


def test_diagnostic_failure_keeps_pure_comparison(replay, monkeypatch):
    args, calls, out, *_ = replay

    def fail(*args):
        raise ValueError("Rejected clock")

    monkeypatch.setattr(audit, "sample_static", fail)
    assert audit.main([*args, "--symbols", B, "--diagnostic"]) == 1
    _, summary = _report(out)
    assert summary["gaps_by_source"] == {"diagnostic": 1}
    assert summary["tdx"]["complete"] and not summary["diagnostic"]["complete"]
    assert calls == ["scan", "daily", "wind"]
