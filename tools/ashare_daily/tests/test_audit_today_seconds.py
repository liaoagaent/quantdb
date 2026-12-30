"""Test Wind timestamp precision with synthetic CSV files only."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import audit_today_seconds as seconds  # noqa: E402

DAY, A, B = "20250218", "000001.SZ", "600001.SH"


@pytest.fixture
def example(tmp_path):
    root = tmp_path / "wind"
    folder = root / A
    folder.mkdir(parents=True)
    pool = tmp_path / "universe.csv"
    pd.DataFrame(
        {
            "symbol": [A, B, "920001.BJ", "600002.SH"],
            "time": "2025-02-18",
            "factor_pool": [True, True, False, True],
            "active": [True, True, True, False],
        }
    ).to_csv(pool, index=False)
    sample = tmp_path / "sample.txt"
    sample.write_text(A, encoding="utf-8-sig")
    io = seconds.audit.wind_io
    quotes = []
    for sec in range(33240, 54061, 60):
        tick = (sec // 3600 * 10000 + sec // 60 % 60 * 100 + sec % 60) * 1000
        row = dict.fromkeys(io.SNAP_COLS, 0)
        row.update(
            wind_code=A, exchange_code=1, trade_date=DAY, time=tick, price=100000
        )
        quotes.append(row)
    pd.DataFrame(quotes).to_csv(folder / "行情.csv", index=False, encoding="gbk")
    pd.DataFrame(
        [
            [A, 1, DAY, 93000500, 8, 0, 0, "B", 100000, 100, 2, 1],
            [A, 1, DAY, 93000520, 9, "C", 0, "", 0, 100, 2, 1],
            [A, 1, DAY, 93000999, 7, 0, 0, "S", 100100, 20, 1, 2],
        ],
        columns=io.DEAL_COLS,
    ).to_csv(folder / "逐笔成交.csv", index=False, encoding="gbk")
    pd.DataFrame(
        [
            [A, 1, DAY, 93000000, 4, 6, "A", "B", 100000, 100],
            [A, 1, DAY, 93000120, 3, 5, "D", "S", 100100, 20],
        ],
        columns=io.ORDER_COLS,
    ).to_csv(folder / "逐笔委托.csv", index=False, encoding="gbk")
    out = tmp_path / "reports"
    args = [
        "--date",
        DAY,
        "--wind-root",
        str(root),
        "--output-dir",
        str(out),
        "--workers",
        "1",
        "--universe",
        str(pool),
        "--symbols-file",
        str(sample),
    ]
    return args, out, folder, sample


def test_only_seconds_change_and_differences_are_exact(example, monkeypatch):
    args, out, _, _ = example
    calls = []
    audit = seconds.audit
    names = [n for n in audit.FIELDS if n not in audit.l2.INTEGER_COLUMNS]

    def compute(quotes, trades, orders, symbol):
        assert symbol == A
        calls.append((quotes, trades, orders))
        values = dict.fromkeys(audit.FIELDS, 0.0)
        if len(calls) == 2:
            values.update(zip(names[:4], [-0.0, np.nan, 1e-16, 0], strict=True))
        return values

    monkeypatch.setattr(audit.l2, "compute_frames", compute)
    assert seconds.main(args) == 0
    first, second = calls
    assert first[0] is second[0]
    assert first[1].deal_id.tolist() == [8, 7]
    assert first[1].index.tolist() == [0, 2]
    assert first[2].exch_order_id.tolist() == [6, 5]
    for old, new in zip(first[1:], second[1:], strict=True):
        pd.testing.assert_frame_equal(new, old.assign(seconds=np.floor(old.seconds)))
        assert new.seconds.tolist() == [34200.0, 34200.0]
        assert old.seconds.iat[-1] > new.seconds.iat[-1]
    (report,) = out.iterdir()
    summary = json.loads((report / "summary.json").read_text(encoding="utf-8"))
    assert summary["compared"] == 1 and not summary["full_pool"]
    assert summary["values"] == 211 and summary["exact_fields"] == 207
    assert summary["trade_changed"] == 2 and summary["order_changed"] == 1
    assert (
        summary["signed_zero_diff"]
        == summary["one_sided_null"]
        == summary["dtype_diff"]
        == 1
    )
    assert summary["unequal"] == 3
    fields = pd.read_csv(report / "changed_fields.tsv", sep="\t")
    assert set(fields.field) == set(names[:4])
    stocks = pd.read_csv(report / "stocks.tsv", sep="\t")
    assert stocks.symbol.tolist() == [A] and stocks.unequal.tolist() == [3]
    assert not list(out.rglob("*.parquet"))


def test_mixed_date_in_filtered_rows_is_an_error(example):
    args, out, folder, _ = example
    path = folder / "逐笔成交.csv"
    path.write_bytes(
        path.read_bytes().replace(b"20250218,93000520", b"20250217,93000520")
    )
    assert seconds.main(args[:-2]) == 1
    (report,) = out.iterdir()
    summary = json.loads((report / "summary.json").read_text(encoding="utf-8"))
    assert summary["missing"] == 2 and not summary["complete"]
    assert summary["compared"] == 0 and summary["full_pool"]
    gaps = pd.read_csv(report / "gaps.tsv", sep="\t")
    assert set(gaps.symbol) == {A, B}
    assert "wrong symbol/date" in gaps.issue.iloc[0]


def test_full_formula_engine_with_whole_seconds_is_unchanged(example):
    args, out, folder, _ = example
    for name in seconds.audit.WIND[1:]:
        path = folder / name
        events = pd.read_csv(path, encoding="gbk")
        events["time"] = events.time // 1000 * 1000
        events.to_csv(path, index=False, encoding="gbk")
    assert seconds.main(args) == 0
    (report,) = out.iterdir()
    summary = json.loads((report / "summary.json").read_text(encoding="utf-8"))
    assert summary["exact_fields"] == 211
    assert summary["trade_changed"] == summary["order_changed"] == 0


@pytest.mark.parametrize("sample", ["", "600002.SH", "920001.BJ", f"{A}\n{A}"])
def test_sample_must_be_unique_and_active(example, sample):
    args, out, _, sample_path = example
    sample_path.write_text(sample)
    with pytest.raises(SystemExit):
        seconds.main(args)
    assert not out.exists()


def test_output_never_touches_inputs_or_production(example):
    args, out, folder, _ = example
    with pytest.raises(ValueError, match="QuantDB"):
        seconds.main([*args, "--output-dir", str(out / "6_ml_datasets")])
    with pytest.raises(SystemExit):
        seconds.main([*args, "--output-dir", str(folder)])
    assert not out.exists()
