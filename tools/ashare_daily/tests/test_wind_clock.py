"""Boundary and acceptance checks for the Wind static clock."""

import sys
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import audit_wind_clock as audit  # noqa: E402
from ashare_daily.wind_clock import sample_static, wind_times  # noqa: E402


@pytest.mark.parametrize("times", [[34021, 34081], [33960, 33961, 34021, 34081]])
def test_never_drop_first_transition_or_fill_from_future(times):
    frame = pd.DataFrame(
        {
            "seconds": [33959, 33961, 34021, 34081],
            "volume": 0,
            "bid_vol1": [1, 2, 2, 2],
            "_row_source": "reported",
        }
    )
    trial, info = sample_static(frame, np.asarray(times))
    assert trial is frame and not info
    frame["bid_vol1"] = 2
    trial, info = sample_static(frame, np.asarray(times))
    assert info["wait"] == 1
    assert trial.seconds.tolist() == [33959, *times]
    assert trial.bid_vol1.eq(2).all()


@pytest.mark.parametrize(
    "field,value", [("cum_volume", 9), ("ask_vol10", np.nan), ("amount", 1)]
)
def test_any_available_change_or_incomplete_state_blocks_sampling(field, value):
    frame = pd.DataFrame(
        {
            "seconds": [41406, 41466, 41526],
            "volume": 0,
            "cum_volume": 10,
            "ask_vol10": 10,
            "amount": 0,
            "_row_source": "reported",
        }
    )
    frame.loc[1, field] = value
    assert sample_static(frame, np.array([41406, 41526]))[0] is frame


def test_an_earlier_open_slot_requires_a_blank_inferred_book():
    frame = pd.DataFrame(
        {
            "seconds": [33210, 33270, 33310],
            "volume": 0,
            "pre_close": 9.0,
            "bid_vol1": [0, 0, 1],
            "_row_source": ["clock", "clock", "reported"],
        }
    )
    earlier = np.array([33150, 33210, 33270, 33310])
    trial, info = sample_static(frame, earlier)
    assert info["pre"] == 1 and info["pre_reported"] == 0
    assert trial.iloc[0].pre_close == 9.0
    frame.loc[0, "_row_source"] = "reported"
    assert sample_static(frame, earlier)[0] is frame
    frame.loc[0, "_row_source"] = "clock"
    frame["bid_vol1"] = 1
    assert sample_static(frame, earlier)[0] is frame


def _csv(path, times):
    def stamp(sec):
        return (sec // 3600 * 10000 + sec // 60 % 60 * 100 + sec % 60) * 1000

    path.write_text(
        "header\n"
        + "".join(f"000001.SZ,ignored,20261222,{stamp(s)},ignored\n" for s in times)
    )


@pytest.mark.parametrize(
    "start,end",
    [(33960, 34140), (37800, 40200), (41404, 43200), (47700, 51600), (54000, 54003)],
)
def test_sparse_and_incomplete_wind_clock_is_refused(tmp_path, start, end):
    times = list(range(33240, 54061, 60))
    path = tmp_path / "quotes.csv"
    _csv(path, [t for t in times if not start <= t < end])
    with pytest.raises(ValueError, match="Wind"):
        wind_times(path, "000001.SZ", "20261222", check_coverage=True)


def test_exact_audit_rejects_negative_zero_type_change_and_missing_stock(
    tmp_path, monkeypatch
):
    day = "20261224"
    monkeypatch.setattr(audit, "data_dir", lambda: tmp_path)
    path = audit.partition_path(tmp_path, "6_ml_datasets/l1_l2_factors", day)
    path.parent.mkdir(parents=True)
    actual = pd.DataFrame(0.0, index=["000001.SZ"], columns=audit.l2.L2_COLUMNS)
    ref = actual.assign(symbol=actual.index, date=pd.Timestamp(day))
    ref.to_parquet(path, index=False)
    assert audit.validate(actual, day)[0]["exact_columns"] == 211
    actual.iloc[0, 0] = -0.0
    actual[actual.columns[1]] = 1
    actual.iloc[0, 2] = np.nan
    actual.iloc[0, 3] = np.nextafter(0.0, 1.0)
    summary, _ = audit.validate(actual, day)
    assert summary["exact_columns"] == 207
    assert (
        summary["signed_zero_diff"]
        == summary["one_sided_null"]
        == summary["dtype_diff"]
        == 1
    )
    assert summary["different"] == 3
    with pytest.raises(ValueError, match="keys"):
        audit.validate(actual.iloc[:0], day)
    ref.attrs["source"] = "self_built_ashare_daily"
    ref.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="Self-built"):
        audit.validate(actual, day)


def test_historical_gap_cannot_be_broadcast_to_other_sessions(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "audit_wind_clock.py",
            "--session",
            "20261218",
            "a",
            "--session",
            "20261221",
            "b",
            "--legacy-gap-minute",
            "27",
            "--legacy-gap-ms",
            "5",
            "6",
            "--raw-root",
            "raw",
            "--report-dir",
            str(tmp_path),
        ],
    )
    with pytest.raises(SystemExit) as exc:
        audit.main()
    assert exc.value.code == 2
    assert not list(tmp_path.iterdir())


def test_preflight_never_reads_reference_or_runs_factors(monkeypatch, tmp_path):
    day = "20261222"
    for kind in ("tck", "img"):
        folder = tmp_path / f"dt={day}" / kind
        folder.mkdir(parents=True)
        (folder / "000001.SZ.bin.gz").touch()
    wind = tmp_path / "000001.SZ" / "行情.csv"
    wind.parent.mkdir()
    out = tmp_path / "reports"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "audit_wind_clock.py",
            "--session",
            day,
            str(tmp_path),
            "--raw-root",
            str(tmp_path),
            "--check-only",
            "--workers",
            "1",
            "--report-dir",
            str(out),
        ],
    )
    monkeypatch.setattr(audit, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(audit, "replay", lambda *a: pytest.fail("unexpected replay"))
    monkeypatch.setattr(audit, "validate", lambda *a: pytest.fail("unexpected check"))
    assert audit.main() == 1
    _csv(wind, range(33240, 54061, 60))
    assert audit.main() == 0
    report = out / f"coverage_{day}.tsv"
    assert pd.read_csv(report, sep="\t").lunch.tolist() == [89]
    wind.write_bytes(wind.read_bytes().split(b"\n", 1)[1])
    assert audit.main() == 1
    assert "Missing Wind header" in report.read_text(encoding="utf-8")
    assert list(out.iterdir()) == [report]


def test_full_audit_scores_only_after_all_stocks_and_writes_no_factors(
    tmp_path, monkeypatch
):
    day = "20261222"
    active = ["000001.SZ", "600000.SH"]
    out = tmp_path / "audit"
    completed = []
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "audit_wind_clock.py",
            "--session",
            day,
            str(tmp_path),
            "--raw-root",
            str(tmp_path),
            "--workers",
            "1",
            "--report-dir",
            str(out),
        ],
    )
    monkeypatch.setattr(audit, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(audit.tdx_only, "inventory", lambda *a, **kw: (active, []))
    monkeypatch.setattr(audit.tdx_clock, "session_clocks", lambda *a: {})

    def compute(raw, date, symbol, evidence, wind, *, legacy_gap):
        assert date == day and raw == wind == tmp_path
        assert evidence is legacy_gap is None
        completed.append(symbol)
        return {
            "symbol": symbol,
            "tdx_sha256": "a",
            "wind_sha256": "b",
            "clock_sha256": "b",
            "unresolved_ticks": 0,
            "wait": 1,
            "wait_reported": 1,
        }, dict.fromkeys(audit.l2.L2_COLUMNS, 1.0)

    def reference_dir():
        assert completed == active
        return tmp_path

    monkeypatch.setattr(audit.wind_clock, "compute", compute)
    monkeypatch.setattr(audit, "data_dir", reference_dir)
    ref = pd.DataFrame(1.0, index=active, columns=audit.l2.L2_COLUMNS)
    audit.l2.align_count_types(ref)
    path = audit.partition_path(tmp_path, "6_ml_datasets/l1_l2_factors", day)
    path.parent.mkdir(parents=True)
    ref.assign(symbol=ref.index, date=pd.Timestamp(day)).to_parquet(path, index=False)
    original = path.read_bytes()
    assert audit.main() == 0
    summary = json.loads((out / f"summary_{day}.json").read_text())
    assert summary["exact_columns"] == 211
    assert summary["values"] == 422 and summary["lunch"] == 0
    assert summary["changed_symbols"] == summary["wait_reported"] == 2
    assert summary["wind_sha256"] == summary["clock_sha256"] != summary["tdx_sha256"]
    assert not list(out.glob("*.parquet"))
    assert path.read_bytes() == original
