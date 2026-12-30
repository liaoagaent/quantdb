"""The phase audit measures event-cut ambiguity without editing raw observations."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import audit_tdx_phase_resolution as phase  # noqa: E402


def test_inclusive_cut_and_both_failing_neighbors():
    marks = 34200000 + np.arange(101, dtype=np.int64) * 3000
    times = np.column_stack([marks + 1190, marks + 1200]).ravel()
    states = np.arange((len(times) + 1) * 3).reshape(-1, 3)
    expected = states[1::2].copy()
    result = phase.resolution(times, states, marks, expected, 1194)
    assert result == {
        "marks": 101,
        "offset_errors": 0,
        "status": "matched",
        "first_ms": 1190,
        "last_ms": 1199,
        "before_errors": 101,
        "after_errors": 101,
    }
    expected[1, 2] += 1
    result = phase.resolution(times, states, marks, expected, 1194)
    assert result == {"marks": 101, "offset_errors": 1, "status": "unresolved"}
    with pytest.raises(ValueError, match="unordered"):
        phase.resolution(times[::-1], states, marks, expected, 1194)
    with pytest.raises(ValueError, match="three"):
        phase.resolution(times, states[:, :2], marks, expected, 1194)


def test_all_raw_timings_frozen_before_wind(tmp_path, monkeypatch):
    path = tmp_path / "inputs_20261221.tsv"
    symbols = ["000001.SZ", "000002.SZ", "000003.SZ"]
    pd.DataFrame({"symbol": symbols, "tck_sha256": "a", "img_sha256": "b"}).to_csv(
        path, sep="\t", index=False
    )
    clocks = [
        SimpleNamespace(symbol=s, step=60, phase=0, offset_ms=ms)
        for s, ms in zip(symbols, [1194, 1194, 1044], strict=True)
    ]
    monkeypatch.setattr(phase, "load_clocks", lambda *_: clocks)
    seen = []

    def raw(_, c, hashes):
        seen.append(c.symbol)
        return {"symbol": c.symbol}

    def absolute(_, day, symbol):
        assert seen == symbols[:2]
        assert day == "20261221"
        return (46380,) if symbol == symbols[0] else ()

    monkeypatch.setattr(phase, "raw_record", raw)
    monkeypatch.setattr(phase, "read_idle", absolute)
    result = phase.audit(tmp_path, tmp_path, tmp_path, "20261221", 1194)
    assert result.wind_1253.tolist() == [1, 0]
