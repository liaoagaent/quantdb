"""The valuation replay must identify missing or inconsistent reference inputs."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import audit_l1_value_order as audit  # noqa: E402


@pytest.fixture
def replay(monkeypatch):
    raw = pd.DataFrame(
        {"fun_ep": [1.0, 2.0, 3.0], "fun_bp": [2.0, 4.0, 6.0]},
        index=pd.Index(["000001.SZ", "600000.SH", "600001.SH"], name="symbol"),
    )
    ref = raw.apply(lambda s: s.clip(*s.quantile([0.01, 0.99]))).reset_index()
    ref["fun_value_zscore"] = [-1.0, 0.0, 1.0]
    combined = ref.iloc[[2, 0]].copy()
    combined["date"] = pd.Timestamp("20261225")
    monkeypatch.setattr(audit, "raw_ratios", lambda *_: raw.copy())
    monkeypatch.setattr(
        audit,
        "_read_reference",
        lambda path: combined if "l1_l2_factors" in path.parts else ref,
    )
    return ref, combined


def test_verify_ratio_inputs_before_scoring(tmp_path, replay):
    ref, _ = replay
    ref.loc[0, "fun_ep"] = np.nextafter(ref.loc[0, "fun_ep"], 2.0)
    assert audit.evaluate(tmp_path, "20261225", False)["status"] == "unmatched_inputs"
    ref.drop(index=0, inplace=True)
    assert audit.evaluate(tmp_path, "20261225", False)["status"] == "missing_reference"


def test_score_combined_after_full_cross_section_and_reject_wrong_date(
    tmp_path, replay
):
    _, merged = replay
    merged.loc[2, "fun_value_zscore"] = np.nextafter(1.0, 2.0)
    out = audit.evaluate(tmp_path, "20261225", True)
    assert out["status"] == "combined" and out["rows"] == 2
    assert out["before"] == out["after"] == 1
    assert out["fixed"] == out["introduced"] == 0
    assert out["max_abs"] == np.spacing(1.0)
    assert audit.evaluate(tmp_path, "20261224", True)["status"] == "unmatched_universe"
