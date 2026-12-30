"""Measure changes in both directions, including regressions on held-out rows."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import audit_auction_effect as audit  # noqa: E402


def test_score_separates_anchors_and_preserves_single_bit_differences(monkeypatch):
    monkeypatch.setattr(audit.l2, "L2_COLUMNS", ["a", "b"])
    monkeypatch.setattr(audit.l2, "align_count_types", lambda frame: None)
    meta = pd.DataFrame({"anchor": [True, False]}, index=["000001.SZ", "600000.SH"])
    ref = pd.DataFrame({"a": [1.0, 2.0], "b": [np.nan, 3.0]}, index=meta.index)
    before = ref.copy()
    before.iloc[0, 0] = np.nextafter(1.0, 0.0)
    before.iloc[1, 1] = np.nan
    after = ref.copy()
    after.iloc[1, 0] = np.nextafter(2.0, 3.0)
    x = before.to_dict("index")
    y = after.to_dict("index")
    stocks, fields = audit.score(x, y, ref, meta)
    assert stocks.fixed.tolist() == [1, 1]
    assert stocks.introduced.tolist() == [0, 1]
    assert fields.loc[fields.anchor, "fixed"].tolist() == [1, 0]
    assert fields.loc[~fields.anchor, "introduced"].tolist() == [1, 0]
    y.pop("600000.SH")
    with pytest.raises(ValueError, match="Mismatched"):
        audit.score(x, y, ref, meta)


def test_signed_zeros_are_reported_without_rounding(monkeypatch):
    monkeypatch.setattr(audit.l2, "L2_COLUMNS", ["a"])
    monkeypatch.setattr(audit.l2, "align_count_types", lambda frame: None)
    meta = pd.DataFrame({"anchor": [False]}, index=["000001.SZ"])
    ref = pd.DataFrame({"a": [0.0]}, index=meta.index)
    stocks, _ = audit.score({"000001.SZ": {"a": -0.0}}, ref.to_dict("index"), ref, meta)
    assert stocks.fixed.item() == 1


def test_summary_carries_unprobed_symbols_and_rejects_incomplete_pairs(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(audit.l2, "L2_COLUMNS", ["a", "b"])
    day = "20261225"
    base = tmp_path / "base.tsv"
    pd.DataFrame({"source": ["L2", "L2"], "field": ["a", "b"], day: [4, 0]}).to_csv(
        base, sep="\t", index=False
    )
    pairs = pd.DataFrame(
        {
            "day": day,
            "field": ["a", "b", "a", "b"],
            "anchor": [False, False, True, True],
            "tdx_diff": [2, 0, 1, 0],
            "trial_diff": [0, 1, 1, 0],
            "fixed": [2, 0, 0, 0],
            "introduced": [0, 1, 0, 0],
        }
    )
    for name in ("auction", "combined"):
        path = tmp_path / f"{name}_field_{day}.tsv"
        pairs.to_csv(path, sep="\t", index=False)
    out = audit.summarize_trials(base, [day], tmp_path)
    assert out.combined.tolist() == [2, 1]
    assert out.auction_introduced.tolist() == [0, 1]
    pairs.iloc[:-1].to_csv(path, sep="\t", index=False)
    with pytest.raises(ValueError, match="Incomplete"):
        audit.summarize_trials(base, [day], tmp_path)
    extra = pairs.iloc[:1].assign(anchor=None)
    pd.concat([pairs, extra]).to_csv(path, sep="\t", index=False)
    with pytest.raises(ValueError, match="Incomplete"):
        audit.summarize_trials(base, [day], tmp_path)
    for invalid in (None, -1, 1.5):
        pairs.assign(fixed=[invalid, 0, 0, 0]).to_csv(path, sep="\t", index=False)
        with pytest.raises(ValueError, match="integer counts"):
            audit.summarize_trials(base, [day], tmp_path)
    # Balancing opposite errors in the two samples must not hide a bad delta.
    pairs.assign(fixed=[1, 0, 1, 0]).to_csv(path, sep="\t", index=False)
    with pytest.raises(ValueError, match="paired counts"):
        audit.summarize_trials(base, [day], tmp_path)
