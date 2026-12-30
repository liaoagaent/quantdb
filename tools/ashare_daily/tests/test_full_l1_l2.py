"""Exact, full-universe acceptance must not inherit any published factor."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import audit_full_l1_l2 as audit  # noqa: E402
import audit_l1_formulas as formulas  # noqa: E402
import summarize_full_l1_l2 as summary  # noqa: E402

DAY = "20261225"


def frames():
    columns = audit.L1_L2_COLUMNS
    df = pd.DataFrame(1.0, index=range(2), columns=columns)
    df["symbol"] = ["000001.SZ", "600001.SH"]
    df["date"] = pd.Timestamp(DAY)
    second = df.set_index("symbol")[audit.l2.L2_COLUMNS]
    first = df.set_index("symbol").drop(columns=second.columns)
    first["time"] = first.date
    return df, first, second


def test_329_strict_comparison_includes_keys_missing_values_and_signs():
    expected, first, second = frames()
    actual = audit.assemble(first.iloc[::-1], second, [])
    stats = audit.check_all(actual, expected.iloc[::-1], DAY)
    assert stats.exact.sum() == len(stats) == 329
    assert stats.groupby("source").size().to_dict() == {
        "identity": 2,
        "L1": 116,
        "L2": 211,
    }
    actual.loc[0, "ind_dispersion_20"] = np.nextafter(1.0, 2.0)
    actual.loc[0, "micro_qsp_time"] = np.nan
    actual["low"] = actual.low.astype("float32")
    expected.loc[1, "high"] = actual.loc[1, "high"] = np.nan
    expected.loc[1, "flow_net_amount"] = 0.0
    actual.loc[1, "flow_net_amount"] = -0.0
    stats = audit.check_all(actual, expected, DAY)
    assert set(stats.index[~stats.exact]) == {
        "ind_dispersion_20",
        "micro_qsp_time",
        "low",
        "flow_net_amount",
    }
    assert stats.one_sided_null.sum() == 1
    assert stats.signed_zero_diff.sum() == 1


def test_universe_can_exclude_only_verified_zero_volume():
    expected, first, second = frames()
    inactive = [first.index[1]]
    with pytest.raises(ValueError, match="universes"):
        audit.assemble(first, second.iloc[:1], inactive)
    first.loc[inactive, "volume"] = 0
    with pytest.raises(ValueError, match="universes"):
        audit.assemble(first, second.iloc[:1], [])
    actual = audit.assemble(first, second.iloc[:1], inactive)
    with pytest.raises(ValueError, match="universe"):
        audit.check_all(actual, expected, DAY)
    for invalid in (
        expected.drop(columns="date"),
        expected.assign(symbol="000001.SZ"),
        expected.assign(date=pd.NaT),
    ):
        with pytest.raises(ValueError):
            audit.check_all(expected, invalid, DAY)


def test_summary_rechecks_coverage_and_preserves_sign_and_type_errors(tmp_path):
    ref, _, _ = frames()
    ref.loc[0, "open"] = 0.0
    actual = ref.copy()
    actual.loc[0, "open"] = -0.0
    actual["close"] = actual.close.astype(np.float32)
    path = summary.partition_path(tmp_path, "6_ml_datasets/l1_l2_factors", DAY)
    path.parent.mkdir(parents=True)
    ref.to_parquet(path)
    report = audit.check_all(actual, ref, DAY).rename_axis("field").reset_index()
    report = report.assign(
        reference_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        membership_file="test",
        membership_sha256="a" * 64,
        power_runtime="test",
    )
    fields, sessions = summary.summarize(report, [DAY], tmp_path)
    assert fields.different.sum() == 0
    assert fields.index[~fields.all_equal].tolist() == ["open", "close"]
    assert sessions.exact_columns.item() == 327
    assert sessions.signed_zero_diff.item() == sessions.dtype_diff.item() == 1
    with pytest.raises(ValueError, match="dates"):
        summary.summarize(report, [DAY, "20261224"], tmp_path)
    for broken in (
        report.iloc[1:],
        pd.concat([report, report.iloc[:1]]),
        report.assign(exact=True),
        report.assign(rows=1),
        report.assign(different=-1),
        report.assign(source="L1"),
    ):
        with pytest.raises(ValueError):
            summary.summarize(broken, [DAY], tmp_path)
    ref.iloc[:1].to_parquet(path)
    with pytest.raises(ValueError, match="reference file changed"):
        summary.summarize(report, [DAY], tmp_path)


def test_reference_opened_after_both_independent_computations(tmp_path, monkeypatch):
    expected, first, second = frames()
    events = []

    def replay(*args, **kwargs):
        events.append("tdx")
        assert kwargs["shared_tdx_clock"] and kwargs["require_v2"]
        return second, None, []

    def compute(root, day, **kwargs):
        events.append("formula")
        assert kwargs["prev_l1"].empty
        pd.testing.assert_series_equal(kwargs["l2_flow_net"], second.flow_net_amount)
        return first.reset_index()

    def reference(path):
        events.append("compare")
        return expected

    path = tmp_path / "reference.parquet"
    path.write_bytes(b"reference")
    monkeypatch.setattr(audit, "replay", replay)
    monkeypatch.setattr(formulas.l1, "compute_l1_factors", compute)
    monkeypatch.setattr(audit, "_read_reference", reference)
    monkeypatch.setattr(audit, "partition_path", lambda *args: path)
    result = audit.audit_day(tmp_path, tmp_path, DAY, 1)
    assert result.exact.sum() == 329
    assert events == ["tdx", "formula", "compare"]
