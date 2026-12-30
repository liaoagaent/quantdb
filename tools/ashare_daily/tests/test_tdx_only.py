"""Safety checks for single-source replay and L2 publication."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import build_l2_daily as daily  # noqa: E402
from ashare_daily import tdx_history, tdx_only, tdx_static  # noqa: E402
from ashare_daily.common import shadow_partition_path  # noqa: E402

DAY = "20261221"
ACTIVE, OTHER = "000001.SZ", "600025.SH"


@pytest.mark.parametrize(
    "folder",
    [None, "", "6_ml_datasets/l1_l2_factors", "6_ml_datasets/x/../L1_L2_FACTORS"],
)
def test_shadow_must_be_separate(tmp_path, folder):
    with pytest.raises(ValueError):
        shadow_partition_path(tmp_path / folder if folder else folder, DAY)
    assert (
        shadow_partition_path(tmp_path / "sample", DAY)
        == (tmp_path / "sample" / f"dt={DAY}" / "data.parquet").resolve()
    )


def _inventory(tmp_path):
    root = tmp_path / f"dt={DAY}"
    for kind in ["tck", "img"]:
        (root / kind).mkdir(parents=True)
        (root / kind / f"{ACTIVE}.bin.gz").touch()
    (root / "img" / f"{OTHER}.bin.gz").touch()


def _empty_activity(end=150000000):
    return {"version": 2, "record_count": 2}, {
        "time_ms": np.array([91500000, end]),
        "total_trades": np.zeros(2),
        "total_volume_shares": np.zeros(2),
        "total_amount": np.zeros(2),
        "totals_valid": np.ones((2, 4), dtype=np.uint8),
    }


@pytest.mark.parametrize(
    "clock,quantity,field,allowed",
    [
        (83600000, 0, "", True),
        (91500000, 0, "", False),
        (83600000, 1, "", False),
        (83600000, 0, "garbled", False),
    ],
)
def test_only_empty_preopen_prices_are_unset(clock, quantity, field, allowed):
    row = {
        "record_index": 0,
        "time_status": "explicit",
        "non_contiguous": False,
        "invalid_fields": [[key, field] for key in ("05", "06", "07", "08")],
    }
    header = {"source": {"issues": [row]}, "record_count": 1}
    cols = {
        key: [0]
        for key in ("open", "high", "low", "last", "total_trades", "total_amount")
    }
    cols.update(time_ms=[clock], total_volume_shares=[quantity])
    tdx_only.l2_io._classify_preopen_blanks(header, cols)
    assert header["source"]["issues"] == ([] if allowed else [row])
    assert header["source"].get("preopen_unset", []) == ([row] if allowed else [])


def test_inventory_does_not_assume_missing_means_no_trades(tmp_path, monkeypatch):
    _inventory(tmp_path)
    header, data = _empty_activity()
    monkeypatch.setattr(tdx_only.l2_io, "read_img_arrays", lambda p: (header, data))
    assert tdx_only.inventory(tmp_path, DAY) == ([ACTIVE], [OTHER])
    for key in ("total_trades", "total_amount", "total_volume_shares"):
        data[key][1] = 1
        with pytest.raises(ValueError, match="Incomplete"):
            tdx_only.inventory(tmp_path, DAY)
        data[key][1] = 0
    data["totals_valid"][1, 0] = 0
    with pytest.raises(ValueError, match="Incomplete"):
        tdx_only.inventory(tmp_path, DAY)
    data["totals_valid"][1, 0] = 1
    data["time_ms"][1] = 92900000
    with pytest.raises(ValueError, match="Incomplete"):
        tdx_only.inventory(tmp_path, DAY)
    with pytest.raises(ValueError, match="Incomplete"):
        tdx_only.inventory(tmp_path, DAY, ["000002.SZ"])
    with pytest.raises(ValueError, match="unique"):
        tdx_only.inventory(tmp_path, DAY, [ACTIVE, ACTIVE])


def test_only_confirmed_empty_post_close_subsecond_reset_is_inactive(
    tmp_path, monkeypatch
):
    _inventory(tmp_path)
    issue = {
        "record_index": 2,
        "time_status": "regression",
        "raw_time": "150001",
        "invalid_fields": [],
        "non_contiguous": False,
    }
    header = {"version": 2, "record_count": 4, "source": {"issues": [issue]}}
    data = {
        k: np.zeros(4)
        for k in (
            "total_trades",
            "total_volume_shares",
            "total_amount",
            "open",
            "high",
            "low",
            "total_bid_volume_shares",
            "total_ask_volume_shares",
        )
    }
    for side in ("bid", "ask"):
        data[f"{side}_shares"] = np.zeros((4, 10))
        data[f"{side}_shares_valid"] = np.ones((4, 10), dtype=np.uint8)
    data["totals_valid"] = np.ones((4, 4), dtype=np.uint8)
    data["time_ms"] = np.array(
        [91500000, 150001790, 150001000, 150501789], dtype=np.uint32
    )
    monkeypatch.setattr(tdx_only.l2_io, "read_img_arrays", lambda p: (header, data))

    def accepted():
        return tdx_only.inventory(tmp_path, DAY, require_v2=True)

    assert accepted() == ([ACTIVE], [OTHER])
    for key, invalid in [
        ("record_index", 1),
        ("time_status", "invalid"),
        ("raw_time", "150002"),
        ("non_contiguous", True),
        ("invalid_fields", [["05", "bad"]]),
    ]:
        original = issue[key]
        issue[key] = invalid
        with pytest.raises(ValueError, match="Incomplete"):
            accepted()
        issue[key] = original
    for key, idx, invalid in [
        ("total_trades", 2, 1),
        ("total_amount", 1, 1),
        ("ask_shares", (0, 1), 100),
        ("bid_shares_valid", (2, 1), 0),
        ("totals_valid", (1, 1), 0),
        ("time_ms", 1, 150002000),
        ("time_ms", -1, 150001001),
    ]:
        original = data[key][idx]
        data[key][idx] = invalid
        with pytest.raises(ValueError, match="Incomplete"):
            accepted()
        data[key][idx] = original
    data["time_ms"][1:3] = [145901790, 145901000]
    issue["raw_time"] = "145901"
    with pytest.raises(ValueError, match="Incomplete"):
        accepted()


def test_v2_requirement_also_applies_to_inactive_symbols(tmp_path, monkeypatch):
    _inventory(tmp_path)
    header, data = _empty_activity()
    monkeypatch.setattr(tdx_only.l2_io, "read_img_arrays", lambda p: (header, data))
    assert tdx_only.inventory(tmp_path, DAY, require_v2=True) == ([ACTIVE], [OTHER])
    header["version"] = 1
    with pytest.raises(ValueError, match="expected v2"):
        tdx_only.inventory(tmp_path, DAY, require_v2=True)
    assert tdx_only.inventory(tmp_path, DAY) == ([ACTIVE], [OTHER])


def test_v2_rejects_legacy_input_before_calculation(tmp_path, monkeypatch):
    img = pd.DataFrame({"time_ms": [93000000]})
    img.attrs["header"] = {"version": 1}
    monkeypatch.setattr(tdx_only.l2, "load_raw_for_symbol", lambda *a: (img, img))
    with pytest.raises(ValueError, match="expected v2"):
        tdx_only.load_active(tmp_path, DAY, ACTIVE, require_v2=True)


def _l1_setup(tmp_path, monkeypatch):
    _inventory(tmp_path)
    path = daily.partition_path(tmp_path, "6_ml_datasets/l1_factors", DAY)
    path.parent.mkdir(parents=True)
    path.touch()
    l1 = pd.DataFrame(
        {"symbol": [ACTIVE, OTHER], "volume": [10, 0], "date": pd.Timestamp(DAY)}
    )
    monkeypatch.setattr(pd, "read_parquet", lambda p: l1.copy())
    monkeypatch.setattr(tdx_only.l2_io, "read_img_arrays", lambda p: _empty_activity())
    monkeypatch.setattr(
        daily, "atomic_write_parquet", lambda *args: pytest.fail("Unexpected write")
    )
    return l1


@pytest.mark.parametrize(
    "kwargs", [{"limit": 1}, {"symbols": [ACTIVE]}, {"auction_gap_ms": (1, 50)}]
)
def test_restricted_jobs_never_publish(tmp_path, monkeypatch, kwargs):
    _l1_setup(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="output-dir"):
        daily.build_l2_daily(DAY, root=tmp_path, raw_root=tmp_path, workers=1, **kwargs)


def test_shared_clock_is_v2_shadow_only(tmp_path, monkeypatch):
    args = {
        "root": tmp_path,
        "raw_root": tmp_path,
        "workers": 1,
        "shared_tdx_clock": True,
    }
    with pytest.raises(ValueError, match="output-dir"):
        daily.build_l2_daily(DAY, **args)
    args["output_dir"] = tmp_path / "shadow"
    with pytest.raises(ValueError, match="manual"):
        daily.build_l2_daily(DAY, auction_gap_ms=(1, 2), **args)
    _l1_setup(tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(
        tdx_only,
        "inventory",
        lambda *a, require_v2: calls.append(require_v2) or ([ACTIVE], [OTHER]),
    )
    monkeypatch.setattr(
        tdx_only,
        "load_active",
        lambda *a, require_v2: calls.append(require_v2) or (None, None),
    )
    monkeypatch.setattr(
        daily.tdx_clock, "session_clocks", lambda *a: {ACTIVE: "evidence"}
    )
    monkeypatch.setattr(
        daily.tdx_clock,
        "factor_frames",
        lambda t, i, s, e: (
            calls.append(e)
            or (pd.DataFrame({"_row_source": ["clock"]}), None, None, None, 0)
        ),
    )
    monkeypatch.setattr(
        daily.l2, "compute_frames", lambda *a: dict.fromkeys(daily.l2.L2_COLUMNS, 1.0)
    )
    monkeypatch.setattr(
        daily,
        "atomic_write_parquet",
        lambda df, p: calls.append(df.attrs["shared_tdx_clock"]),
    )
    report = daily.build_l2_daily(DAY, **args)
    assert report["shared_tdx_clock"]
    assert calls == [True, True, "evidence", True]


def test_failures_block_writes_and_preserve_symbol_coverage(tmp_path, monkeypatch):
    l1 = _l1_setup(tmp_path, monkeypatch)
    l1["time"] = l1.date
    l1 = l1.reindex(columns=daily.l1.L1_COLUMNS)
    monkeypatch.setattr(pd, "read_parquet", lambda p: l1.copy())
    args = {"root": tmp_path, "raw_root": tmp_path, "workers": 1}
    l1.loc[1, "volume"] = 1
    with pytest.raises(ValueError, match="activity"):
        daily.build_l2_daily(DAY, **args)
    l1.loc[1, "volume"] = 0
    monkeypatch.setattr(daily.tdx_clock, "session_clocks", lambda *a: {})
    monkeypatch.setattr(
        tdx_static, "scan", lambda *a: pd.DataFrame({"symbol": [ACTIVE]})
    )
    monkeypatch.setattr(tdx_static, "infer", lambda *a, **kw: ({}, {"days": [DAY]}))
    monkeypatch.setattr(tdx_history, "save", lambda *a: tmp_path / "clock")
    monkeypatch.setattr(daily, "_worker", lambda t, **kw: (t[0], None, "decode error"))
    with pytest.raises(RuntimeError, match="decode error"):
        daily.build_l2_daily(DAY, **args)

    def worker(task, *, tdx_static_clock):
        assert tdx_static_clock and task[6]
        row = {**task[1], **dict.fromkeys(daily.l2.L2_COLUMNS, 1.0)}
        row["_tdx_static"] = {"added": 0, "removed": 0, "reported_removed": 0}
        return task[0], row, None

    monkeypatch.setattr(daily, "_worker", worker)
    writes = []
    monkeypatch.setattr(daily, "_publish_once", lambda df, p: writes.append((df, p)))
    report = daily.build_l2_daily(DAY, **args)
    assert len(writes) == 1
    df, path = writes[0]
    assert df.symbol.tolist() == [ACTIVE] and report["no_trade_symbols"] == [OTHER]
    assert df.attrs["l2_source"] == report["l2_source"] == "tdx"
    assert df.attrs["source"] == "self_built_ashare_daily"


def test_collector_errors_do_not_silently_reuse_old_files(tmp_path, monkeypatch):
    _inventory(tmp_path)
    folder = tmp_path / f"dt={DAY}"
    with pytest.raises(RuntimeError, match="fresh"):
        tdx_only.check_collection_failure(folder, None)
    manifest = folder / "manifest.jsonl"
    entry = {
        "status": "partial",
        "symbol": OTHER,
        "kinds": {"tck": {"status": "missing"}, "img": {"status": "ok"}},
    }
    manifest.write_text(json.dumps(entry), encoding="utf-8")
    with pytest.raises(RuntimeError, match="fresh"):
        tdx_only.check_collection_failure(folder, manifest.stat().st_mtime_ns)
    monkeypatch.setattr(tdx_only.l2_io, "read_img_arrays", lambda p: _empty_activity())
    tdx_only.check_collection_failure(folder, None)
    entry["kinds"]["tck"]["status"] = "decode_error"
    manifest.write_text(json.dumps(entry), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Unresolved"):
        tdx_only.check_collection_failure(folder, None)


def test_verifier_checks_missing_sample_members(tmp_path, monkeypatch):
    import audit_tdx_only
    import audit_l1_l2

    ref = pd.DataFrame({"symbol": [ACTIVE, OTHER], "date": pd.Timestamp(DAY)})
    monkeypatch.setattr(audit_l1_l2, "_read_reference", lambda p: ref)
    with pytest.raises(ValueError, match="missing=1"):
        audit_tdx_only.validate(
            pd.DataFrame(index=[ACTIVE]), None, DAY, tmp_path, [ACTIVE, OTHER]
        )


def test_empty_or_non_trade_tape_cannot_produce_an_active_row(monkeypatch):
    tape = pd.DataFrame({"rec_type": [0, 1, 1], "exec_type_or_side": [66, 67, 80]})
    monkeypatch.setattr(
        tdx_only.l2,
        "load_raw_for_symbol",
        lambda *a: (tape, pd.DataFrame({"time_ms": [1]})),
    )
    with pytest.raises(ValueError, match="eligible trades"):
        tdx_only.load_active(None, DAY, ACTIVE)
    tape.drop(tape.index, inplace=True)
    with pytest.raises(ValueError, match="empty"):
        tdx_only.load_active(None, DAY, ACTIVE)
