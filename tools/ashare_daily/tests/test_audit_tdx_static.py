"""Exercise paired TDX scores against synthetic, read-only reference partitions."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import audit_l1_l2  # noqa: E402
import audit_tdx_static as audit  # noqa: E402

DAY = "20250218"
A, B = "000001.SZ", "600001.SH"
FIELDS = audit.l2.L2_COLUMNS
NULL, ZERO, VALUE, NEW, BOTH = [c for c in FIELDS if c not in audit.l2.INTEGER_COLUMNS][
    :5
]


def _values(symbol):
    values = dict.fromkeys(FIELDS, 1.0 if symbol == A else 2.0)
    if symbol == A:
        values.update({NULL: np.nan, ZERO: 0.0, VALUE: 2.0, NEW: 4.0, BOTH: np.nan})
    return values


def _reference(tmp_path):
    path = audit.partition_path(tmp_path, "6_ml_datasets/l1_l2_factors", DAY)
    path.parent.mkdir(parents=True)
    frame = pd.DataFrame([_values(B), _values(A)])
    audit.l2.align_count_types(frame)
    frame["symbol"] = [B, A]
    frame["date"] = pd.Timestamp(DAY)
    return path, frame


def _result():
    info = {
        "symbol": A,
        "base_sha256": "a" * 64,
        "final_sha256": "b" * 64,
        "edits": "stability@34020",
        "added": 0,
        "removed": 1,
        "reported_removed": 1,
    }
    before, after = _values(A), _values(A)
    before.update({NULL: 7.0, ZERO: -0.0, VALUE: np.nextafter(2.0, 3.0)})
    after.update({VALUE: 3.0, NEW: np.nan})
    return info, before, after


def test_bad_separates_one_sided_nulls_zero_signs_and_single_ulp():
    values = pd.DataFrame(
        {
            "x": [np.nan, np.nan, 3.0, -0.0, 0.0, -0.0, np.nextafter(1.0, 2.0)],
            "y": pd.array([None, 2, None, 0, 1, 2, 3], dtype="Int64"),
        }
    )
    ref = pd.DataFrame(
        {
            "x": [np.nan, 3.0, np.nan, 0.0, -0.0, -0.0, 1.0],
            "y": pd.array([None, None, 2, 0, 1, 2, 3], dtype="Int64"),
        }
    )
    mask = audit._bad(values, ref)
    assert mask.x.tolist() == [False, True, True, True, True, False, True]
    assert mask.y.tolist() == [False, True, True, False, False, False, False]


def test_score_partial_replay_counts_only_selected_rows(tmp_path):
    path, ref = _reference(tmp_path)
    ref.to_parquet(path, index=False)
    raw = path.read_bytes()
    stats, fields, meta = audit.score(tmp_path, DAY, [A, B], [_result()])
    assert stats["reference_sha256"] == hashlib.sha256(raw).hexdigest()
    assert path.read_bytes() == raw
    assert stats["stocks"] == 2 and stats["evaluated"] == 1
    assert stats["changed_symbols"] == 1 and meta.index.tolist() == [A]
    assert stats["removed"] == stats["reported_removed"] == 1
    assert stats["added"] == 0
    assert fields.index.tolist() == list(FIELDS)
    assert stats["before_one_sided_null"] == stats["after_one_sided_null"] == 1
    assert stats["before_signed_zero_diff"] == 1
    assert stats["after_signed_zero_diff"] == 0
    assert stats["before_dtype_diff"] == stats["after_dtype_diff"] == 0
    for k, n in {"before": 3, "after": 2, "fixed": 2, "introduced": 1}.items():
        assert stats[k] == fields[k].sum() == meta.at[A, k] == n
    assert fields.at[NULL, "fixed"] == fields.at[ZERO, "fixed"] == 1
    assert fields.at[VALUE, "before"] == fields.at[VALUE, "after"] == 1
    assert fields.at[VALUE, "fixed"] == fields.at[VALUE, "introduced"] == 0
    assert fields.at[NEW, "introduced"] == 1
    assert fields.at[BOTH, "before"] == fields.at[BOTH, "after"] == 0


def test_empty_candidate_set_keeps_universe_and_all_field_rows(tmp_path, monkeypatch):
    path, ref = _reference(tmp_path)
    ref.to_parquet(path, index=False)
    plan = {"candidates": 0}
    monkeypatch.setattr(audit.tdx_static, "infer", lambda history: ({}, plan))

    def forbidden(*args):
        pytest.fail("An empty candidate replay must not start any workers")

    monkeypatch.setattr(audit.tdx_clock, "session_clocks", forbidden)
    monkeypatch.setattr(audit, "ProcessPoolExecutor", forbidden)
    history = [pd.DataFrame({"symbol": [A, B]})]
    result, rows = audit.replay(tmp_path, history, DAY, 1, False)
    assert result == plan and not rows
    summary, fields, meta = audit.score(tmp_path, DAY, [A, B], rows)
    assert summary["stocks"] == 2 and summary["evaluated"] == 0
    assert meta.empty and len(fields) == 211
    assert not fields.to_numpy().any()
    for k in (
        "before",
        "after",
        "changed_symbols",
        "added",
        "removed",
        "reported_removed",
    ):
        assert summary[k] == 0


@pytest.mark.parametrize(
    "error", ["date", "missing_date", "duplicate", "other", "subset"]
)
def test_score_rejects_invalid_reference_even_with_no_candidates(tmp_path, error):
    path, ref = _reference(tmp_path)
    if error == "date":
        ref.loc[0, "date"] = pd.Timestamp("20250217")
    elif error == "missing_date":
        ref.loc[0, "date"] = pd.NaT
    elif error == "duplicate":
        ref.loc[0, "symbol"] = A
    elif error == "other":
        ref.loc[0, "symbol"] = "600002.SH"
    else:
        ref = ref.iloc[1:]
    ref.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="reference"):
        audit.score(tmp_path, DAY, [A, B], [])


def test_changed_digest_or_duplicate_result_cannot_be_scored(tmp_path, monkeypatch):
    path, ref = _reference(tmp_path)
    ref.to_parquet(path, index=False)
    with pytest.raises(ValueError):
        audit.score(tmp_path, DAY, [A, B], [_result(), _result()])

    def switched(location):
        assert location == path
        location.write_bytes(b"concurrent replacement of synthetic data")
        return ref

    monkeypatch.setattr(audit_l1_l2, "_read_reference", switched)
    with pytest.raises(ValueError, match="reference"):
        audit.score(tmp_path, DAY, [A, B], [_result()])


@pytest.mark.parametrize("full", [False, True])
def test_replay_weights_each_static_repeat_once_and_keeps_all_peers(
    tmp_path, monkeypatch, full
):
    history = [pd.DataFrame({"symbol": [B, A]})]
    proposal = audit.tdx_static.Proposal(
        A,
        0,
        144,
        0,
        False,
        ((34020, False, "stability"), (34080, False, "stability")),
    )
    plan = {"candidates": 1, "peers": 2}
    original = pd.DataFrame(
        {
            "seconds": [33960, 34020, 34080, 34140],
            "price": 10.0,
            "amount": 0.0,
            "volume": 0,
            "_row_source": ["reported", "clock", "reported", "clock"],
        }
    )
    original.attrs.update(
        tdx_phase=0, tdx_wait_phase=0, tdx_delayed=False, tdx_offset_ms=144
    )
    trades = pd.DataFrame({"seconds": [34200]})
    calls = []

    class LocalPool:
        def __init__(self, workers):
            assert workers == 1

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def map(self, fn, tasks, chunksize):
            return map(fn, tasks)

    def clocks(raw, day, peers):
        assert (raw, day, peers) == (tmp_path, DAY, [B, A])
        return {A: "evidence"}

    def frames(tape, img, symbol, evidence):
        assert evidence == ("evidence" if symbol == A else None)
        return original, trades, trades, None, False

    def factors(view, deal, order, symbol):
        assert "_row_source" not in view and deal is trades and order is trades
        calls.append((symbol, view.seconds.tolist()))
        return dict.fromkeys(FIELDS, float(len(view)))

    monkeypatch.setattr(audit, "ProcessPoolExecutor", LocalPool)
    monkeypatch.setattr(
        audit.tdx_static, "infer", lambda history: ({A: proposal}, plan)
    )
    monkeypatch.setattr(audit.tdx_clock, "session_clocks", clocks)
    monkeypatch.setattr(audit.tdx_clock, "factor_frames", frames)
    monkeypatch.setattr(audit.tdx_only, "load_active", lambda *a, **kw: (None, None))
    monkeypatch.setattr(audit.l2, "compute_frames", factors)
    inferred, rows = audit.replay(tmp_path, history, DAY, 1, full)
    assert inferred == plan
    assert [info["symbol"] for info, _, _ in rows] == ([B, A] if full else [A])
    assert original.seconds.tolist() == [33960, 34020, 34080, 34140]
    expected = [(B, original.seconds.tolist())] if full else []
    expected += [(A, original.seconds.tolist()), (A, [33960, 34080, 34140])]
    assert calls == expected
    info, before, after = rows[-1]
    assert before[ZERO] == 4 and after[ZERO] == 3
    assert info["base_sha256"] != info["final_sha256"]
    assert info["edits"] == "stability@34020"
    assert info["removed"] == 1 and info["reported_removed"] == 0
    if full:
        unchanged, old, new = rows[0]
        assert unchanged["base_sha256"] == unchanged["final_sha256"]
        assert not unchanged["edits"] and old == new


@pytest.mark.parametrize("weighted,full", [(False, False), (True, False), (True, True)])
def test_cli_weights_compare_only_incremental_changes_to_static_clock(
    tmp_path, monkeypatch, weighted, full
):
    import json
    from concurrent.futures import ThreadPoolExecutor

    added, untouched = "000002.SZ", "000003.SZ"
    peers = [B, untouched, A, added]
    session = pd.DataFrame({"symbol": peers})
    times = [33960, 34020, 34080, 34140, 46320, 46380, 46440, 46500]
    wait = (34020, False, "stability")
    lunch = (46380, False, "sz_1253")
    calls = []

    def propose(symbol, *slots, native=False):
        return audit.tdx_static.Proposal(
            symbol, 0, 144, 0, False, slots, weight_reported_wait=native
        )

    def infer(history, *, weighted=False):
        assert len(history) == 1 and history[0] is session
        calls.append(weighted)
        # A keeps the old lunch edit but can now suppress a native SZ repeat.
        # B has the same effective proposal in both plans.
        proposals = {A: propose(A, lunch, wait, native=weighted), B: propose(B, wait)}
        if weighted:
            proposals[added] = propose(added, (46380, True, "sz_1253"))
        return proposals, {"candidates": len(proposals)}

    def clocks(raw, day, symbols):
        assert (raw, day, symbols) == (tmp_path, DAY, peers)
        return {}

    def frames(tape, img, symbol, evidence):
        grid = [t for t in times if symbol != added or t != 46380]
        frame = pd.DataFrame(
            {"seconds": grid, "price": 10.0, "volume": 0, "amount": 0.0}
        )
        frame["_row_source"] = "clock"
        if symbol == A:
            frame.loc[frame.seconds.eq(34020), "_row_source"] = "reported"
        frame.attrs.update(
            tdx_phase=0, tdx_wait_phase=0, tdx_delayed=False, tdx_offset_ms=144
        )
        events = pd.DataFrame({"seconds": [34200]})
        return frame, events, events, None, False

    def factors(view, deals, orders, symbol):
        return dict.fromkeys(FIELDS, float(len(view)))

    path = audit.partition_path(tmp_path, "6_ml_datasets/l1_l2_factors", DAY)
    path.parent.mkdir(parents=True)
    ref = pd.DataFrame([dict.fromkeys(FIELDS, n) for n in (7.0, 8.0, 6.0, 8.0)])
    audit.l2.align_count_types(ref)
    ref.assign(symbol=peers, date=pd.Timestamp(DAY)).to_parquet(path, index=False)
    monkeypatch.setattr(audit, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(audit.tdx_static, "read_session", lambda *args: session)
    monkeypatch.setattr(audit.tdx_static, "infer", infer)
    monkeypatch.setattr(audit.tdx_clock, "session_clocks", clocks)
    monkeypatch.setattr(audit.tdx_clock, "factor_frames", frames)
    monkeypatch.setattr(audit.tdx_only, "load_active", lambda *a, **kw: (None, None))
    monkeypatch.setattr(audit.l2, "compute_frames", factors)
    out = tmp_path / "report"
    argv = ["audit", "--raw-root", str(tmp_path), "--data-dir", str(tmp_path)]
    argv += ["--output", str(out), "--workers", "1", "--days", DAY]
    if weighted:
        argv.append("--tdx-static-weights")
    if full:
        argv.append("--full")
    monkeypatch.setattr(sys, "argv", argv)
    assert audit.main() == 0

    report = json.loads((out / f"summary_{DAY}.json").read_text(encoding="utf-8"))
    rows = pd.read_csv(out / f"symbols_{DAY}.tsv", sep="\t", index_col="symbol")
    assert report["scope"] == ("full" if full else "candidates")
    if full:
        assert report["columns"] == report["exact"] == 211
        assert report["cells"] == 4 * 211
        clocks = "".join(f"{s}\t{rows.at[s, 'final_sha256']}\n" for s in sorted(peers))
        assert report["clock_sha256"] == hashlib.sha256(clocks.encode()).hexdigest()
    else:
        assert "exact" not in report and "clock_sha256" not in report
    assert report["evaluated"] == (4 if full else 2)
    assert report["changed_symbols"] == 2
    assert report["before"] == 422 and report["introduced"] == 0
    assert rows.at[A, "final_sha256"] == audit._digest(
        pd.Series([t for t in times if t != 46380 and (not weighted or t != 34020)])
    )
    if not weighted:
        assert calls == [False] and report["plan"] == {"candidates": 2}
        assert rows.index.tolist() == [A, B]
        assert rows.at[A, "base_sha256"] == audit._digest(pd.Series(times))
        assert rows.at[A, "edits"] == "sz_1253@46380"
        assert report["after"] == 211 and report["removed"] == 2
        assert report["added"] == report["reported_removed"] == 0
        return

    assert calls == [False, True]
    assert report["plan"] == {
        "candidates": 3,
        "paired_candidates": 2,
        "baseline": "tdx_static_clock",
    }
    assert rows.index.tolist() == (peers if full else [A, added])
    assert report["after"] == 0 and report["fixed"] == 422
    assert report["added"] == report["removed"] == report["reported_removed"] == 1
    assert rows.at[A, "base_sha256"] == audit._digest(
        pd.Series([t for t in times if t != 46380])
    )
    assert rows.at[A, "edits"] == "stability@34020"
    assert rows.at[added, "edits"] == "sz_1253@46380"
    if full:
        for symbol in (B, untouched):
            assert rows.at[symbol, "base_sha256"] == rows.at[symbol, "final_sha256"]
            assert pd.isna(rows.at[symbol, "edits"])
            assert rows.at[symbol, "before"] == rows.at[symbol, "after"] == 0


@pytest.mark.parametrize("prior", ["20250217", DAY, "20250219", "20250230"])
def test_prior_sessions_are_earlier_and_not_scored(tmp_path, monkeypatch, prior):
    argv = ["audit", "--raw-root", str(tmp_path), "--output", str(tmp_path)]
    argv += ["--tdx-prior-days", prior, "--days", DAY]
    monkeypatch.setattr(sys, "argv", argv)
    reads = []

    def read_session(root, day, workers):
        reads.append(day)
        return day

    def replay(raw, history, day, *args, **kwargs):
        assert history == [prior, DAY] and day == DAY
        return {}, []

    def report(root, out, history, day, *args):
        assert day == DAY
        return {"introduced": 0, "after_dtype_diff": 0}

    monkeypatch.setattr(audit.tdx_static, "read_session", read_session)
    monkeypatch.setattr(audit, "replay", replay)
    monkeypatch.setattr(audit, "report", report)
    if prior == "20250217":
        assert audit.main() == 0 and reads == [prior, DAY]
    else:
        with pytest.raises(SystemExit):
            audit.main()
        assert not reads
