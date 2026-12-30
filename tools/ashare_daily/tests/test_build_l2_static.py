"""Pure TDX daily publication and isolated manual clock trials."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import build_l2_daily as daily  # noqa: E402
import collect_l2  # noqa: E402
import run_daily  # noqa: E402
from ashare_daily import tdx_history, tdx_static  # noqa: E402

DAY = "20250218"
PRIOR = ("20250214", "20250217")
A, B, HALTED, PEER = "000001.SZ", "600001.SH", "600002.SH", "600003.SH"


@pytest.fixture
def trial(tmp_path, monkeypatch):
    root, raw, output = tmp_path / "lake", tmp_path / "raw", tmp_path / "trial"
    l1 = daily.partition_path(root, "6_ml_datasets/l1_factors", DAY)
    l1.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "symbol": [B, HALTED, A],
            "date": pd.Timestamp(DAY),
            "volume": [200, 0, 100],
        }
    ).to_parquet(l1, index=False)
    for kind in ("img", "tck"):
        folder = raw / f"dt={DAY}" / kind
        folder.mkdir(parents=True)
        for symbol in [A, B, PEER] + ([HALTED] if kind == "img" else []):
            (folder / f"{symbol}.bin.gz").touch()
    calls = []

    def inactive(path, *, require_v2):
        return require_v2 and path.name == f"{HALTED}.bin.gz"

    def clocks(folder, day, peers):
        assert (folder, day, peers) == (raw, DAY, [A, B, PEER])
        return {B: "evidence"}

    def plan(folder, day, peers, workers, prior_days):
        assert (folder, day, peers, workers) == (raw, DAY, [A, B, PEER], 1)
        calls.append(("plan", prior_days))
        return {B: "shift", PEER: "outside"}, {
            "history": list(prior_days),
            "peers": len(peers),
        }

    def load(folder, day, symbol, *, require_v2):
        assert (folder, day, require_v2) == (raw, DAY, True)
        return symbol, "book"

    def frames(tape, image, symbol, evidence):
        assert tape == symbol and image == "book"
        assert evidence == ("evidence" if symbol == B else None)
        snap = pd.DataFrame({"seconds": [34000, 34030], "_row_source": "reported"})
        return snap, "trades", "orders", None, False

    def apply(snap, deal, order, symbol, proposal):
        assert (deal, order) == ("trades", "orders")
        assert snap["_row_source"].eq("reported").all()
        calls.append(("apply", symbol, proposal))
        if proposal is None:
            return snap, {"added": 0, "removed": 0, "reported_removed": 0}
        assert symbol == B and proposal == "shift"
        return snap.assign(seconds=[34000, 34031]), {
            "added": 1,
            "removed": 1,
            "reported_removed": 1,
        }

    def compute(snap, deal, order, symbol):
        assert "_row_source" not in snap and (deal, order) == ("trades", "orders")
        return dict.fromkeys(daily.l2.L2_COLUMNS, int(snap.seconds.iloc[-1]))

    monkeypatch.setattr(daily.tdx_only, "_inactive_snapshot", inactive)
    monkeypatch.setattr(daily.tdx_only, "load_active", load)
    monkeypatch.setattr(daily.tdx_clock, "session_clocks", clocks)
    monkeypatch.setattr(daily.tdx_clock, "factor_frames", frames)
    monkeypatch.setattr(tdx_static, "plan", plan)
    monkeypatch.setattr(tdx_static, "apply", apply)
    monkeypatch.setattr(daily.l2, "compute_frames", compute)
    options = {
        "root": root,
        "raw_root": raw,
        "output_dir": output,
        "tdx_static_clock": True,
        "workers": 1,
    }
    return options, calls


@pytest.mark.parametrize(
    "flags,mode",
    [
        (["--tdx-static-clock"], "clock"),
        (["--tdx-static-weights"], "weighted"),
        (["--tdx-static-clock", "--tdx-static-weights"], "weighted"),
    ],
)
def test_cli_static_trial_uses_all_peers_and_explicit_history(
    trial, monkeypatch, capsys, flags, mode
):
    args, calls = trial
    if mode == "weighted":
        plan = tdx_static.plan

        def weighted_plan(*args, weighted):
            assert weighted is True
            return plan(*args)

        monkeypatch.setattr(tdx_static, "plan", weighted_plan)
    audit = args["output_dir"] / "audit"
    argv = ["build_l2_daily.py", "--date", DAY, *flags]
    argv += ["--tdx-prior-days", *PRIOR, "--workers", "1", "--audit-dir", str(audit)]
    argv += ["--symbols", f"{B},{A}", "--limit", "1"]
    for key in ["root", "raw_root", "output_dir"]:
        flag = "data-dir" if key == "root" else key.replace("_", "-")
        argv.extend([f"--{flag}", str(args[key])])
    monkeypatch.setattr(sys, "argv", argv)
    assert daily.main() == 0
    report = json.loads(capsys.readouterr().out)
    assert json.loads((audit / f"l2_dt={DAY}.json").read_text()) == report
    assert calls == [("plan", PRIOR), ("apply", B, "shift")]
    assert report["requested"] == report["rows"] == 1
    assert report["no_trade_symbols"] == []
    frame = pd.read_parquet(report["output"])
    assert frame.columns.tolist() == daily.L1_L2_COLUMNS
    assert frame.symbol.tolist() == [B] and frame.volume.tolist() == [200]
    assert frame[daily.l2.L2_COLUMNS[0]].tolist() == [34031]
    for meta in (report, frame.attrs):
        assert meta["source"] == "self_built_ashare_daily"
        assert meta["l2_source"] == "tdx" and meta["shared_tdx_clock"]
        assert "wind_clock" not in meta
        assert meta["tdx_static_clock"] == {
            "mode": mode,
            "plan": {"history": list(PRIOR), "peers": 3},
            "changed_symbols": 1,
            "added": 1,
            "removed": 1,
            "reported_removed": 1,
        }
    assert not (args["root"] / "6_ml_datasets/l1_l2_factors").exists()


def test_default_static_plan_has_no_history_and_no_unrequested_outputs(trial):
    args, calls = trial
    report = daily.build_l2_daily(DAY, **args)
    assert calls == [("plan", ()), ("apply", A, None), ("apply", B, "shift")]
    assert report["no_trade_symbols"] == [HALTED]
    assert report["tdx_static_clock"]["changed_symbols"] == 1
    frame = pd.read_parquet(report["output"])
    assert frame.symbol.tolist() == [A, B]
    assert frame[daily.l2.L2_COLUMNS[0]].tolist() == [34030, 34031]
    assert frame.attrs["tdx_static_clock"] == report["tdx_static_clock"]


@pytest.mark.parametrize("own_l1", [False, True])
def test_daily_uses_cached_tdx_only_and_preserves_already_published_files(
    trial, monkeypatch, own_l1
):
    args, calls = trial
    root, raw = args["root"], args["raw_root"]
    l1 = daily.partition_path(root, "6_ml_datasets/l1_factors", DAY)
    frame = pd.read_parquet(l1)
    frame = pd.concat([frame, frame.iloc[[0]].assign(symbol=PEER)], ignore_index=True)
    frame["time"] = frame.date
    frame = frame.reindex(columns=daily.l1.L1_COLUMNS)
    if own_l1:
        frame.attrs["source"] = "self_built_ashare_daily"
        inst = daily.l1.instrument_path(root, DAY)
        inst.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"Symbol": frame.symbol, "rs_hycode_sim": "ind"}).to_parquet(inst)
    frame.to_parquet(l1, index=False)
    original = l1.read_bytes()
    assert collect_l2.build_universe_from_lake(root, DAY) == sorted(frame.symbol)
    earlier = pd.DataFrame({"day": [PRIOR[1]]})
    today = pd.DataFrame({"day": DAY, "symbol": [A, B, PEER]})

    def load(folder, day):
        assert folder == raw and day == DAY
        return [earlier]

    def infer(history, *, weighted):
        assert weighted and len(history) == 2
        assert history[0] is earlier and history[1] is today
        return {B: "shift"}, {"days": [PRIOR[1], DAY], "wait": {"core": (5, 15)}}

    def save(folder, day, data):
        assert folder == raw and day == DAY and data is today
        return raw / "clock"

    monkeypatch.setattr(tdx_history, "load", load)
    monkeypatch.setattr(tdx_history, "save", save)
    monkeypatch.setattr(tdx_static, "scan", lambda *args: today)
    monkeypatch.setattr(tdx_static, "infer", infer)
    opts = {
        "root": root,
        "raw_root": raw,
        "workers": 1,
        "skip_l1": True,
        "skip_reference": True,
        "skip_margin": True,
    }
    report = run_daily.run(DAY, **opts)
    assert report["ok"]
    built = report["steps"]["l2_factors"]
    path = Path(built["output"])
    assert path == daily.partition_path(root, daily.L2_DATASET, DAY)
    merged = pd.read_parquet(path)
    assert merged.shape == (3, 329) and merged.symbol.tolist() == [A, B, PEER]
    assert merged.attrs["l2_source"] == "tdx"
    assert merged.attrs["tdx_static_clock"]["mode"] == "weighted"
    assert built["tdx_static_clock"]["plan"]["days"] == [PRIOR[1], DAY]
    assert built["tdx_static_clock"]["plan"]["wait"] == {"core": [5, 15]}
    assert merged.attrs["tdx_static_clock"] == built["tdx_static_clock"]
    assert calls == [("apply", A, None), ("apply", B, "shift"), ("apply", PEER, None)]
    assert built["l1_netflow_patch"] is own_l1
    if own_l1:
        assert merged.ind_netflow_rank_20.eq(1).all()
        assert pd.read_parquet(l1).ind_netflow_rank_20.eq(1).all()
    else:
        assert l1.read_bytes() == original
    provenance = path.parent / "provenance.json"
    meta = json.loads(provenance.read_text())
    assert meta["tdx_static_clock"] == built["tdx_static_clock"]
    assert run_daily._sha256(path) == meta["sha256"] == built["sha256"]
    # A weekly replacement may leave a stale self-built sidecar behind.
    merged.attrs.clear()
    merged["flow_net_amount"] = 100
    merged.to_parquet(path, index=False)
    kept = {
        p: p.read_bytes()
        for p in (l1, path, provenance, path.parent / "run_manifest.json")
    }
    with pytest.raises(RuntimeError, match="replaced before provenance"):
        run_daily.write_provenance(
            root, daily.L2_DATASET, DAY, expected_sha256=built["sha256"]
        )
    again = run_daily.run(DAY, collect=True, **opts)
    assert again["steps"]["l2_factors"]["skipped"] and not again["provenance"]
    assert "collect_l2" not in again["steps"]
    assert all(p.read_bytes() == original for p, original in kept.items())
    assert len(calls) == 3


def test_publish_cannot_replace_a_concurrent_official_partition(tmp_path):
    path = tmp_path / "data.parquet"
    path.write_bytes(b"replacement")
    with pytest.raises(FileExistsError):
        daily._publish_once(pd.DataFrame({"value": [42]}), path)
    assert path.read_bytes() == b"replacement" and list(tmp_path.iterdir()) == [path]


def test_production_rejects_truncated_l1_before_scanning(trial):
    args, calls = trial
    opts = {"root": args["root"], "raw_root": args["raw_root"], "workers": 1}
    with pytest.raises(ValueError, match="L1 schema"):
        daily.build_l2_daily(DAY, **opts)
    path = daily.partition_path(args["root"], "6_ml_datasets/l1_factors", DAY)
    frame = pd.read_parquet(path)
    frame["time"] = frame.date
    frame.reindex(columns=daily.l1.L1_COLUMNS).to_parquet(path, index=False)
    with pytest.raises(ValueError, match="missing L1"):
        daily.build_l2_daily(DAY, **opts)
    assert not calls


@pytest.mark.parametrize(
    "days",
    [
        PRIOR[::-1],
        (PRIOR[0], PRIOR[0]),
        (DAY,),
        ("20250219",),
        ("20240230",),
        ("2025021",),
        ("bad-date",),
    ],
)
def test_reject_invalid_history_before_planning(days, tmp_path):
    with pytest.raises(ValueError):
        daily.build_l2_daily(
            DAY, output_dir=tmp_path, tdx_static_clock=True, tdx_prior_days=days
        )


def test_weights_reject_live_audit_directory(tmp_path, monkeypatch):
    audit = tmp_path / "6_ml_datasets" / "trial"
    argv = ["build_l2_daily.py", "--date", DAY, "--tdx-static-weights"]
    argv += ["--audit-dir", str(audit)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(ValueError, match="outside all QuantDB datasets"):
        daily.main()
    assert not audit.exists()


@pytest.mark.parametrize("weighted", [False, True])
def test_static_trial_rejects_mixed_clocks_and_live_output(trial, weighted):
    args, calls = trial
    args.update(tdx_static_clock=not weighted, tdx_static_weights=weighted)
    for invalid in (
        {
            "tdx_static_clock": False,
            "tdx_static_weights": False,
            "tdx_prior_days": PRIOR,
        },
        {"tdx_prior_days": (DAY,)},
        {"wind_clock_root": args["root"] / "wind"},
        {"auction_gap_ms": (1, 2)},
        {"output_dir": None},
        {"output_dir": args["root"]},
        {"output_dir": args["raw_root"]},
        {"output_dir": args["root"] / "6_ml_datasets/l1_l2_factors"},
        {"output_dir": args["root"] / "5_TECHNICAL_DERIVED/valuation"},
    ):
        with pytest.raises(ValueError):
            daily.build_l2_daily(DAY, **{**args, **invalid})
    with pytest.raises(ValueError):
        daily.build_l2_daily("20250230", **args)
    assert not calls and not args["output_dir"].exists()


def test_no_static_fallback_when_an_unrequested_peer_is_missing(trial):
    args, calls = trial
    (args["raw_root"] / f"dt={DAY}/img/{PEER}.bin.gz").unlink()
    with pytest.raises(ValueError, match="Incomplete TDX inputs"):
        daily.build_l2_daily(DAY, symbols=[A], **args)
    assert not calls and not args["output_dir"].exists()


def test_apply_failure_does_not_replace_prior_output(trial, monkeypatch):
    args, _ = trial
    path = daily.shadow_partition_path(args["output_dir"], DAY)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"previous output")

    def fail(*args):
        raise ValueError("clock conflict")

    monkeypatch.setattr(tdx_static, "apply", fail)
    with pytest.raises(RuntimeError, match="clock conflict"):
        daily.build_l2_daily(DAY, **args)
    assert path.read_bytes() == b"previous output"


@pytest.mark.parametrize("active", [True, False])
def test_worker_recomputes_only_the_static_view(tmp_path, monkeypatch, active):
    original = pd.DataFrame(
        {
            "seconds": [33960, 34020, 34080, 34140],
            "_row_source": ["reported", "clock", "reported", "reported"],
            "price": 5.0,
            "volume": 0,
            "amount": 0,
        }
    )
    original.attrs.update(
        tdx_phase=0, tdx_wait_phase=0, tdx_delayed=False, tdx_offset_ms=144
    )
    events = pd.DataFrame({"seconds": [34021 if active else 34200]})
    proposal = tdx_static.Proposal(A, 0, 144, 0, False, ((34020, False, "stability"),))
    monkeypatch.setattr(
        daily.tdx_only, "load_active", lambda *a, **kw: ("tape", "image")
    )
    monkeypatch.setattr(
        daily.tdx_clock,
        "factor_frames",
        lambda *a: (original, events, events, None, False),
    )
    monkeypatch.setattr(
        daily.l2,
        "compute_frames",
        lambda view, *_: dict.fromkeys(daily.l2.L2_COLUMNS, len(view)),
    )
    task = (A, {}, str(tmp_path), DAY, daily.L1_L2_COLUMNS, None, True, None, proposal)
    _, row, error = daily._worker(task, tdx_static_clock=True)
    assert not error
    assert row[daily.l2.L2_COLUMNS[0]] == (4 if active else 3)
    assert row["_tdx_static"]["reported_removed"] == 0
    assert original["_row_source"].tolist() == [
        "reported",
        "clock",
        "reported",
        "reported",
    ]
