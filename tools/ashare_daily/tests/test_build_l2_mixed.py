"""Mixed static sampling must remain independent from the TDX daily output."""

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import build_l2_daily as daily  # noqa: E402
from ashare_daily import wind_clock  # noqa: E402

DAY = "20250218"
A, B, HALTED = "000001.SZ", "600001.SH", "600002.SH"


def _hash(value):
    return hashlib.sha256(value.encode()).hexdigest()


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    lake = tmp_path / "lake"
    raw = tmp_path / "raw"
    l1 = daily.partition_path(lake, "6_ml_datasets/l1_factors", DAY)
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
        for symbol in [A, B, HALTED] if kind == "img" else [A, B]:
            (folder / f"{symbol}.bin.gz").touch()

    def inactive(path, *, require_v2):
        assert require_v2 and path.name == f"{HALTED}.bin.gz"
        return True

    def clocks(root, day, peers):
        assert (root, day, peers) == (raw, DAY, [A, B])
        return {B: "peer evidence"}

    monkeypatch.setattr(daily.tdx_only, "_inactive_snapshot", inactive)
    monkeypatch.setattr(daily.tdx_clock, "session_clocks", clocks)
    return {
        "root": lake,
        "raw_root": raw,
        "wind_clock_root": tmp_path / "wind",
        "output_dir": tmp_path / "trial",
        "workers": 1,
    }


def _compute(raw_root, day, symbol, evidence, wind_root):
    assert day == DAY and symbol in (A, B)
    assert raw_root.name == "raw" and wind_root.name == "wind"
    assert evidence == ("peer evidence" if symbol == B else None)
    info = {
        "clock_sha256": _hash("clock" + symbol),
        "wind_sha256": _hash("wind" + symbol),
        "tdx_sha256": _hash("tdx" + symbol),
        "unresolved_ticks": 2 if symbol == B else 0,
    }
    if symbol == A:
        info.update(pre=2, wait=1, wait_reported=1, lunch=1)
    else:
        info.update(wait=2, post=3, post_reported=2)
    return info, dict.fromkeys(daily.l2.L2_COLUMNS, 1.0 if symbol == A else 2.0)


def test_mixed_audit_and_schema_are_stable_across_stock_order(inputs, monkeypatch):
    monkeypatch.setattr(wind_clock, "compute", _compute)
    root = inputs["root"]
    l1 = daily.partition_path(root, "6_ml_datasets/l1_factors", DAY)
    original = l1.read_bytes()
    report = daily.build_l2_daily(DAY, **inputs)
    assert report["l2_source"] == "tdx_wind_clock" and report["shared_tdx_clock"]
    assert report["no_trade_symbols"] == [HALTED]
    data = pd.read_parquet(report["output"])
    assert data.columns.tolist() == daily.L1_L2_COLUMNS
    assert data.symbol.tolist() == [A, B] and data.volume.tolist() == [100, 200]
    assert data[daily.l2.INTEGER_COLUMNS[0]].tolist() == [1, 2]
    assert data.attrs["l2_source"] == report["l2_source"]
    assert data.attrs["shared_tdx_clock"]
    clock = report["wind_clock"]
    assert data.attrs["wind_clock"] == clock
    assert clock["peers"] == 2 and clock["peers_sha256"] == _hash(f"{A}\n{B}\n")
    assert (clock["unresolved_symbols"], clock["unresolved_ticks"]) == (1, 2)
    assert [clock[k] for k in ("pre", "wait", "lunch", "post")] == [2, 3, 1, 3]
    for name, n in (("pre", 0), ("wait", 1), ("lunch", 0), ("post", 2)):
        assert clock[f"{name}_reported"] == n
    for key in ("wind", "clock", "tdx"):
        assert clock[key + "_sha256"] == _hash(
            "".join(f"{s}\t{_hash(key + s)}\n" for s in (A, B))
        )
    reversed_report = daily.build_l2_daily(DAY, symbols=[B, A], **inputs)
    assert reversed_report["wind_clock"] == clock
    assert l1.read_bytes() == original
    assert not (root / "6_ml_datasets/l1_l2_factors").exists()


def test_mixed_cli_sample_retains_all_peers(inputs, monkeypatch, capsys):
    used = []

    def compute(*args):
        used.append(args[2])
        return _compute(*args)

    monkeypatch.setattr(wind_clock, "compute", compute)
    audit = inputs["output_dir"] / "audit"
    argv = ["build_l2_daily.py", "--date", DAY, "--symbols", f"{B},{A}", "--limit", "1"]
    argv += ["--audit-dir", str(audit)]
    for k, v in inputs.items():
        flag = "data-dir" if k == "root" else k.replace("_", "-")
        argv.extend([f"--{flag}", str(v)])
    monkeypatch.setattr(sys, "argv", argv)
    assert daily.main() == 0
    report = json.loads(capsys.readouterr().out)
    assert json.loads((audit / f"l2_dt={DAY}.json").read_text()) == report
    assert used == [B]
    assert report["wind_clock"]["peers"] == 2 and report["rows"] == 1
    assert not report["wind_clock"]["lunch"]
    assert report["no_trade_symbols"] == []


def test_mixed_rejects_partial_or_ambiguous_inputs(inputs, monkeypatch):
    output = inputs["output_dir"]
    with pytest.raises(ValueError, match="output-dir"):
        daily.build_l2_daily(DAY, **{**inputs, "output_dir": None})
    for key in ("root", "wind_clock_root", "raw_root"):
        with pytest.raises(ValueError, match="separate"):
            daily.build_l2_daily(DAY, **{**inputs, "output_dir": inputs[key]})
    with pytest.raises(ValueError, match="manual"):
        daily.build_l2_daily(DAY, auction_gap_ms=(1, 2), **inputs)
    with pytest.raises(ValueError, match="YYYYMMDD"):
        daily.build_l2_daily(DAY + "1", **inputs)
    for selection in ([], [A, A], [HALTED]):
        with pytest.raises(ValueError):
            daily.build_l2_daily(DAY, symbols=selection, **inputs)
    monkeypatch.setattr(wind_clock, "compute", _compute)
    # A is not requested, but its missing peer data still invalidates the trial.
    (inputs["raw_root"] / f"dt={DAY}/img/{A}.bin.gz").unlink()
    with pytest.raises(ValueError, match="Incomplete TDX inputs"):
        daily.build_l2_daily(DAY, symbols=[B], **inputs)
    (inputs["raw_root"] / f"dt={DAY}/tck/{A}.bin.gz").unlink()
    with pytest.raises(ValueError, match="Incomplete TDX inputs for L1"):
        daily.build_l2_daily(DAY, symbols=[B], **inputs)
    assert not output.exists()


def test_raw_peer_outside_l1_can_supply_timing_but_no_output_row(inputs, monkeypatch):
    peer = "600003.SH"
    for kind in ("img", "tck"):
        (inputs["raw_root"] / f"dt={DAY}" / kind / f"{peer}.bin.gz").touch()

    def clocks(root, day, symbols):
        assert symbols == [A, B, peer]
        return {B: "peer evidence"}

    monkeypatch.setattr(daily.tdx_clock, "session_clocks", clocks)
    monkeypatch.setattr(wind_clock, "compute", _compute)
    report = daily.build_l2_daily(DAY, **inputs)
    assert report["wind_clock"]["peers"] == 3
    assert pd.read_parquet(report["output"]).symbol.tolist() == [A, B]


@pytest.mark.parametrize(
    "folder",
    [
        "6_ml_datasets/l1_l2_factors",
        "6_ml_datasets/l1_factors",
        "5_TECHNICAL_DERIVED/valuation",
        "other/../1_kline_data/daily_backward",
    ],
)
def test_mixed_rejects_any_live_dataset(inputs, folder):
    inputs["output_dir"] = inputs["root"] / folder
    with pytest.raises(ValueError, match="publish|QuantDB"):
        daily.build_l2_daily(DAY, **inputs)


@pytest.mark.parametrize("mode", ["missing", "incomplete"])
def test_no_fallback_or_partial_write_on_mixed_failure(inputs, monkeypatch, mode):
    def compute(*args):
        if args[2] == A:
            return _compute(*args)
        if mode == "missing":
            raise FileNotFoundError("missing Wind timestamps")
        return {}, {}

    monkeypatch.setattr(wind_clock, "compute", compute)
    path = daily.shadow_partition_path(inputs["output_dir"], DAY)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"earlier output")
    with pytest.raises(RuntimeError, match="missing Wind|factor schema"):
        daily.build_l2_daily(DAY, **inputs)
    assert path.read_bytes() == b"earlier output"


def test_recompute_with_real_clock_reader_and_reject_old_exports(inputs, monkeypatch):
    seconds = list(range(33240, 54061, 60))
    frame = pd.DataFrame(
        {
            "seconds": seconds,
            "volume": 0,
            "amount": 0,
            "price": 4.5,
            "_row_source": "reported",
        }
    )
    frame.attrs["tdx_offset_ms"] = 300
    path = inputs["wind_clock_root"] / A / "行情.csv"
    path.parent.mkdir(parents=True)
    target = [s for s in seconds if s != 34020]

    def export(slots):
        def tick(s):
            return (s // 3600 * 10000 + s // 60 % 60 * 100 + s % 60) * 1000

        path.write_text(
            "header\n" + "".join(f"{A},x,{DAY},{tick(s)},unused\n" for s in slots)
        )

    def load(raw_root, day, symbol, *, require_v2):
        assert require_v2 and symbol == A
        return "tape", "book"

    def frames(tape, img, symbol, evidence):
        assert (tape, img, symbol, evidence) == ("tape", "book", A, None)
        return frame, "trades", "orders", None, 0

    def evaluate(quotes, trades, orders, symbol):
        assert (trades, orders, symbol) == ("trades", "orders", A)
        assert "_row_source" not in quotes and quotes.seconds.tolist() == target
        assert quotes.price.eq(4.5).all()
        return dict.fromkeys(daily.l2.L2_COLUMNS, 1.0)

    monkeypatch.setattr(daily.tdx_only, "load_active", load)
    monkeypatch.setattr(daily.tdx_clock, "factor_frames", frames)
    monkeypatch.setattr(daily.l2, "compute_frames", evaluate)
    for slots in (
        [s for s in seconds if not 41404 <= s < 46800] + [55740],
        [33240, 43200, 54000],
    ):
        export(slots)
        with pytest.raises(RuntimeError, match="Wind"):
            daily.build_l2_daily(DAY, symbols=[A], **inputs)
        assert not inputs["output_dir"].exists()
    export(target)
    report = daily.build_l2_daily(DAY, symbols=[A], **inputs)
    clock = report["wind_clock"]
    assert clock["wait"] == clock["wait_reported"] == 1
    assert clock["changed_symbols"] == 1
    assert clock["unresolved_ticks"] == 0
    assert clock["clock_sha256"] == clock["wind_sha256"] != clock["tdx_sha256"]
    assert frame.seconds.tolist() == seconds
