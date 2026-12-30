"""Historical instrument selection and daily industry freeze regression tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS.parents[1]))

from ashare_daily import derive, reference_update as ref  # noqa: E402
from ashare_daily.common import partition_path  # noqa: E402
from ashare_daily.instrument_snapshot import (  # noqa: E402
    instrument_asof,
    with_frozen_industry,
)

BASE = "20241220"
TARGET = "20241223"
FUTURE = "20241224"
SYMBOLS = ["000001.SZ", "600001.SH"]


def _write(path, frame):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    return path


def _snapshot(root, day, *, master=False, name="old"):
    filename = "instrument_list.parquet" if master else f"history/dt={day}.parquet"
    frame = pd.DataFrame(
        {
            "Symbol": SYMBOLS,
            "Name": [name, "peer"],
            "HqDate": day,
            "rs_hycode_sim": ["X3203", "X4001"],
            "rs_hyname": ["专用设备", "半导体"],
            "blockzscode": ["881303", "881319"],
            "IsSTGP": "0",
        }
    )
    return _write(root / ref.INSTRUMENT_REL_DIR / filename, frame)


def _freeze(root, day, code="X4001"):
    path = root / ref.INSTRUMENT_REL_DIR / f"industry_history/dt={day}.parquet"
    frame = pd.DataFrame({"Symbol": SYMBOLS, "rs_hycode_sim": [code, "X4001"]})
    _write(path, frame)


def test_features_use_only_matching_frozen_industry_and_its_labels(tmp_path):
    _snapshot(tmp_path, FUTURE, master=True, name="future")
    _snapshot(tmp_path, BASE)
    _freeze(tmp_path, TARGET)
    _freeze(tmp_path, FUTURE, "X9999")
    tech = pd.DataFrame(
        {"symbol": SYMBOLS, "time": pd.Timestamp(TARGET), "pct_change": 0, "beta_20": 1}
    )
    valuation = tech[["symbol", "time"]].assign(
        total_mv=1.0, float_mv=1.0, pe_ttm=1.0, dividend_rate=0.0, pb=1.0
    )
    feat = derive.compute_features_daily(tmp_path, TARGET, tech, valuation)
    assert feat.loc[0, ["industry_code", "industry_name", "sector_code"]].tolist() == [
        "X4001",
        "半导体",
        "881319",
    ]
    prior = instrument_asof(tmp_path, BASE)
    assert prior.Name.iloc[0] == "old"
    assert with_frozen_industry(prior, tmp_path, BASE).rs_hycode_sim.iloc[0] == "X3203"
    renamed = with_frozen_industry(prior, tmp_path, FUTURE)
    assert renamed.loc[0, ["rs_hycode_sim", "rs_hyname", "blockzscode"]].tolist() == [
        "X9999",
        "",
        "",
    ]


def test_backfill_never_reads_future_snapshot_or_rolls_back_master(
    tmp_path, monkeypatch
):
    master = _snapshot(tmp_path, FUTURE, master=True, name="future")
    before = master.read_bytes()
    _snapshot(tmp_path, BASE)
    _freeze(tmp_path, TARGET)
    val = pd.DataFrame({"symbol": SYMBOLS, "close": 10.0})
    _write(partition_path(tmp_path, "5_technical_derived/valuation", TARGET), val)
    _write(partition_path(tmp_path, "6_ml_datasets/features_daily", TARGET), val)
    monkeypatch.setattr(
        ref, "build_instrument_detail_frame", lambda *a, **kw: pytest.fail("live TDX")
    )
    result = ref.update_instrument_detail(tmp_path, TARGET, online=True)
    assert result["changed"] and result["preserved_master"] == FUTURE
    archived = pd.read_parquet(result["out"])
    assert archived.HqDate.eq(TARGET).all()
    assert archived.Name.iloc[0] == "old"
    assert archived.rs_hycode_sim.iloc[0] == "X4001"
    assert master.read_bytes() == before
    again = ref.update_instrument_detail(tmp_path, TARGET)
    assert again["source"] == "history"
    assert not again["changed"] and master.read_bytes() == before


def test_asof_requires_nonfuture_consistent_hqdate(tmp_path):
    _snapshot(tmp_path, FUTURE, master=True)
    with pytest.raises(FileNotFoundError, match=TARGET):
        instrument_asof(tmp_path, TARGET)
    misplaced = _snapshot(tmp_path, TARGET)
    _write(misplaced, pd.read_parquet(misplaced).assign(HqDate=FUTURE))
    with pytest.raises(ValueError, match="history HqDate mismatch"):
        instrument_asof(tmp_path, TARGET)


def test_current_weekly_master_is_preserved_and_archived_on_replay(tmp_path):
    _snapshot(tmp_path, BASE)
    master = _snapshot(tmp_path, TARGET, master=True, name="weekly")
    before = master.read_bytes()
    assert instrument_asof(tmp_path, TARGET).Name.iloc[0] == "weekly"
    result = ref.update_instrument_detail(tmp_path, TARGET)
    assert result["source"] == "existing" and not result["changed"]
    assert master.read_bytes() == before
    saved = pd.read_parquet(master.parent / "history" / f"dt={TARGET}.parquet")
    assert saved.Name.iloc[0] == "weekly"


def test_daily_update_advances_master_and_archives_baseline(tmp_path):
    master = _snapshot(tmp_path, BASE, master=True)
    _freeze(tmp_path, TARGET)
    val = pd.DataFrame({"symbol": SYMBOLS, "close": 10.0})
    _write(partition_path(tmp_path, "5_technical_derived/valuation", TARGET), val)
    _write(partition_path(tmp_path, "6_ml_datasets/features_daily", TARGET), val)
    result = ref.update_instrument_detail(tmp_path, TARGET)
    assert result["source"] == "local" and result["changed"]
    baseline = pd.read_parquet(result["archived"])
    assert baseline.HqDate.eq(BASE).all()
    assert baseline.rs_hycode_sim.iloc[0] == "X3203"
    current = pd.read_parquet(master)
    assert current.HqDate.eq(TARGET).all()
    assert current.rs_hycode_sim.iloc[0] == "X4001"
    assert current.rs_hyname.iloc[0] == "半导体"
    before = master.read_bytes()
    with pytest.raises(ValueError, match="HqDate does not match"):
        ref._write_snapshot_with_history(current, master, FUTURE)
    assert master.read_bytes() == before
