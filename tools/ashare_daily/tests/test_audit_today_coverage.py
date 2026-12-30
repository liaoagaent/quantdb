"""Daily capture inventory is independent of later syncs and missing streams."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import audit_today_coverage as audit  # noqa: E402


def test_frozen_and_all_markets(tmp_path):
    day = "20261230"
    stamp = pd.Timestamp(day)
    daily = audit.partition_path(tmp_path, "1_kline_data/daily_unadjusted", day)
    l1 = audit.partition_path(tmp_path, "6_ml_datasets/l1_factors", day)
    for file in (daily, l1):
        file.parent.mkdir(parents=True)
    names = ["000001.SZ", "600001.SH", "920001.BJ"]
    pd.DataFrame(
        {"symbol": names, "time": stamp, "volume": [100, 0, 50], "amount": [4, 0, 20]}
    ).to_parquet(daily)
    pd.DataFrame({"symbol": names[:2], "date": stamp}).to_parquet(l1)
    base = tmp_path / "test"
    audit.prepare(day, base, tmp_path, tmp_path)
    assert (base / "all.txt").read_text().splitlines() == names
    assert (base / "hs.txt").read_text().splitlines() == names[:2]
    assert (base / "bj.txt").read_text().splitlines() == names[2:]
    with pytest.raises(FileExistsError):
        audit.prepare(day, base, tmp_path, tmp_path)
    folder = base / "ths" / f"dt={day}"
    folder.mkdir(parents=True)
    record = {"symbol": names[0], "period": 7169, "status": "ok", "date": day}
    (folder / "manifest.jsonl").write_text(
        json.dumps(record) + "\n" + json.dumps({**record, "status": "empty"}) + "\n"
    )
    result = audit.inventory(day, base, tmp_path)
    assert result.active.tolist() == [True, False, True]
    assert result.ths_7169_status.iat[0] == "missing_file"
    assert not result.ths_all_responses.any()
    assert not result.direct_7719.any()
