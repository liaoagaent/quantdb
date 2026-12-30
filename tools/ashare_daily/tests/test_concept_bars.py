"""Board sums are an independent diagnostic and never identify missing members."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import audit_concept_bars as audit  # noqa: E402


def test_supplement_only_absent_boards(tmp_path):
    path = tmp_path / "T0002/signals/extern_sys.txt"
    path.parent.mkdir(parents=True)
    path.write_text(
        "0|000002|10001|含可转债,其它\n1|600000|10001|不是含可转债\n1|600001|10002|含可转债\n",
        encoding="gbk",
    )
    original = pd.DataFrame(
        [["880501.SH", "含H股", "000001.SZ"]],
        columns=["SectorCode", "SectorName", "Symbol"],
    )
    local = pd.DataFrame(
        [["880735.SH", "专精特新", "600000.SH"]], columns=original.columns
    )
    z = audit.fill_missing(original, local, tmp_path)
    assert z.Symbol.tolist() == ["000001.SZ", "000002.SZ", "600000.SH"]
    assert len(original) == 1
    path.write_text("", encoding="gbk")
    pd.testing.assert_frame_equal(audit.fill_missing(z, local, tmp_path), z)
    with pytest.raises(ValueError, match="tags"):
        audit.fill_missing(original, local, tmp_path)


def test_unobserved_board_is_not_zero_and_counts_are_in_feed_units():
    members = pd.DataFrame(
        {
            "SectorCode": ["a", "a", "b"],
            "SectorName": ["A", "A", "B"],
            "Symbol": ["000002.SZ", "600000.SH", "600001.SH"],
        }
    )
    daily = pd.DataFrame(
        {"volume": [100, 300], "amount": [5.25, 1.25]}, index=["000002.SZ", "600000.SH"]
    )
    bars = pd.DataFrame({"volume": [4, 0], "amount": [65000.0, 1.0]}, index=["a", "b"])
    result = audit.inspect_bars(members, daily, bars)
    assert result.loc["a", "amount_delta"] == result.loc["a", "volume_delta"] == 0
    assert result.loc["b", "traded"] == 0 and np.isnan(result.loc["b", "amount_delta"])
    with pytest.raises(ValueError, match="Duplicate"):
        audit.inspect_bars(members, daily, pd.concat([bars, bars]))
