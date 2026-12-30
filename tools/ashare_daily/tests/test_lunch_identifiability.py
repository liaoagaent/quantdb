import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import audit_lunch_identifiability as audit  # noqa: E402


def sample():
    return pd.DataFrame(
        {
            **dict.fromkeys(audit.FEATURES, 0),
            "day": "20260108",
            "symbol": ["000001.SZ", "000002.SZ", "000003.SZ", "000004.SZ"],
            "wind_1253": [1, 0, 1, 1],
            "keep_diff": [0, 37, 0, 2],
            "omit_diff": [36, 0, 0, 3],
        }
    )


def test_conflict_requires_two_opposite_unique_exact_arms():
    data = sample()
    x = audit.conflicts(data)
    assert len(x) == 1
    assert x.iloc[0][
        ["rows", "keep_only", "omit_only", "both", "neither", "opposing_cases"]
    ].tolist() == [4, 1, 1, 1, 1, 1]
    # Wind is an independent observation, never the label for factor success.
    y = audit.conflicts(data.assign(wind_1253=0))
    assert y.opposing_cases.sum() == 1
    for key in audit.FEATURES:
        change = data.copy()
        change.loc[1, key] = "20260109" if key == "day" else 1
        assert audit.conflicts(change).opposing_cases.sum() == 0


def test_incomplete_or_duplicated_data_rejected():
    x = sample()
    for data in [
        pd.concat([x, x]),
        x.assign(keep_diff=212),
        x.assign(wind_1253=-1),
        x.assign(cadence=None),
        x.iloc[0:0],
    ]:
        with pytest.raises(ValueError):
            audit.conflicts(data)
