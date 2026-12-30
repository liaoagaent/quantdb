"""A successful per-day permutation need not be transferable across dates."""

import sys
from pathlib import Path
from itertools import permutations

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import audit_industry_order as audit  # noqa: E402


def test_fixed_order_contradiction_with_identical_inputs():
    one = np.array([0.103, -0.32, 0.77, -0.199, 0.01])
    values = np.tile(one, (2, 1))
    orders = np.array(list(permutations(range(len(one)))))
    outputs = audit.welford(values, orders)
    expected = np.array(
        [pd.Series(one[o]).groupby(np.zeros(len(one))).std().iloc[0] for o in orders]
    )
    np.testing.assert_array_equal(outputs[:, 0], expected)
    assert expected.min() != expected.max()
    first, all_days = audit.bounds(
        values,
        [expected.min(), expected.max()],
        {"first": np.array([True, False]), "all": np.array([True, True])},
    )
    assert first["exact_orders"] > 0
    assert all_days["unreachable"] == all_days["exact_orders"] == 0
    assert all_days["min_fixed_order"] == 1
    assert "order" not in all_days


def test_unreachable_and_invalid_inputs():
    (stats,) = audit.bounds([[1.0, 2.0]], [3.0], {"sample": [True]})
    assert stats["min_fixed_order"] == stats["unreachable"] == 1
    for bad in ([[1.0]], [[np.nan, 1.0]], [[1.0] * 8]):
        with pytest.raises(ValueError, match="complete"):
            audit.bounds(bad, [2.0], {"sample": [True]})
    with pytest.raises(ValueError, match="window"):
        audit.bounds([[1.0, 2.0]], [2.0], {"sample": [0]})


def test_eligible_excludes_clipping_and_missing_momentum():
    returns = pd.Series([0.11, 0.03, 0.01, 0.02, 0.20, 0.19], index=list("abcdef"))
    groups = pd.Series(["A"] * 4 + ["B", "C"], index=returns.index)
    ref = pd.DataFrame(
        {
            "mom_ret_20d": returns,
            "ind_strength_20": returns - groups.map(returns.groupby(groups).mean()),
            "ind_dispersion_20": [0.2] * 4 + [0.1, 0.3],
        }
    )
    (result,) = list(audit.eligible(returns, groups, ref))
    assert result[0] == ("A", tuple("abcd"))
    assert result[1][-1]
    assert not list(audit.eligible(returns, groups, ref.drop("a")))
    assert not list(audit.eligible(returns, groups, ref.drop("e")))
    ref.at["b", "mom_ret_20d"] = 0.35
    assert not list(audit.eligible(returns, groups, ref))
