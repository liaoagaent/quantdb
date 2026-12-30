"""Disjoint paired trials must preserve all keys in the full baseline."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import summarize_board_clock_trials as trial  # noqa: E402


def inputs():
    day = "20261019"
    names = trial.L1_L2_COLUMNS
    base = pd.DataFrame({day: 0}, index=names)
    base.loc["micro_qsp_time", day] = 1
    base.loc["concept_diversity", day] = 1
    base["all_equal"] = base[day].eq(0)
    base["different"] = base[day]
    sources = pd.DataFrame(
        {
            "day": [day],
            "different": 2,
            "exact_columns": 327,
            "one_sided_null": 0,
            "signed_zero_diff": 0,
            "dtype_diff": 0,
            "rows": 3,
            "reference_sha256": "test",
        }
    )
    tables = []
    for label in ("all_local", "vs_local"):
        rows = (
            base.loc[base.index.str.startswith("concept_"), day]
            .rename("before")
            .reset_index()
        )
        rows.columns = ["field", "before"]
        tables.append(
            rows.assign(
                day=day,
                trial=label,
                different=0,
                fixed=rows.before,
                introduced=0,
                rows=3,
                dtype_diff=False,
                signed_zero_diff=0,
                one_sided_null=0,
                reference_sha256="test",
            )
        )
    symbols = pd.DataFrame(
        {
            "day": [day],
            "symbol": "000001.SZ",
            "mode": "add",
            "native": 1,
            "tdx_diff": 1,
            "trial_diff": 0,
            "fixed": 1,
            "introduced": 0,
        }
    )
    fields = pd.DataFrame(
        {
            "field": trial.l2.L2_COLUMNS,
            "day": day,
            "mode": "add",
            "reference_sha256": "test",
            "tdx_diff": 0,
            "trial_diff": 0,
            "fixed": 0,
            "introduced": 0,
        }
    )
    fields.loc[fields.field.eq("micro_qsp_time"), ["tdx_diff", "fixed"]] = 1
    return base, sources, pd.concat(tables), symbols, fields


def test_reconciliation_rejects_missing_rows_and_mismatched_references(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(trial, "_digest", lambda path: "test")
    base, sources, boards, symbols, fields = inputs()
    data = trial.combined(base, sources, boards, symbols, fields, tmp_path)
    assert len(data) == 658 and data.different.sum() == 0 and data.before.sum() == 4
    only = trial.clocks_only(data)
    assert len(only) == 329 and only.different.sum() == 1 and only.fixed.sum() == 1
    assert only.loc["concept_diversity", "different"] == 1
    for other in [
        boards.iloc[1:],
        boards.assign(reference_sha256="other"),
        boards.assign(before=2),
        boards.assign(signed_zero_diff=1),
    ]:
        with pytest.raises(ValueError):
            trial.combined(base, sources, other, symbols, fields, tmp_path)


def test_never_count_deleted_real_messages_as_improvements():
    _, _, _, stocks, fields = inputs()
    with pytest.raises(ValueError, match="native"):
        trial.totals(stocks.assign(mode="closing"), fields.assign(mode="closing"))
    with pytest.raises(ValueError, match="native"):
        trial.totals(stocks.assign(mode="wait"), fields.assign(mode="wait"))
    with pytest.raises(ValueError, match="211"):
        trial.totals(stocks, fields.iloc[:-1])
    with pytest.raises(ValueError, match="Duplicate"):
        trial.totals(pd.concat([stocks, stocks]), fields)
    with pytest.raises(ValueError, match="totals"):
        trial.totals(stocks.assign(tdx_diff=0, fixed=0), fields)


def test_historical_opening_is_independent_of_old_controls_and_never_native():
    _, _, _, stocks, fields = inputs()
    one = stocks.assign(mode="opening", native=0)
    counts = fields.assign(mode="opening")
    assert trial.totals(one, counts).empty
    history = one.assign(historical_trial=True)
    assert trial.totals(history, counts).fixed.sum() == 1
    with pytest.raises(ValueError, match="native"):
        trial.totals(history.assign(native=1), counts)
    with pytest.raises(ValueError, match="marker"):
        trial.totals(history.assign(historical_trial="False"), counts)
    old = history.assign(historical_trial=False, symbol="000002.SZ")
    with pytest.raises(ValueError, match="Mixed"):
        trial.totals(pd.concat([history, old]), counts)


def test_disjoint_windows_can_share_dates_but_never_stock_days():
    _, _, _, stocks, fields = inputs()
    rows = pd.concat(
        [stocks.assign(window=1), stocks.assign(window=2, symbol="000002.SZ")]
    )
    counts = pd.concat([fields.assign(window=1), fields.assign(window=2)])
    result = trial.totals(rows, counts)
    assert result.loc[("20261019", "micro_qsp_time"), "fixed"] == 2
    with pytest.raises(ValueError, match="Duplicate"):
        trial.totals(rows.assign(symbol="000001.SZ"), counts)
    with pytest.raises(ValueError, match="samples"):
        trial.totals(rows, counts[counts.window.eq(1)])
    with pytest.raises(ValueError, match="windows"):
        trial.totals(rows, fields)
    with pytest.raises(ValueError, match="totals"):
        trial.totals(rows.assign(fixed=[0, 2], tdx_diff=[0, 2]), counts)
