"""Read-only replay of legacy V5 announcement ordering and capital history."""

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .factor_dictionary import COLUMN_FORMULA_OVERRIDES, _panel_selection
from .factor_expr_np import FactorEvaluatorNP, obs_shift

INCOME_COLUMNS = ("f13_0121", "f13_0123", "f13_1244", "f13_1245")
CAPITAL_COLUMNS = (
    "feat_d1_idio_to_vol_r2_rank",
    "risk_fac_liquidity",
    "feat_stcm_sc",
    "feat_gbsk_sk",
    "feat_attn_abn_ret_ma21",
)


def _announced_values(reports, dates, symbols, fields, *, rolling_profit=False):
    """Align each report to trading dates, including its announcement day."""
    out = np.full((len(dates), len(symbols), len(fields)), np.nan)
    positions = {s: i for i, s in enumerate(symbols)}
    eligible = reports.loc[reports.ann <= dates[-1]].sort_values(
        "period", kind="stable"
    )
    announcements = eligible.ann.to_numpy(dtype=object)
    numeric = eligible[list(fields)].to_numpy(dtype=float)
    for symbol, rows in eligible.groupby("symbol", sort=False).indices.items():
        if symbol not in positions:
            continue
        # Quicksort is unstable. Sorting an already sorted array changes which
        # same-day report is last. Both passes reproduce legacy capital events.
        for _ in range(2):
            rows = rows[announcements[rows].argsort(kind="quicksort")]
        ann = announcements[rows]
        values = numeric[rows]
        if rolling_profit:
            # Four records (including concurrent releases), then an additional
            # sort for the as-of join. Sorting before the sum changes growth.
            values = pd.DataFrame(values).rolling(4).sum().to_numpy()
            order = ann.argsort(kind="quicksort")
            values = values[order]
        last = np.searchsorted(ann, dates, side="right") - 1
        valid = last >= 0
        out[valid, positions[symbol]] = values[last[valid]]
    return out


def announced_profit(
    reports: pd.DataFrame, dates: np.ndarray, symbols: np.ndarray
) -> np.ndarray:
    return _announced_values(reports, dates, symbols, ("profit",), rolling_profit=True)[
        :, :, 0
    ]


def read_reports(root: Path):
    with duckdb.connect() as con:

        def read(dataset, fields):
            path = root / "3_financial_data" / dataset / "*.parquet"
            return con.execute(
                "SELECT Symbol AS symbol, m_timetag AS period, m_anntime AS ann, "
                + fields
                + " FROM read_parquet(?, union_by_name=true)",
                [path.as_posix()],
            ).fetchdf()

        return (
            read("income", "net_profit_excl_min_int_inc AS profit"),
            read("capital", "total_capital, circulating_capital"),
        )


def replay_income(
    panel: Path, root: Path, universe_days: int, symbols: list[str], *, reports=None
) -> dict[str, np.ndarray]:
    """Recompute legacy formulas using only reports and as-of market inputs."""
    from backend.services.engine.data_platform.quantdb_factor_v5 import V5_FIELDS

    with np.load(panel) as data:
        start, keep, close = _panel_selection(data, universe_days)
        if not np.array_equal(data["symbols"][keep], symbols):
            raise ValueError("Income and factor universes differ")
        dates = data["dates"][start:]
        if len(dates) < 312:
            raise ValueError("Legacy capital replay requires at least 312 sessions")

        def matrix(key):
            return data[key][start:, keep]

        mv = matrix("V_total_mv")
        base_cap = matrix("V_total_capital")
        equity = matrix("V_equity")
        pb = matrix("V_pb")
        amount = matrix("W_amount")
        volume = matrix("W_volume")
        bench = data["B_000905.SH_close"][start:]
    income, capital = read_reports(root) if reports is None else reports
    profit = announced_profit(income, dates, np.asarray(symbols))
    profit[~np.isfinite(close)] = np.nan
    caps = _announced_values(
        capital, dates, symbols, ("total_capital", "circulating_capital")
    )
    total, free = caps[:, :, 0], caps[:, :, 1]
    # Retain the valuation price scale, changing only revised share counts.
    price = mv / np.where(base_cap > 0, base_cap, np.nan)
    mv = np.where(base_cap == total, mv, price * total)
    mv[~(total > 0)] = np.nan
    bench_ret = bench / obs_shift(bench, 1) - 1
    variables = {
        "mv": mv,
        "np_ttm": profit,
        "pb": pb,
        "roe": profit / np.where(equity != 0, equity, np.nan) * 100,
        "pe_ttm": mv / np.where(profit != 0, profit, np.nan),
        "turn": volume / np.where(free > 0, free, np.nan),
        "ret": close / obs_shift(close, 1) - 1,
        "bench_ret": np.broadcast_to(bench_ret[:, None], close.shape),
        "c": close,
        "A": amount,
    }
    ev = FactorEvaluatorNP(
        variables, factor_dictionary=True, full_history=True, cache_size=6
    )
    return {
        name: ev.evaluate(
            COLUMN_FORMULA_OVERRIDES.get(name) or V5_FIELDS[name]["formula"]
        )[-1].copy()
        for name in INCOME_COLUMNS + CAPITAL_COLUMNS
    }
