"""Point-in-time income and valuation inputs for the daily L1 cross-section."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _income_ttm(root: Path, target_date: str, symbols: pd.Index) -> pd.DataFrame:
    """Return current and four-reports-earlier TTM profit, in universe order."""
    folder = root / "3_financial_data" / "income"
    result = pd.DataFrame(index=symbols, columns=["current", "previous"], dtype=float)
    if not any(folder.glob("*.parquet")):
        return result

    import duckdb

    day = pd.Timestamp(target_date)
    with duckdb.connect() as con:
        reports = con.execute(
            """
            SELECT Symbol AS symbol, m_timetag AS period, m_anntime AS ann,
                   net_profit_excl_min_int_inc AS profit
            FROM read_parquet(?, union_by_name=true)
            WHERE try_strptime(CAST(m_anntime AS VARCHAR), '%Y%m%d') <= ?
              AND try_strptime(CAST(m_timetag AS VARCHAR), '%Y%m%d') <= ?
            """,
            [(folder / "*.parquet").as_posix(), day, day],
        ).fetchdf()
    reports = reports.loc[reports.symbol.isin(symbols)]
    if reports.empty:
        return result
    # Concurrent disclosures remain distinct periods. A revision can replace
    # its own period only once it has actually been announced.
    reports = reports.sort_values(["symbol", "period", "ann"]).drop_duplicates(
        ["symbol", "period"], keep="last"
    )
    # Preserve the full rolling accumulation order, including the oldest
    # observations. Summing just the last four changes floating-point tails.
    current = reports.groupby("symbol", sort=False).profit.rolling(4).sum()
    grouped = current.groupby(level=0, sort=False)
    previous = grouped.shift(4)
    last = grouped.tail(1)
    result["current"] = last.droplevel(1)
    result["previous"] = previous.loc[last.index].droplevel(1)
    return result


def _standardize(values: pd.Series) -> pd.Series:
    """One market-wide sample statistic, with reproducible exchange subtotals.

    Keep NaN positions in each sum. Removing them changes the pairwise
    reductions. This is an empirical order, not a verified vendor algorithm.
    """
    ordered = values.sort_index()
    x = ordered.to_numpy(dtype=np.float64, na_value=np.nan)
    if np.isinf(x).any() or ordered.index.inferred_type != "string":
        return ((values - values.mean()) / values.std(ddof=1)).fillna(0.0)
    n = np.isfinite(x).sum()
    if n < 2:
        return pd.Series(0.0, index=values.index, name=values.name)
    sh = ordered.index.str.endswith(".SH")
    sz = ordered.index.str.endswith(".SZ")
    if not (sh | sz).all():
        return ((values - values.mean()) / values.std(ddof=1)).fillna(0.0)
    mean = (np.nansum(x[sz]) + np.nansum(x[sh])) / n
    squared = (x - mean) ** 2
    std = np.sqrt((np.nansum(squared[sz]) + np.nansum(squared[sh])) / (n - 1))
    if std == 0:
        return pd.Series(0.0, index=values.index, name=values.name)
    return ((values - mean) / std).fillna(0.0)


def update_fundamentals(
    out: dict[str, pd.Series], vdf: pd.DataFrame, root: Path, target_date: str
) -> None:
    """Update raw L1 factors before the caller applies cross-sectional caps."""
    equity = vdf["equity"].astype(float)
    # Financial coverage without capital data participates at the bottom
    # of the ranking. Stocks with neither source have no rank.
    free = vdf["float_mv"].astype(float)
    out["fun_mv_rank"] = free.mask(free.isna() & equity.notna(), 0.0).rank(pct=True)
    mv = vdf["total_mv"].astype(float)
    mv = mv.mask(mv.isna() & equity.notna(), 0.0)
    pb = (mv / equity.replace(0, np.nan)).fillna(out["fun_pb"])
    out["fun_pb"] = pb
    out["fun_bp"] = 1.0 / pb.replace(0, np.nan)

    ttm = _income_ttm(root, target_date, vdf.index)
    profit = ttm["current"]
    ready = profit.notna()
    pe = mv / profit.replace(0, np.nan)
    ep = profit / mv.replace(0, np.nan)
    roe = profit / equity.replace(0, np.nan) * 100.0
    out["fun_pe"] = pe.where(ready, out["fun_pe"])
    out["fun_ep"] = ep.where(ready, out["fun_ep"])
    out["fun_roe"] = roe.where(ready, out["fun_roe"])
    out["fun_value_zscore"] = (
        _standardize(out["fun_ep"]) + _standardize(out["fun_bp"])
    ) / 2.0

    # A zero prior profit produces an extreme growth rate. The caller caps
    # it with the rest of the cross-section, and its raw PEG is zero.
    growth = (profit / ttm["previous"] - 1.0) * 100.0
    out["fun_np_growth"] = growth.fillna(out["fun_np_growth"])
    peg = out["fun_pe"] / out["fun_np_growth"].replace(0, np.nan)
    out["fun_peg"] = peg.where(ready, out["fun_peg"])
