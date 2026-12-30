"""A-share daily L1 factors. Use audit_l1_formulas.py to verify current inputs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .common import (
    atomic_write_parquet,
    list_partition_dates,
    load_daily_range,
    partition_path,
    universe_symbols,
)
from .l1_fundamentals import update_fundamentals

L1_COLUMNS = [
    "symbol",
    "date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "turn_1",
    "turn_3",
    "turn_5",
    "turn_10",
    "turn_20",
    "turn_60",
    "turn_std_20",
    "turn_z_20",
    "turn_ratio_1_5",
    "turn_ratio_1_20",
    "turn_trend_5_20",
    "turn_acc_5",
    "turn_acc_20",
    "turn_breakout_20",
    "turn_hl_pos_20",
    "turn_high_days_10",
    "amt_log",
    "amt_ma_5",
    "amt_ma_20",
    "amt_ma_60",
    "amt_z_20",
    "amt_ratio_1_5",
    "amt_ratio_1_20",
    "amt_ratio_5_20",
    "amt_skew_20",
    "amt_close_pos",
    "amt_net_flow_5",
    "amt_net_flow_20",
    "amt_up_ratio_5",
    "amt_up_ratio_20",
    "amt_high_days_10",
    "mfi_14",
    "obv_slope_20",
    "amt_vol_ratio_20",
    "mom_ret_1d",
    "mom_ret_3d",
    "mom_ret_5d",
    "mom_ret_10d",
    "mom_ret_20d",
    "mom_ret_60d",
    "mom_ma_gap_5",
    "mom_ma_gap_20",
    "mom_macd_dif",
    "mom_macd_dea",
    "mom_macd_hist",
    "mom_rsi_6",
    "mom_rsi_14",
    "mom_kdj_k",
    "mom_kdj_d",
    "mom_kdj_j",
    "vol_std_5",
    "vol_std_10",
    "vol_std_20",
    "vol_atr_14",
    "vol_parkinson_20",
    "vol_gk_20",
    "vol_amp_1",
    "vol_amp_20",
    "tech_bb_width",
    "tech_bb_pos",
    "tech_cci_20",
    "tech_adx_14",
    "tech_close_to_high_20",
    "tech_max_drawdown_20",
    "fun_float_mv",
    "fun_total_mv",
    "fun_mv_rank",
    "fun_pe",
    "fun_pb",
    "fun_bp",
    "fun_ep",
    "fun_value_zscore",
    "fun_roe",
    "fun_peg",
    "fun_np_growth",
    "chip_profit_ratio_20",
    "chip_profit_ratio_60",
    "chip_concentration_20",
    "chip_floating_ratio",
    "chip_cost_90_width",
    "chip_profit_delta_5",
    "style_beta_20",
    "style_beta_60",
    "style_idio_vol_20",
    "style_idio_vol_60",
    "style_residual_ret_20",
    "ind_ret_5",
    "ind_ret_10",
    "ind_ret_20",
    "ind_rotation_speed_20",
    "ind_strength_20",
    "ind_dispersion_20",
    "ind_breadth_up_20",
    "ind_volume_ratio_20",
    "ind_crowding_20",
    "ind_netflow_rank_20",
    "ind_relative_pe",
    "ind_concentration",
    "ind_relative_momentum_20",
    "ind_momentum_decay",
    "concept_hot_score",
    "concept_momentum_top3",
    "concept_exposure_top1",
    "concept_rotation_score",
    "concept_crowding_max",
    "concept_diversity",
    "concept_flow_rank",
    "concept_leader_score",
    "concept_cross_sector",
    "concept_volume_ratio",
    "time",
]


def concept_path(root: Path, day: str) -> Path:
    """Prefer an exact archive, then an explicitly dated weekly baseline."""
    folder = root / "2_base_sector/sector_concept"
    dated = folder / "history" / f"dt={day}.parquet"
    if dated.is_file():
        return dated
    baselines = sorted((folder / "baseline").glob("dt=????????.parquet"))
    if baselines:
        for path in reversed(baselines):
            stamp = path.stem[3:]
            if stamp.isdigit() and stamp <= day:
                return path
        raise ValueError(f"{day}: no concept baseline available as of this session")
    return folder / "sector_members.parquet"


def _concept_input(root: Path, day: str) -> Path:
    path = concept_path(root, day)
    if path.name == "sector_members.parquet" and any(
        p.stem[3:] > day for p in (path.parent / "history").glob("dt=????????.parquet")
    ):
        raise ValueError(f"{day}: supply a dated concept baseline to avoid future data")
    return path


def instrument_path(root: Path, day: str) -> Path:
    """Use the same industry mapping for initial computation and flow refresh."""
    folder = root / "2_base_sector/instrument_detail"
    # A full instrument snapshot can be created later from the old master.
    # Preserve the mapping available to the first L1 computation on a rerun.
    mapping = folder / "industry_history" / f"dt={day}.parquet"
    if mapping.is_file():
        return mapping
    dated = folder / "history" / f"dt={day}.parquet"
    return dated if dated.is_file() else folder / "instrument_list.parquet"


def changed_inputs(root: Path, day: str, attrs: dict) -> list[str]:
    """Detect a later same-day archive replacing a fallback used by local L1."""
    if attrs.get("source") != "self_built_ashare_daily":
        return []
    paths = {
        "concept_input": _concept_input(root, day),
        "industry_input": instrument_path(root, day),
    }
    changed = []
    for key, path in paths.items():
        if key not in attrs:
            continue
        if key == "industry_input" and path.parent.name != "industry_history":
            # The post-L1 instrument snapshot can be an unchanged copy.
            continue
        if Path(attrs[key]) != path.relative_to(root):
            changed.append(key)
    return changed


def _concept_groups(members: pd.DataFrame, symbols):
    """Stable stock and concept order also determines floating point reductions."""
    if "SectorType" in members:
        members = members.loc[members["SectorType"] == "概念板块"]
    pos = {s: i for i, s in enumerate(symbols)}
    key = "SectorCode" if "SectorCode" in members else "SectorName"
    groups = []
    ids = [[] for _ in symbols]
    for _, group in members.loc[members.Symbol.isin(pos)].groupby(key, sort=True):
        index = np.array(sorted({pos[s] for s in group.Symbol}), dtype=np.int64)
        for i in index:
            ids[i].append(len(groups))
        groups.append(index)
    return groups, ids


def _concept_flow_ranks(groups, ids, flow):
    amounts = [np.nansum(flow[group]) for group in groups]
    rank = pd.Series(amounts, dtype=float).rank(pct=True).to_numpy()
    return np.array([rank[sel].mean() if sel else 0.0 for sel in ids])


def apply_netflow_ranks(
    root: Path, target_date: str, l1df: pd.DataFrame, l2df: pd.DataFrame
) -> None:
    """Apply today's flows to both in-memory frames before publication."""
    instp = instrument_path(root, target_date)
    inst = pd.read_parquet(instp)
    l1df["symbol"] = l1df["symbol"].astype(str)
    l2df["symbol"] = l2df["symbol"].astype(str)
    inst["symbol"] = inst["Symbol"].astype(str)
    cols = l1df["symbol"].tolist()
    flow = (
        l2df.drop_duplicates("symbol")
        .set_index("symbol")["flow_net_amount"]
        .astype(float)
        .reindex(cols)
    )
    ind_map = (
        inst.drop_duplicates("symbol")
        .set_index("symbol")["rs_hycode_sim"]
        .reindex(cols)
        .fillna("UNKNOWN")
    )
    ind_flow = flow.groupby(ind_map).sum()
    ranks = ind_map.map(ind_flow.rank(pct=True)).to_numpy(dtype=float)
    l1df["ind_netflow_rank_20"] = ranks
    if "ind_netflow_rank_20" in l2df.columns:
        l2df["ind_netflow_rank_20"] = (
            l2df["symbol"]
            .map(dict(zip(cols, ranks, strict=True)))
            .to_numpy(dtype=float)
        )
    sector_path = _concept_input(root, target_date)
    if sector_path.is_file() and "concept_flow_rank" in l1df:
        groups, ids = _concept_groups(pd.read_parquet(sector_path), cols)
        if groups:
            actual = _concept_flow_ranks(groups, ids, flow.to_numpy())
            l1df["concept_flow_rank"] = actual
            if "concept_flow_rank" in l2df:
                l2df["concept_flow_rank"] = l2df["symbol"].map(
                    pd.Series(actual, index=cols)
                )


def update_netflow_rank_from_l2(root: Path, target_date: str) -> bool:
    """Refresh both industry and concept ranks after L2 net amounts are built.

    Returns True when the target partitions exist and were updated.
    """
    target_date = str(target_date).replace("-", "")[:8]
    l1p = partition_path(root, "6_ml_datasets/l1_factors", target_date)
    l2p = partition_path(root, "6_ml_datasets/l1_l2_factors", target_date)
    instp = instrument_path(root, target_date)
    if not (l1p.is_file() and l2p.is_file() and instp.is_file()):
        return False
    try:
        l1df = pd.read_parquet(l1p)
        l2df = pd.read_parquet(l2p)
        apply_netflow_ranks(root, target_date, l1df, l2df)
        atomic_write_parquet(l1df, l1p)
        atomic_write_parquet(l2df, l2p)
        return True
    except Exception:  # noqa: BLE001
        return False


def _pivot(
    df: pd.DataFrame, value_cols: list[str], symbols: list[str], end_date: str
) -> dict[str, pd.DataFrame]:
    sub = df[df["symbol"].isin(symbols)].copy()
    sub["time"] = pd.to_datetime(sub["time"])
    sub = sub[sub["time"] <= pd.Timestamp(end_date)]
    sub = sub.drop_duplicates(["time", "symbol"], keep="last")
    return {
        col: sub.pivot(index="time", columns="symbol", values=col).sort_index()
        for col in value_cols
    }


def _ema_df(df: pd.DataFrame, span: int) -> pd.DataFrame:
    return df.ewm(span=span, adjust=False).mean()


def _rsi_price(c: pd.DataFrame, n: int) -> pd.DataFrame:
    d = c.diff()
    gain = d.clip(lower=0)
    loss = (-d).clip(lower=0)
    ag = gain.ewm(alpha=1.0 / n, adjust=False).mean()
    al = loss.ewm(alpha=1.0 / n, adjust=False).mean()
    rs = ag / al.replace(0, np.nan)
    out = 100.0 - 100.0 / (1.0 + rs)
    return out


def _rsi_ret(ret: pd.DataFrame, n: int) -> pd.DataFrame:
    gain = ret.clip(lower=0)
    loss = (-ret).clip(lower=0)
    ag = gain.ewm(alpha=1.0 / n, adjust=False).mean()
    al = loss.ewm(alpha=1.0 / n, adjust=False).mean()
    rs = ag / al.replace(0, np.nan)
    out = 100.0 - 100.0 / (1.0 + rs)
    return out.mask((al == 0) & (ag > 0), 100.0)


def _adx(
    h: pd.DataFrame, low: pd.DataFrame, c: pd.DataFrame, n: int = 14
) -> pd.DataFrame:
    up = h.diff()
    down = -low.diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    pdm = pd.DataFrame(plus_dm, index=h.index, columns=h.columns)
    mdm = pd.DataFrame(minus_dm, index=h.index, columns=h.columns)
    prev = c.shift(1)
    tr = pd.DataFrame(
        np.maximum(
            np.maximum((h - low).to_numpy(), (h - prev).abs().to_numpy()),
            (low - prev).abs().to_numpy(),
        ),
        index=h.index,
        columns=h.columns,
    )
    atr = tr.fillna(h - low).ewm(alpha=1.0 / n, adjust=False).mean()
    pdi = 100.0 * pdm.ewm(alpha=1.0 / n, adjust=False).mean() / atr.replace(0, np.nan)
    mdi = 100.0 * mdm.ewm(alpha=1.0 / n, adjust=False).mean() / atr.replace(0, np.nan)
    dx = (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan) * 100.0
    return dx.ewm(alpha=1.0 / n, adjust=False).mean()


def _cci(
    h: pd.DataFrame, low: pd.DataFrame, c: pd.DataFrame, n: int = 20
) -> pd.DataFrame:
    tp = (h + low + c) / 3.0
    ma = tp.rolling(n, min_periods=n // 2).mean()
    # QuantDB official CCI uses rolling mean of |TP - rolling_mean(TP)|, not window-centered MAD.
    md = (tp - ma).abs().rolling(n, min_periods=n // 2).mean()
    return (tp - ma) / (0.015 * md.replace(0, np.nan))


def _chip_distribution(
    h: np.ndarray,
    low: np.ndarray,
    v: np.ndarray,
    close: np.ndarray,
    n_bins: int = 100,
    *,
    total_out: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chip cost distribution on a 100-bin price grid (official QuantDB convention).

    Each day's volume is decayed by 0.97**age and spread uniformly over the
    price bins whose centers fall inside that day's [low, high] range. The grid
    spans the rolling window's lowest low to highest high. Returns
    (profit_ratio, cost_90_width, bin_step). Optionally expose the histogram
    totals for comparing independently binned 5- and 20-day windows.
    """
    high = np.asarray(h, dtype=float)
    low = np.asarray(low, dtype=float)
    t_len, n_stock = high.shape
    lo_g = np.min(low, axis=0, where=np.isfinite(low), initial=np.inf)
    hi_g = np.max(high, axis=0, where=np.isfinite(high), initial=-np.inf)
    valid_range = hi_g > lo_g
    lo_g[~valid_range] = np.nan
    hi_g[~valid_range] = np.nan
    step = (hi_g - lo_g) / n_bins
    edges = np.linspace(lo_g, hi_g, n_bins + 1, axis=1)
    centers = ((edges[:, :-1] + edges[:, 1:]) / 2.0).copy(order="C")

    weights = np.where(
        np.isfinite(high) & np.isfinite(low),
        (0.97 ** np.arange(t_len - 1, -1, -1))[:, None] * np.nan_to_num(v, nan=0.0),
        0.0,
    )
    # Keep chronological additions in each bin. Prefix sums of range
    # differences change the rounded mass even in otherwise empty bins.
    hist = np.zeros((n_stock, n_bins), dtype=float)
    for t in range(t_len):
        inside = (centers >= low[t, :, None]) & (centers <= high[t, :, None])
        count = inside.sum(axis=1)
        empty = (count == 0) & (weights[t] > 0) & valid_range
        if empty.any():
            # A flat bar occupies its price bin (right side on an edge).
            # A narrow non-flat bar between centers starts at the next center.
            price = low[t, empty, None]
            flat = low[t, empty] == high[t, empty]
            pos = np.where(
                flat,
                (edges[empty, 1:] <= price).sum(axis=1),
                (centers[empty] < price).sum(axis=1),
            )
            inside[empty, np.minimum(pos, n_bins - 1)] = True
            count[empty] = 1
        share = np.maximum(weights[t], 0.0) / np.maximum(count, 1)
        np.add(hist, share[:, None], out=hist, where=inside)

    total = hist.sum(axis=1)
    good = valid_range & (total > 0)
    if total_out is not None:
        total_out[:] = np.where(good, total, np.nan)

    profit = np.full(n_stock, np.nan, dtype=float)
    cut = (centers < close[:, None]).sum(axis=1)
    # NumPy's pairwise reduction depends on the actual length of the slice.
    for j in np.flatnonzero(good & np.isfinite(close)):
        profit[j] = hist[j, : cut[j]].sum() / total[j]

    width = np.full(n_stock, np.nan, dtype=float)
    if good.any():
        gi = np.nonzero(good)[0]
        p_sub = hist[gi].cumsum(axis=1) / total[gi, None]
        j05 = (p_sub >= 0.05).argmax(axis=1)
        j95 = (p_sub >= 0.95).argmax(axis=1)
        width[gi] = centers[gi, j95] - centers[gi, j05]
    return profit, width, step


def _chip_factors(
    o: pd.DataFrame,
    h: pd.DataFrame,
    low: pd.DataFrame,
    c: pd.DataFrame,
    v: pd.DataFrame,
    turn1: pd.DataFrame | None = None,
) -> dict[str, pd.Series]:
    """Chip distribution factors (exact QuantDB formula on 100 price bins)."""
    symbols = list(c.columns)
    h_arr = h.to_numpy(dtype=float)
    l_arr = low.to_numpy(dtype=float)
    v_arr = v.to_numpy(dtype=float)
    c_arr = c.to_numpy(dtype=float)
    n_days = len(c)
    target_close = c_arr[-1]

    def window(n: int):
        return h_arr[-n:], l_arr[-n:], v_arr[-n:]

    floating = np.full(len(symbols), np.nan)
    if n_days >= 20:
        total20 = np.empty(len(symbols))
        total5 = np.empty(len(symbols))
        pr20, width20, _ = _chip_distribution(
            *window(20), target_close, total_out=total20
        )
        _chip_distribution(*window(5), target_close, total_out=total5)
        floating = total5 / total20
    else:
        pr20 = np.full(len(symbols), np.nan)
        width20 = np.full(len(symbols), np.nan)
    pr60 = np.full(len(symbols), np.nan)
    if n_days >= 60:
        pr60, _, _ = _chip_distribution(*window(60), target_close)

    # chip_profit_delta_5 = profit_ratio_20(t) - profit_ratio_20(t-5)
    delta5 = np.full(len(symbols), np.nan)
    if n_days >= 25:
        pr20_prev, _, _ = _chip_distribution(
            h_arr[-25:-5], l_arr[-25:-5], v_arr[-25:-5], c_arr[-6]
        )
        delta5 = pr20 - pr20_prev

    conc = width20 / np.where(
        np.isfinite(target_close) & (target_close != 0), target_close, np.nan
    )
    res = {
        "chip_profit_ratio_20": pr20,
        "chip_profit_ratio_60": pr60,
        "chip_concentration_20": conc,
        "chip_floating_ratio": floating,
        "chip_cost_90_width": width20,
        "chip_profit_delta_5": delta5,
    }
    return {k: pd.Series(v, index=symbols) for k, v in res.items()}


def _benchmark_returns(root: Path, close: pd.DataFrame) -> pd.DataFrame:
    """Align index returns to real dates before gathering per-stock bars."""
    # A suspended stock may need older bars to reach 250 observations.
    # The index has its own 250-session window, with 249 daily returns.
    calendar = close.index[-250:]
    prices = {}
    for ts in calendar:
        path = partition_path(root, "1_kline_data/index_daily", ts.strftime("%Y%m%d"))
        if path.is_file():
            bars = pd.read_parquet(path, columns=["symbol", "close"])
            values = bars.loc[bars.symbol == "000905.SH", "close"]
            if not values.empty:
                prices[ts] = float(values.iloc[0])
    daily = (
        pd.Series(prices, dtype=float).reindex(calendar).pct_change(fill_method=None)
    )
    if daily.count() < 30:
        daily = close.loc[calendar].pct_change(fill_method=None).mean(axis=1)
    daily = daily.reindex(close.index)
    return pd.DataFrame(
        np.broadcast_to(daily.to_numpy()[:, None], close.shape),
        index=close.index,
        columns=close.columns,
    )


def _clip_cross_section(frame: pd.DataFrame) -> None:
    """Apply the daily caps after all raw ratios, ranks and groups are formed."""
    extra = {
        "ind_strength_20",
        "ind_dispersion_20",
        "ind_breadth_up_20",
        "ind_volume_ratio_20",
        "ind_concentration",
        "ind_relative_momentum_20",
        "ind_momentum_decay",
        "concept_momentum_top3",
        "concept_volume_ratio",
    }
    families = (
        "turn_",
        "amt_",
        "mfi_",
        "obv_",
        "mom_",
        "vol_",
        "tech_",
        "fun_",
        "chip_",
        "style_",
    )
    cols = [
        k
        for k in frame
        if k in extra
        or (k.startswith(families) and k not in {"fun_mv_rank", "fun_value_zscore"})
    ]
    if not cols:
        return
    values = frame[cols]
    # Keep a signed infinite growth ratio in the tail until after clipping.
    # Missing observations are excluded independently in each column.
    with np.errstate(invalid="ignore"):
        lo, hi = values.quantile([0.01, 0.99]).to_numpy()
    frame[cols] = values.clip(lo, hi, axis=1).replace([np.inf, -np.inf], np.nan)


def _market_return_mean(returns, history, target_time, *, sessions=75):
    """Keep missing slots on a trailing symbol axis for the market mean only.

    The span is empirical. Inactive names carry no return or weight. Their
    positions affect pairwise summation in float64. Never add a historical
    name to an industry, a rank denominator, or the set of output rows.
    """
    if sessions <= 0:
        raise ValueError("Expected positive market history length")
    dates = pd.Index(history["time"].unique()).dropna().sort_values()
    dates = dates[dates <= target_time][-sessions:]
    if dates.empty:
        return returns.mean()
    rows = history.loc[
        history["time"].between(dates[0], dates[-1]), ["symbol", "close"]
    ]
    names = pd.Index(rows.loc[rows.close.notna(), "symbol"].unique())
    names = names[names.str.endswith((".SH", ".SZ"))]
    axis = names.union(returns.index).sort_values()
    return returns.reindex(axis).mean()


def _compact_history(frames, size=250):
    """Gather each instrument's last valid bars, keeping shares on the same dates."""
    close = frames[3]
    valid = np.logical_and.reduce([np.isfinite(x.to_numpy()) for x in frames[:5]])
    positions = np.where(valid, np.arange(len(close))[:, None], -1)
    positions.sort(axis=0)
    positions = positions[-size:]
    missing = positions < 0

    # The last row is today. Earlier rows are relative bar positions.
    # Gather the dated benchmark and capitalization with exactly the same indices.
    def gather(frame):
        values = np.take_along_axis(frame.to_numpy(dtype=float), positions, axis=0)
        values[missing] = np.nan
        return pd.DataFrame(
            values, index=close.index[-len(values) :], columns=close.columns
        )

    return tuple(gather(frame) for frame in frames)


def _opening_placeholders(root, day, history):
    """Find an isolated pre-listing 09:31 bar missing from daily history."""
    path = partition_path(root, "1_kline_data/min1_kline", day)
    if not path.is_file() or history.empty:
        return history.iloc[:0]
    import duckdb

    from .factor_dictionary import _is_stock_symbol

    with duckdb.connect() as conn:
        bars = conn.execute(
            """
            SELECT symbol, min(time) AS stamp, min(close) AS price
            FROM read_parquet(?)
            GROUP BY symbol
            HAVING count(*) = 1 AND min(volume) = 0 AND min(amount) = 0
                AND min(open) = min(close) AND min(high) = min(close)
                AND min(low) = min(close) AND min(close) > 0
                AND min(time) = ?
            """,
            [str(path), pd.Timestamp(day) + pd.Timedelta(hours=9, minutes=31)],
        ).fetchdf()
    if bars.empty:
        return history.iloc[:0]
    keep = bars.symbol.map(_is_stock_symbol) & ~bars.symbol.str.endswith(".BJ")
    keep &= ~bars.symbol.isin(history.symbol)
    bars = bars.loc[keep, ["symbol", "price"]]
    bars["time"] = pd.Timestamp(day)
    bars["volume"] = bars["amount"] = 0.0
    for col in ("open", "high", "low", "close"):
        bars[col] = bars.price
    return bars.reindex(columns=history.columns)


def _concept_factors(sector_concept, cols, ret5_arr, ret20_arr, amt_arr, flow_arr):
    """Use the same untrimmed stock panel for daily output and membership tests."""
    out = {}
    groups, stock_cids = _concept_groups(sector_concept, cols)
    n_stock = len(cols)
    n_g = len(groups)
    R_amt = np.full((n_stock, n_g), np.nan, dtype=np.float64)
    g_ret5 = np.full(n_g, np.nan)
    g_ret20 = np.full(n_g, np.nan)
    g_amt = np.zeros(n_g)
    for gi, idx in enumerate(groups):
        r5 = ret5_arr[idx]
        r20 = ret20_arr[idx]
        a = amt_arr[idx]
        g_ret5[gi] = float(np.nanmean(r5)) if np.isfinite(r5).any() else np.nan
        g_ret20[gi] = float(np.nanmean(r20)) if np.isfinite(r20).any() else np.nan
        g_amt[gi] = float(np.nansum(a))
        r_amt = pd.Series(a).rank(pct=True, method="average").to_numpy(dtype=float)
        R_amt[idx, gi] = r_amt
    total_amt_concept = float(np.nansum(amt_arr))
    total_amt_all = total_amt_concept if total_amt_concept > 0 else 1.0
    rank_amt_g = pd.Series(g_amt).rank(pct=True, method="average").to_numpy(dtype=float)
    rank_ret5_g = pd.Series(g_ret5).rank(method="average").to_numpy(dtype=float)
    rank_ret20_g = pd.Series(g_ret20).rank(method="average").to_numpy(dtype=float)
    hot = np.zeros(n_stock, dtype=float)
    mom3 = np.zeros(n_stock, dtype=float)
    exp1 = np.zeros(n_stock, dtype=float)
    rot = np.zeros(n_stock, dtype=float)
    crowd = np.zeros(n_stock, dtype=float)
    flow_rank = _concept_flow_ranks(groups, stock_cids, flow_arr)
    leader = np.zeros(n_stock, dtype=float)
    cross = np.ones(n_stock, dtype=float)
    volr = np.zeros(n_stock, dtype=float)
    for si, cids in enumerate(stock_cids):
        if not cids:
            continue
        cids_arr = np.asarray(cids, dtype=np.int64)
        r20 = g_ret20[cids_arr]
        fin = np.isfinite(r20)
        hot[si] = float(np.sum(r20[fin] > 0.03))
        if fin.any():
            vals = np.sort(r20[fin])[::-1][:3]
            mom3[si] = float(np.mean(vals))
            top_cid = int(cids_arr[int(np.nanargmax(r20))])
            exp1[si] = (
                float(R_amt[si, top_cid]) if np.isfinite(R_amt[si, top_cid]) else 0.0
            )
        rr5 = rank_ret5_g[cids_arr]
        rr20 = rank_ret20_g[cids_arr]
        rdiff = np.abs(rr5 - rr20)
        rot[si] = float(np.nanmean(rdiff)) if np.isfinite(rdiff).any() else 0.0
        crowd[si] = (
            float(np.nanmax(rank_amt_g[cids_arr]))
            if np.isfinite(rank_amt_g[cids_arr]).any()
            else 0.0
        )
        ramt_vals = R_amt[si, cids_arr]
        leader[si] = (
            float(np.nanmean(ramt_vals)) if np.isfinite(ramt_vals).any() else 0.0
        )
        volr[si] = float(np.nanmean(g_amt[cids_arr] / total_amt_all))
    out["concept_hot_score"] = pd.Series(hot, index=cols)
    out["concept_momentum_top3"] = pd.Series(mom3, index=cols)
    out["concept_exposure_top1"] = pd.Series(exp1, index=cols)
    out["concept_rotation_score"] = pd.Series(rot, index=cols)
    out["concept_crowding_max"] = pd.Series(crowd, index=cols)
    out["concept_diversity"] = pd.Series(
        [len(c) for c in stock_cids], index=cols, dtype=float
    )
    out["concept_flow_rank"] = pd.Series(flow_rank, index=cols)
    out["concept_leader_score"] = pd.Series(leader, index=cols)
    out["concept_cross_sector"] = pd.Series(cross, index=cols)
    out["concept_volume_ratio"] = pd.Series(volr, index=cols)
    return out


def compute_l1_factors(
    root: Path,
    target_date: str,
    backward_hist: pd.DataFrame | None = None,
    unadjusted_hist: pd.DataFrame | None = None,
    valuation_target: pd.DataFrame | None = None,
    valuation_hist: pd.DataFrame | None = None,
    instrument_detail: pd.DataFrame | None = None,
    sector_concept: pd.DataFrame | None = None,
    prev_l1: pd.DataFrame | None = None,
    l2_flow_net: pd.Series | None = None,
) -> pd.DataFrame:
    target_date = str(target_date).replace("-", "")[:8]
    target_time = pd.Timestamp(target_date)
    universe = [
        s for s in universe_symbols(root, target_date) if not s.startswith("920")
    ]
    if backward_hist is None:
        backward_hist = load_daily_range(
            root,
            "1_kline_data/daily_backward",
            target_date,
            lookback=320,
            columns=[
                "symbol",
                "time",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "amount",
            ],
        )
    # A minute-only flat listing contributes to OHLC-derived caps and the
    # industry denominator, but has no daily valuation or published row.
    placeholders = _opening_placeholders(root, target_date, backward_hist)
    if not placeholders.empty:
        backward_hist = pd.concat([backward_hist, placeholders], ignore_index=True)
        universe = sorted(set(universe).union(placeholders.symbol))
    mats = _pivot(
        backward_hist,
        ["open", "high", "low", "close", "volume", "amount"],
        universe,
        target_date,
    )
    c = mats["close"].astype(float)
    h = mats["high"].astype(float)
    low = mats["low"].astype(float)
    o = mats["open"].astype(float)
    v = mats["volume"].astype(float)
    amt = mats["amount"].astype(float)
    if target_time not in c.index:
        return pd.DataFrame(columns=L1_COLUMNS)
    # ensure all columns have at least target row
    cols = list(c.columns)

    out: dict[str, pd.Series] = {}
    out["open"] = o.loc[target_time]
    out["high"] = h.loc[target_time]
    out["low"] = low.loc[target_time]
    out["close"] = c.loc[target_time]
    out["volume"] = v.loc[target_time]
    out["amount"] = amt.loc[target_time]

    # ---------- valuation history for turnover ----------
    if valuation_target is None:
        p = partition_path(root, "5_technical_derived/valuation", target_date)
        if p.is_file():
            valuation_target = pd.read_parquet(p)
        else:
            raise FileNotFoundError(f"missing target valuation: {p}")
    if valuation_hist is None:
        dates = [
            d
            for d in list_partition_dates(root, "5_technical_derived/valuation")
            if d < target_date
        ]
        chosen = dates[-(len(c) - 1) :] if len(c) > 1 else []
        frames = [
            pd.read_parquet(
                partition_path(root, "5_technical_derived/valuation", d),
                columns=["symbol", "time", "circulating_capital"],
            )
            for d in chosen
        ]
        valuation_hist = (
            pd.concat(frames, ignore_index=True)
            if frames
            else valuation_target.iloc[:0]
        )
    val_all = pd.concat([valuation_hist, valuation_target], ignore_index=True)
    val_mat = _pivot(val_all, ["circulating_capital"], cols, target_date)
    circ = (
        val_mat["circulating_capital"]
        .reindex(index=c.index, columns=cols)
        .astype(float)
    )
    benchmark = _benchmark_returns(root, c)
    aligned = (o, h, low, c, v, amt, circ, benchmark)
    o, h, low, c, v, amt, circ, market = _compact_history(aligned)
    del aligned, benchmark
    ret = c.pct_change()
    turn1 = v / circ.replace(0, np.nan)

    def roll_mean(df, n):
        return df.rolling(n, min_periods=max(2, n // 2)).mean()

    def roll_std(df, n):
        return df.rolling(n, min_periods=max(2, n // 2)).std()

    t1 = turn1
    for n in (3, 5, 10, 20, 60):
        out[f"turn_{n}"] = roll_mean(t1, n).loc[target_time]
    tmean20 = roll_mean(t1, 20)
    tstd20 = roll_std(t1, 20)
    out["turn_1"] = t1.loc[target_time]
    out["turn_std_20"] = tstd20.loc[target_time]
    out["turn_z_20"] = ((t1 - tmean20) / tstd20).loc[target_time]
    out["turn_ratio_1_5"] = (t1 / roll_mean(t1, 5)).loc[target_time]
    out["turn_ratio_1_20"] = (t1 / tmean20).loc[target_time]
    out["turn_trend_5_20"] = (roll_mean(t1, 5) / tmean20).loc[target_time]
    out["turn_acc_5"] = t1.rolling(5, min_periods=5).sum().loc[target_time]
    out["turn_acc_20"] = t1.rolling(20, min_periods=20).sum().loc[target_time]
    out["turn_breakout_20"] = (t1 / t1.rolling(20, min_periods=20).max()).loc[
        target_time
    ]
    mn20 = t1.rolling(20, min_periods=20).min()
    mx20 = t1.rolling(20, min_periods=20).max()
    out["turn_hl_pos_20"] = ((t1 - mn20) / (mx20 - mn20).replace(0, np.nan)).loc[
        target_time
    ]
    out["turn_high_days_10"] = (
        ((t1 > tmean20).astype(float).rolling(10, min_periods=10).sum().shift(1))
        .loc[target_time]
        .where(t1.loc[target_time].notna())
    )

    # ---------- amount factors ----------
    out["amt_log"] = np.log(amt.replace(0, np.nan)).loc[target_time]
    for n in (5, 20, 60):
        out[f"amt_ma_{n}"] = np.log(roll_mean(amt, n).replace(0, np.nan)).loc[
            target_time
        ]
    lma = np.log(amt.replace(0, np.nan))
    out["amt_z_20"] = ((lma - roll_mean(lma, 20)) / roll_std(lma, 20)).loc[target_time]
    out["amt_ratio_1_5"] = (amt / roll_mean(amt, 5)).loc[target_time]
    out["amt_ratio_1_20"] = (amt / roll_mean(amt, 20)).loc[target_time]
    out["amt_ratio_5_20"] = (roll_mean(amt, 5) / roll_mean(amt, 20)).loc[target_time]
    out["amt_skew_20"] = amt.rolling(20, min_periods=10).skew().loc[target_time]
    hl = (h - low).replace(0, np.nan)
    out["amt_close_pos"] = ((c - low) / hl).loc[target_time]
    sgn = np.sign(c.diff()).fillna(0.0)
    obv = (sgn * v).cumsum()
    for n in (5, 20):
        obv_delta = obv.diff(n)
        out[f"amt_net_flow_{n}"] = (obv_delta / v.rolling(n, min_periods=n).sum()).loc[
            target_time
        ]
    for n in (5, 20):
        amt_up = (amt * (ret > 0).astype(float)).rolling(n, min_periods=n).sum()
        out[f"amt_up_ratio_{n}"] = (amt_up / amt.rolling(n, min_periods=n).sum()).loc[
            target_time
        ]
    out["amt_high_days_10"] = (
        (
            (amt > roll_mean(amt, 20))
            .astype(float)
            .rolling(10, min_periods=10)
            .sum()
            .shift(1)
        )
        .loc[target_time]
        .where(amt.count() > 10)
    )
    tp = (h + low + c) / 3.0
    mf = tp * v
    pos_flow = mf.where(tp.diff() > 0, 0.0)
    neg_flow = mf.where(tp.diff() < 0, 0.0)
    pos14 = pos_flow.where(tp.notna()).rolling(14, min_periods=7).sum()
    neg14 = neg_flow.where(tp.notna()).rolling(14, min_periods=7).sum()
    out["mfi_14"] = (100.0 - 100.0 / (1.0 + pos14 / neg14.replace(0, np.nan))).loc[
        target_time
    ]
    # OBV slope over 20: target row only via dot product of last 20 rows
    x = np.arange(20, dtype=float)
    xc = x - x.mean()
    denom = float((xc**2).sum())
    if len(c) >= 20:
        obv_last = obv.iloc[-20:].to_numpy(dtype=float)
        v_last = v.iloc[-20:].to_numpy(dtype=float)
        slope = np.dot(xc, obv_last) / denom
        vmean20 = np.mean(v_last, axis=0)
        out["obv_slope_20"] = pd.Series(slope / vmean20, index=cols)
    else:
        out["obv_slope_20"] = pd.Series(np.nan, index=cols)
    out["amt_vol_ratio_20"] = (
        ret.rolling(20, min_periods=10).corr(v, pairwise=False).loc[target_time]
    )

    # ---------- momentum & volatility & technical ----------
    for n in (1, 3, 5, 10, 20, 60):
        out[f"mom_ret_{n}d"] = (c / c.shift(n) - 1.0).loc[target_time]
    ma5 = roll_mean(c, 5)
    ma20 = roll_mean(c, 20)
    out["mom_ma_gap_5"] = (c / ma5 - 1.0).loc[target_time]
    out["mom_ma_gap_20"] = (c / ma20 - 1.0).loc[target_time]
    ema12 = _ema_df(c, 12)
    ema26 = _ema_df(c, 26)
    dif = ema12 - ema26
    dea = dif.ewm(span=9, adjust=False).mean()
    out["mom_macd_dif"] = dif.loc[target_time]
    out["mom_macd_dea"] = dea.loc[target_time]
    out["mom_macd_hist"] = (2.0 * (dif - dea)).loc[target_time]
    out["mom_rsi_6"] = _rsi_price(c, 6).loc[target_time]
    out["mom_rsi_14"] = _rsi_price(c, 14).loc[target_time]
    low9 = low.rolling(9, min_periods=1).min()
    high9 = h.rolling(9, min_periods=1).max()
    rsv = (c - low9) / (high9 - low9).replace(0, np.nan) * 100.0
    rsv = rsv.where(high9 > low9, 50.0).where(high9.notna())
    # Official L1 KDJ uses EMA span=3 (alpha=0.5) in QuantDB.
    kdj_k = rsv.ewm(span=3, adjust=False).mean()
    kdj_d = kdj_k.ewm(span=3, adjust=False).mean()
    out["mom_kdj_k"] = kdj_k.loc[target_time]
    out["mom_kdj_d"] = kdj_d.loc[target_time]
    out["mom_kdj_j"] = (3.0 * kdj_k - 2.0 * kdj_d).loc[target_time]
    for n in (5, 10, 20):
        out[f"vol_std_{n}"] = roll_std(ret, n).loc[target_time]
    prev = c.shift(1)
    tr = pd.DataFrame(
        np.maximum(
            np.maximum((h - low).to_numpy(), (h - prev).abs().to_numpy()),
            (low - prev).abs().to_numpy(),
        ),
        index=c.index,
        columns=c.columns,
    )
    out["vol_atr_14"] = (
        tr.fillna(h - low).rolling(14, min_periods=7).mean().loc[target_time]
    )
    # np.square preserves the per-stock product even when pandas would
    # dispatch ** 2 on a large panel to an expression evaluator.
    hl2 = np.square(np.log(h / low.replace(0, np.nan)))
    out["vol_parkinson_20"] = np.sqrt(
        hl2.rolling(20, min_periods=10).mean() / (4.0 * np.log(2.0))
    ).loc[target_time]
    co2 = np.square(np.log(c / o.replace(0, np.nan)))
    gk_base = (0.5 * hl2 - (2.0 * np.log(2.0) - 1.0) * co2).clip(lower=0)
    out["vol_gk_20"] = np.sqrt(gk_base.rolling(20, min_periods=10).mean()).loc[
        target_time
    ]
    amp = (h - low) / c.replace(0, np.nan)
    out["vol_amp_1"] = amp.loc[target_time]
    out["vol_amp_20"] = amp.rolling(20, min_periods=20).mean().loc[target_time]
    std20 = roll_std(c, 20)
    bb_mid = ma20
    bb_up = bb_mid + 2.0 * std20
    bb_lo = bb_mid - 2.0 * std20
    out["tech_bb_width"] = ((bb_up - bb_lo) / bb_mid).loc[target_time]
    out["tech_bb_pos"] = ((c - bb_lo) / (bb_up - bb_lo).replace(0, np.nan)).loc[
        target_time
    ]
    # CCI target row: rolling mean of |TP - rolling_mean(TP)| (official QuantDB convention)
    cci_series = _cci(h, low, c, 20)
    out["tech_cci_20"] = cci_series.loc[target_time]
    out["tech_adx_14"] = _adx(h, low, c, 14).loc[target_time]
    out["tech_close_to_high_20"] = (1.0 - c / h.rolling(20, min_periods=20).max()).loc[
        target_time
    ]
    out["tech_max_drawdown_20"] = (1.0 - c / c.rolling(20, min_periods=20).max()).loc[
        target_time
    ]

    # ---------- fundamental ----------
    vdf = valuation_target.drop_duplicates("symbol").set_index("symbol").reindex(cols)
    out["fun_float_mv"] = pd.Series(
        np.log(vdf["float_mv"].astype(float).clip(lower=1)), index=cols
    )
    out["fun_total_mv"] = pd.Series(
        np.log(vdf["total_mv"].astype(float).clip(lower=1)), index=cols
    )
    out["fun_pe"] = vdf["pe_ttm"].astype(float)
    out["fun_pb"] = vdf["pb"].astype(float)
    out["fun_ep"] = vdf["net_profit_ttm"].astype(float) / vdf["total_mv"].astype(
        float
    ).replace(0, np.nan)
    out["fun_roe"] = (
        vdf["net_profit_ttm"].astype(float)
        / vdf["equity"].astype(float).replace(0, np.nan)
        * 100.0
    )
    # Fallback when quarterly disclosures are unavailable locally.
    growth_raw = pd.Series(np.nan, index=cols, dtype=float)
    one_year_ago = (target_time - pd.Timedelta(days=365)).strftime("%Y%m%d")
    val_dates = [
        d
        for d in list_partition_dates(root, "5_technical_derived/valuation")
        if d <= one_year_ago
    ]
    if val_dates:
        pvdf = pd.read_parquet(
            partition_path(root, "5_technical_derived/valuation", val_dates[-1]),
            columns=["symbol", "net_profit_ttm"],
        )
        pvdf["symbol"] = pvdf["symbol"].astype(str)
        np_prev = (
            pvdf.drop_duplicates("symbol")
            .set_index("symbol")["net_profit_ttm"]
            .astype(float)
            .reindex(cols)
        )
        np_cur = vdf["net_profit_ttm"].astype(float)
        growth_raw = (np_cur - np_prev) / np_prev.replace(0, np.nan) * 100.0
        growth_raw = growth_raw.where(np_prev.notna() & np_cur.notna())
    if not growth_raw.notna().any():
        if prev_l1 is None:
            dates = [
                d
                for d in list_partition_dates(root, "6_ml_datasets/l1_factors")
                if d < target_date
            ]
            if dates:
                prev_l1 = pd.read_parquet(
                    partition_path(root, "6_ml_datasets/l1_factors", dates[-1]),
                    columns=["symbol", "fun_np_growth"],
                )
        if prev_l1 is not None:
            pv = prev_l1.drop_duplicates("symbol").set_index("symbol").reindex(cols)
            growth_raw = pv.get("fun_np_growth", pd.Series(np.nan, index=cols)).astype(
                float
            )
    out["fun_np_growth"] = growth_raw
    out["fun_peg"] = out["fun_pe"] / growth_raw.replace(0, np.nan)
    # Apply report-date adjustments before grouping raw earnings multiples.
    financial = vdf.index.difference(placeholders.symbol, sort=False)
    for key in list(out):
        if key.startswith("fun_"):
            out[key] = out[key].reindex(financial)
    update_fundamentals(out, vdf.loc[financial], root, target_date)

    # ---------- chip ----------
    chip = _chip_factors(o, h, low, c, v, t1)
    has_chip_history = c.count() >= 20
    out.update({name: value.where(has_chip_history) for name, value in chip.items()})

    # ---------- style ----------
    for n in (20, 60):
        cov = ret.rolling(n, min_periods=n // 2).cov(market, pairwise=False)
        var = market.rolling(n, min_periods=n // 2).var()
        beta = cov / var.replace(0, np.nan)
        out[f"style_beta_{n}"] = beta.iloc[-1]
        if n == 20:
            residual = ret - beta * market
        # Both volatility horizons use the 20-bar residual series.
        out[f"style_idio_vol_{n}"] = roll_std(residual, n).iloc[-1]
    out["style_residual_ret_20"] = residual.rolling(20, min_periods=10).sum().iloc[-1]

    # L2 net inflow (万元) is required by official ind_netflow_rank_20 / concept_flow_rank.
    flow_arr = None
    if l2_flow_net is not None:
        flow_arr = l2_flow_net.reindex(cols).to_numpy(dtype=float)
    else:
        l2p = (
            root
            / "6_ml_datasets"
            / "l1_l2_factors"
            / f"dt={target_date}"
            / "data.parquet"
        )
        if l2p.is_file():
            try:
                l2df = pd.read_parquet(l2p, columns=["symbol", "flow_net_amount"])
                l2df["symbol"] = l2df["symbol"].astype(str)
                flow_arr = (
                    l2df.drop_duplicates("symbol")
                    .set_index("symbol")["flow_net_amount"]
                    .astype(float)
                    .reindex(cols)
                    .to_numpy(dtype=float)
                )
            except Exception:  # noqa: BLE001
                flow_arr = None
    if flow_arr is None or not np.isfinite(flow_arr).any():
        # Fallback before L2 is available: signed amount proxy (not official exact formula).
        flow_arr = (amt * sgn).loc[target_time].reindex(cols).to_numpy(dtype=float)

    # ---------- industry ----------
    if instrument_detail is None:
        p = instrument_path(root, target_date)
        instrument_detail = pd.read_parquet(p)
    inst = instrument_detail.copy()
    inst = inst.rename(columns={"Symbol": "symbol"})
    if "rs_hycode_sim" in inst.columns:
        ind_map = (
            inst.drop_duplicates("symbol")
            .set_index("symbol")["rs_hycode_sim"]
            .reindex(cols)
        )
    else:
        ind_map = pd.Series(index=cols, dtype=object)
    ind_map = ind_map.fillna("UNKNOWN")
    industries = sorted(ind_map.unique())
    n_ind = len(industries)
    stock_ret5 = c / c.shift(5) - 1.0
    stock_ret10 = c / c.shift(10) - 1.0
    stock_ret20 = c / c.shift(20) - 1.0
    # industry aggregate returns over N days from member stock returns at target
    ind_r5 = stock_ret5.loc[target_time].groupby(ind_map).mean()
    ind_r10 = stock_ret10.loc[target_time].groupby(ind_map).mean()
    ind_r20 = stock_ret20.loc[target_time].groupby(ind_map).mean()
    rank5 = ind_r5.rank(pct=True)
    rank10 = ind_r10.rank(pct=True)
    rank20 = ind_r20.rank(pct=True)
    mkt_r20 = _market_return_mean(
        stock_ret20.loc[target_time], backward_hist, target_time
    )
    out["ind_ret_5"] = pd.Series(ind_map.map(rank5), index=cols)
    out["ind_ret_10"] = pd.Series(ind_map.map(rank10), index=cols)
    out["ind_ret_20"] = pd.Series(ind_map.map(rank20), index=cols)
    out["ind_strength_20"] = (
        stock_ret20.loc[target_time] - pd.Series(ind_map.map(ind_r20), index=cols)
    ).to_numpy()
    # dispersion and breadth within industry
    s20 = stock_ret20.loc[target_time]
    out["ind_dispersion_20"] = (
        s20.groupby(ind_map)
        .std(ddof=1)
        .reindex(ind_map.values)
        .set_axis(cols)
        .to_numpy()
    )
    out["ind_breadth_up_20"] = (
        (s20 > 0)
        .groupby(ind_map)
        .mean()
        .reindex(ind_map.values)
        .set_axis(cols)
        .to_numpy()
    )
    # industry amount share and rank
    amt_target = amt.loc[target_time]
    ind_amt = amt_target.groupby(ind_map).sum()
    ind_share_rank = (ind_amt / ind_amt.sum()).rank(pct=True)
    out["ind_volume_ratio_20"] = pd.Series(
        ind_map.map(ind_share_rank), index=cols
    ).to_numpy()
    out["ind_crowding_20"] = out["ind_volume_ratio_20"]
    # industry net inflow rank from same-day L2 flow_net_amount (or proxy fallback)
    ind_nf = pd.Series(flow_arr, index=cols).groupby(ind_map).sum()
    out["ind_netflow_rank_20"] = pd.Series(
        ind_map.map(ind_nf.rank(pct=True)), index=cols
    ).to_numpy()
    # relative PE rank (industry median PE vs market median)
    pe_s = out["fun_pe"]
    pe_med_ind = pe_s.groupby(ind_map).median()
    pe_ratio = pe_med_ind / (
        pe_s.median() if pe_s.median() and np.isfinite(pe_s.median()) else np.nan
    )
    pe_rank = pe_ratio.rank(pct=True)
    out["ind_relative_pe"] = pd.Series(ind_map.map(pe_rank), index=cols).to_numpy()
    # concentration: top5 float_mv / total float_mv per industry
    fv = vdf["float_mv"].astype(float).fillna(0.0)
    ind_conc = {}
    for g in industries:
        vals = (
            fv[ind_map.index[ind_map == g].tolist()]
            .dropna()
            .sort_values(ascending=False)
        )
        ind_conc[g] = (
            float(vals.head(5).sum() / vals.sum())
            if len(vals) and vals.sum() > 0
            else np.nan
        )
    out["ind_concentration"] = pd.Series(
        ind_map.map(pd.Series(ind_conc)), index=cols
    ).to_numpy()
    out["ind_relative_momentum_20"] = pd.Series(
        ind_map.map(ind_r20 - mkt_r20), index=cols
    ).to_numpy()
    out["ind_momentum_decay"] = pd.Series(
        ind_map.map(ind_r5 - ind_r20), index=cols
    ).to_numpy()
    # careful rotation overwritten above; recompute properly
    r5m = pd.Series(ind_r5.rank().reindex(ind_map.values).to_numpy(), index=cols)
    r20m = pd.Series(ind_r20.rank().reindex(ind_map.values).to_numpy(), index=cols)
    out["ind_rotation_speed_20"] = (r5m - r20m).abs() / max(n_ind, 1)

    # ---------- concepts ----------
    if sector_concept is None:
        p = _concept_input(root, target_date)
        sector_concept = (
            pd.read_parquet(p)
            if p.is_file()
            else pd.DataFrame(
                columns=["SectorCode", "SectorName", "SectorType", "Symbol"]
            )
        )
    out.update(
        _concept_factors(
            sector_concept,
            cols,
            stock_ret5.loc[target_time].reindex(cols).to_numpy(dtype=float),
            stock_ret20.loc[target_time].reindex(cols).to_numpy(dtype=float),
            amt.loc[target_time].reindex(cols).to_numpy(dtype=float),
            flow_arr,
        )
    )

    out["time"] = pd.Series(target_time, index=cols)

    result = pd.DataFrame(
        {
            name: (
                series
                if isinstance(series, pd.Series)
                else pd.Series(series, index=cols)
            ).reindex(cols)
            for name, series in out.items()
        }
    )
    result.index.name = "symbol"
    result = result.reset_index()
    result["date"] = target_time
    result["time"] = target_time
    result = result.reindex(columns=L1_COLUMNS)
    # keep only rows with OHLCV present
    result = (
        result[result["close"].notna()].sort_values("symbol").reset_index(drop=True)
    )
    _clip_cross_section(result)
    if not placeholders.empty:
        result = result.loc[~result.symbol.isin(placeholders.symbol)].reset_index(
            drop=True
        )
    return result
