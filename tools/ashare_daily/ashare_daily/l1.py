"""L1 factor engine (119 columns) for A-share daily updates.

Validated against official QuantDB l1_factors (2026-12-18) where formulas are
deterministic from daily bars + valuation + industry/concept tables. Columns
whose upstream vendor definition is ambiguous are marked in the validation
report; this module produces a complete 119-column schema-compatible output.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .common import atomic_write_parquet, data_dir, list_partition_dates, load_daily_range, partition_path, universe_symbols

log = None  # lazy logging not required here

L1_COLUMNS = [
    "symbol", "date", "open", "high", "low", "close", "volume", "amount",
    "turn_1", "turn_3", "turn_5", "turn_10", "turn_20", "turn_60",
    "turn_std_20", "turn_z_20", "turn_ratio_1_5", "turn_ratio_1_20",
    "turn_trend_5_20", "turn_acc_5", "turn_acc_20", "turn_breakout_20",
    "turn_hl_pos_20", "turn_high_days_10",
    "amt_log", "amt_ma_5", "amt_ma_20", "amt_ma_60", "amt_z_20",
    "amt_ratio_1_5", "amt_ratio_1_20", "amt_ratio_5_20", "amt_skew_20",
    "amt_close_pos", "amt_net_flow_5", "amt_net_flow_20", "amt_up_ratio_5",
    "amt_up_ratio_20", "amt_high_days_10", "mfi_14", "obv_slope_20",
    "amt_vol_ratio_20",
    "mom_ret_1d", "mom_ret_3d", "mom_ret_5d", "mom_ret_10d", "mom_ret_20d",
    "mom_ret_60d", "mom_ma_gap_5", "mom_ma_gap_20", "mom_macd_dif",
    "mom_macd_dea", "mom_macd_hist", "mom_rsi_6", "mom_rsi_14",
    "mom_kdj_k", "mom_kdj_d", "mom_kdj_j",
    "vol_std_5", "vol_std_10", "vol_std_20", "vol_atr_14",
    "vol_parkinson_20", "vol_gk_20", "vol_amp_1", "vol_amp_20",
    "tech_bb_width", "tech_bb_pos", "tech_cci_20", "tech_adx_14",
    "tech_close_to_high_20", "tech_max_drawdown_20",
    "fun_float_mv", "fun_total_mv", "fun_mv_rank", "fun_pe", "fun_pb",
    "fun_bp", "fun_ep", "fun_value_zscore", "fun_roe", "fun_peg",
    "fun_np_growth",
    "chip_profit_ratio_20", "chip_profit_ratio_60", "chip_concentration_20",
    "chip_floating_ratio", "chip_cost_90_width", "chip_profit_delta_5",
    "style_beta_20", "style_beta_60", "style_idio_vol_20", "style_idio_vol_60",
    "style_residual_ret_20",
    "ind_ret_5", "ind_ret_10", "ind_ret_20", "ind_rotation_speed_20",
    "ind_strength_20", "ind_dispersion_20", "ind_breadth_up_20",
    "ind_volume_ratio_20", "ind_crowding_20", "ind_netflow_rank_20",
    "ind_relative_pe", "ind_concentration", "ind_relative_momentum_20",
    "ind_momentum_decay",
    "concept_hot_score", "concept_momentum_top3", "concept_exposure_top1",
    "concept_rotation_score", "concept_crowding_max", "concept_diversity",
    "concept_flow_rank", "concept_leader_score", "concept_cross_sector",
    "concept_volume_ratio",
    "time",
]


def update_netflow_rank_from_l2(root: Path, target_date: str) -> bool:
    """Patch L1/L1-L2 ``ind_netflow_rank_20`` after L2 flow_net_amount is built.

    Returns True when the target partitions exist and were updated.
    """
    target_date = str(target_date).replace("-", "")[:8]
    l1p = partition_path(root, "6_ml_datasets/l1_factors", target_date)
    l2p = partition_path(root, "6_ml_datasets/l1_l2_factors", target_date)
    instp = root / "2_base_sector" / "instrument_detail" / "instrument_list.parquet"
    if not (l1p.is_file() and l2p.is_file() and instp.is_file()):
        return False
    try:
        l1df = pd.read_parquet(l1p)
        l2df = pd.read_parquet(l2p)
        inst = pd.read_parquet(instp)
        l1df["symbol"] = l1df["symbol"].astype(str)
        l2df["symbol"] = l2df["symbol"].astype(str)
        inst["symbol"] = inst["Symbol"].astype(str)
        cols = l1df["symbol"].tolist()
        flow = (
            l2df.drop_duplicates("symbol").set_index("symbol")["flow_net_amount"]
            .astype(float).reindex(cols)
        )
        ind_map = (
            inst.drop_duplicates("symbol").set_index("symbol")["rs_hycode_sim"]
            .reindex(cols).fillna("UNKNOWN")
        )
        ind_flow = flow.groupby(ind_map).sum()
        ranks = ind_map.map(ind_flow.rank(pct=True)).to_numpy(dtype=float)
        l1df["ind_netflow_rank_20"] = ranks
        if "ind_netflow_rank_20" in l2df.columns:
            l2df["ind_netflow_rank_20"] = (
                l2df["symbol"].map(dict(zip(cols, ranks))).to_numpy(dtype=float)
            )
        atomic_write_parquet(l1df, l1p)
        atomic_write_parquet(l2df, l2p)
        return True
    except Exception:  # noqa: BLE001
        return False


def _pivot(df: pd.DataFrame, value_cols: list[str], symbols: list[str], end_date: str) -> dict[str, pd.DataFrame]:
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
    return out.mask((al == 0) & (ag > 0), 100.0)


def _rsi_ret(ret: pd.DataFrame, n: int) -> pd.DataFrame:
    gain = ret.clip(lower=0)
    loss = (-ret).clip(lower=0)
    ag = gain.ewm(alpha=1.0 / n, adjust=False).mean()
    al = loss.ewm(alpha=1.0 / n, adjust=False).mean()
    rs = ag / al.replace(0, np.nan)
    out = 100.0 - 100.0 / (1.0 + rs)
    return out.mask((al == 0) & (ag > 0), 100.0)


def _adx(h: pd.DataFrame, l: pd.DataFrame, c: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    up = h.diff()
    down = -l.diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    pdm = pd.DataFrame(plus_dm, index=h.index, columns=h.columns)
    mdm = pd.DataFrame(minus_dm, index=h.index, columns=h.columns)
    prev = c.shift(1)
    tr = pd.DataFrame(
        np.maximum(
            np.maximum((h - l).to_numpy(), (h - prev).abs().to_numpy()),
            (l - prev).abs().to_numpy(),
        ),
        index=h.index,
        columns=h.columns,
    )
    atr = tr.ewm(alpha=1.0 / n, adjust=False).mean()
    pdi = 100.0 * pdm.ewm(alpha=1.0 / n, adjust=False).mean() / atr.replace(0, np.nan)
    mdi = 100.0 * mdm.ewm(alpha=1.0 / n, adjust=False).mean() / atr.replace(0, np.nan)
    dx = 100.0 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1.0 / n, adjust=False).mean()


def _cci(h: pd.DataFrame, l: pd.DataFrame, c: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    tp = (h + l + c) / 3.0
    ma = tp.rolling(n, min_periods=n).mean()
    # QuantDB official CCI uses rolling mean of |TP - rolling_mean(TP)|, not window-centered MAD.
    md = (tp - ma).abs().rolling(n, min_periods=n).mean()
    return (tp - ma) / (0.015 * md.replace(0, np.nan))


def _chip_distribution(
    h: np.ndarray,
    l: np.ndarray,
    v: np.ndarray,
    close: np.ndarray,
    n_bins: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chip cost distribution on a 100-bin price grid (official QuantDB convention).

    Each day's volume is decayed by 0.97**age and spread uniformly over the
    price bins whose centers fall inside that day's [low, high] range. The grid
    spans the rolling window's lowest low to highest high. Returns
    (profit_ratio, cost_90_width, bin_step).
    """
    n_stock = h.shape[1]
    lo_g = np.nanmin(l, axis=0)
    hi_g = np.nanmax(h, axis=0)
    valid_range = np.isfinite(lo_g) & np.isfinite(hi_g)
    step = np.full(n_stock, np.nan, dtype=float)
    step[valid_range] = (hi_g[valid_range] - lo_g[valid_range]) / n_bins
    centers = np.full((n_stock, n_bins), np.nan, dtype=float)
    for j in np.nonzero(valid_range)[0]:
        edges = np.linspace(lo_g[j], hi_g[j], n_bins + 1)
        centers[j] = (edges[:-1] + edges[1:]) / 2.0

    t_len = h.shape[0]
    weights = np.where(
        np.isfinite(h) & np.isfinite(l),
        (0.97 ** np.arange(t_len - 1, -1, -1))[:, None] * np.nan_to_num(v, nan=0.0),
        0.0,
    )
    diff = np.zeros((n_stock, n_bins + 1), dtype=float)
    for t in range(t_len):
        ok = np.isfinite(h[t]) & np.isfinite(l[t]) & (weights[t] > 0) & valid_range
        idx = np.nonzero(ok)[0]
        if idx.size == 0:
            continue
        c_sub = centers[idx]
        lo = l[t, idx][:, None]
        hi = h[t, idx][:, None]
        start = (c_sub < lo).sum(axis=1)
        end = (c_sub <= hi).sum(axis=1) - 1
        empty = end < start
        if empty.any():
            st = step[idx]
            mid = (l[t, idx] + h[t, idx]) / 2.0
            with np.errstate(divide="ignore", invalid="ignore"):
                mid_bin = np.floor((mid - lo_g[idx]) / np.where(st > 0, st, np.nan))
            mid_bin = np.nan_to_num(mid_bin, nan=0.0)
            mid_bin = np.clip(mid_bin, 0, n_bins - 1).astype(int)
            start = np.where(empty, mid_bin, start)
            end = np.where(empty, mid_bin, end)
        start = np.clip(start, 0, n_bins - 1).astype(int)
        end = np.clip(end, 0, n_bins - 1).astype(int)
        cnt = (end - start + 1).astype(float)
        val = weights[t, idx] / cnt
        diff[idx, start] += val
        diff[idx, end + 1] -= val

    hist = np.cumsum(diff[:, :n_bins], axis=1)
    total = hist.sum(axis=1)
    cum = np.cumsum(hist, axis=1)
    good = valid_range & (total > 0)
    prob = np.full_like(cum, np.nan)
    prob[good] = cum[good] / total[good, None]

    profit = np.full(n_stock, np.nan, dtype=float)
    jc = (centers < close[:, None]).sum(axis=1) - 1
    ok_close = good & np.isfinite(close)
    idx_ok = np.nonzero(ok_close)[0]
    if idx_ok.size:
        jc_v = jc[idx_ok]
        vals = np.where(
            jc_v < 0,
            0.0,
            np.where(jc_v >= n_bins - 1, 1.0, cum[idx_ok, np.clip(jc_v, 0, n_bins - 1)] / total[idx_ok]),
        )
        profit[idx_ok] = vals

    width = np.full(n_stock, np.nan, dtype=float)
    if good.any():
        gi = np.nonzero(good)[0]
        p_sub = prob[gi]
        j05 = (p_sub >= 0.05).argmax(axis=1)
        j95 = (p_sub >= 0.95).argmax(axis=1)
        width[gi] = (j95 - j05) * step[gi]
    return profit, width, step


def _chip_factors(
    o: pd.DataFrame,
    h: pd.DataFrame,
    l: pd.DataFrame,
    c: pd.DataFrame,
    v: pd.DataFrame,
    turn1: pd.DataFrame | None = None,
) -> dict[str, pd.Series]:
    """Chip distribution factors (exact QuantDB formula on 100 price bins)."""
    symbols = list(c.columns)
    h_arr = h.to_numpy(dtype=float)
    l_arr = l.to_numpy(dtype=float)
    v_arr = v.to_numpy(dtype=float)
    c_arr = c.to_numpy(dtype=float)
    n_days = len(c)
    target_close = c_arr[-1]

    def window(n: int):
        return h_arr[-n:], l_arr[-n:], v_arr[-n:]

    if n_days >= 20:
        pr20, width20, _ = _chip_distribution(*window(20), target_close)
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

    # chip_floating_ratio = weighted 5d turnover / weighted 20d turnover (0.97^age)
    floating = np.full(len(symbols), np.nan)
    if turn1 is not None and n_days >= 20:
        tr = np.nan_to_num(turn1.to_numpy(dtype=float)[-20:], nan=0.0)
        w20 = (0.97 ** np.arange(19, -1, -1))[:, None]
        w5 = (0.97 ** np.arange(4, -1, -1))[:, None]
        den = (tr * w20).sum(axis=0)
        num = (tr[-5:] * w5).sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            floating = np.where(den > 0, num / den, np.nan)

    conc = width20 / np.where(np.isfinite(target_close) & (target_close != 0), target_close, np.nan)
    res = {
        "chip_profit_ratio_20": pr20,
        "chip_profit_ratio_60": pr60,
        "chip_concentration_20": conc,
        "chip_floating_ratio": floating,
        "chip_cost_90_width": width20,
        "chip_profit_delta_5": delta5,
    }
    return {k: pd.Series(v, index=symbols) for k, v in res.items()}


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
    universe = [s for s in universe_symbols(root, target_date) if not s.startswith("920")]
    if backward_hist is None:
        backward_hist = load_daily_range(
            root, "1_kline_data/daily_backward", target_date, lookback=320,
            columns=["symbol", "time", "open", "high", "low", "close", "volume", "amount"],
        )
    mats = _pivot(backward_hist, ["open", "high", "low", "close", "volume", "amount"], universe, target_date)
    c = mats["close"].astype(float)
    h = mats["high"].astype(float)
    l = mats["low"].astype(float)
    o = mats["open"].astype(float)
    v = mats["volume"].astype(float)
    amt = mats["amount"].astype(float)
    if target_time not in c.index:
        return pd.DataFrame(columns=L1_COLUMNS)
    # ensure all columns have at least target row
    cols = list(c.columns)
    ret = c.pct_change()

    out: dict[str, pd.Series] = {}
    out["open"] = o.loc[target_time]
    out["high"] = h.loc[target_time]
    out["low"] = l.loc[target_time]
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
        dates = [d for d in list_partition_dates(root, "5_technical_derived/valuation") if d < target_date]
        chosen = dates[-90:]
        frames = [pd.read_parquet(partition_path(root, "5_technical_derived/valuation", d), columns=["symbol", "time", "circulating_capital", "total_capital", "total_mv", "float_mv", "net_profit_ttm", "revenue_ttm", "equity", "annual_net_profit", "pe_ttm", "pe_static", "pb", "ps_ttm", "dividend_rate"]) for d in chosen]
        valuation_hist = pd.concat(frames, ignore_index=True) if frames else valuation_target.copy()
    val_all = pd.concat([valuation_hist, valuation_target], ignore_index=True)
    val_all["time"] = pd.to_datetime(val_all["time"])
    val_mat = _pivot(val_all, ["circulating_capital", "total_capital"], cols, target_date)
    circ = val_mat["circulating_capital"].reindex(index=c.index, columns=cols).astype(float)
    turn1 = v / circ.replace(0, np.nan)

    def roll_mean(df, n):
        return df.rolling(n, min_periods=n).mean()

    def roll_std(df, n):
        return df.rolling(n, min_periods=n).std()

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
    out["turn_breakout_20"] = (t1 / t1.rolling(20, min_periods=20).max()).loc[target_time]
    mn20 = t1.rolling(20, min_periods=20).min()
    mx20 = t1.rolling(20, min_periods=20).max()
    out["turn_hl_pos_20"] = ((t1 - mn20) / (mx20 - mn20).replace(0, np.nan)).loc[target_time]
    out["turn_high_days_10"] = (
        (t1 > tmean20).astype(float).rolling(10, min_periods=10).sum().shift(1)
    ).loc[target_time]

    # ---------- amount factors ----------
    out["amt_log"] = np.log(amt.replace(0, np.nan)).loc[target_time]
    for n in (5, 20, 60):
        out[f"amt_ma_{n}"] = np.log(roll_mean(amt, n)).loc[target_time]
    lma = np.log(amt.replace(0, np.nan))
    out["amt_z_20"] = ((lma - roll_mean(lma, 20)) / roll_std(lma, 20)).loc[target_time]
    out["amt_ratio_1_5"] = (amt / roll_mean(amt, 5)).loc[target_time]
    out["amt_ratio_1_20"] = (amt / roll_mean(amt, 20)).loc[target_time]
    out["amt_ratio_5_20"] = (roll_mean(amt, 5) / roll_mean(amt, 20)).loc[target_time]
    out["amt_skew_20"] = amt.rolling(20, min_periods=20).skew().loc[target_time]
    hl = (h - l).replace(0, np.nan)
    out["amt_close_pos"] = ((c - l) / hl).loc[target_time]
    sgn = np.sign(c.diff()).fillna(0.0)
    obv = (sgn * v).cumsum()
    for n in (5, 20):
        obv_delta = obv.diff(n)
        out[f"amt_net_flow_{n}"] = (obv_delta / v.rolling(n, min_periods=n).sum()).loc[target_time]
    for n in (5, 20):
        amt_up = (amt * (ret > 0).astype(float)).rolling(n, min_periods=n).sum()
        out[f"amt_up_ratio_{n}"] = (amt_up / amt.rolling(n, min_periods=n).sum()).loc[target_time]
    out["amt_high_days_10"] = (
        (amt > roll_mean(amt, 20)).astype(float).rolling(10, min_periods=10).sum().shift(1)
    ).loc[target_time]
    tp = (h + l + c) / 3.0
    mf = tp * v
    pos_flow = mf.where(tp.diff() > 0, 0.0)
    neg_flow = mf.where(tp.diff() < 0, 0.0)
    # guard earlier rows: use group-wise diff is impossible in matrix with gaps; simple
    pos14 = pos_flow.rolling(14, min_periods=14).sum()
    neg14 = neg_flow.rolling(14, min_periods=14).sum()
    out["mfi_14"] = (100.0 - 100.0 / (1.0 + pos14 / neg14.replace(0, np.nan))).loc[target_time]
    # OBV slope over 20: target row only via dot product of last 20 rows
    x = np.arange(20, dtype=float)
    xc = x - x.mean()
    denom = float((xc ** 2).sum())
    if len(c) >= 20:
        obv_last = obv.iloc[-20:].to_numpy(dtype=float)
        v_last = v.iloc[-20:].to_numpy(dtype=float)
        slope = np.dot(xc, obv_last) / denom
        vmean20 = np.mean(v_last, axis=0)
        out["obv_slope_20"] = pd.Series(slope / vmean20, index=cols)
        # rolling corr(ret, volume) target row
        r_last = ret.iloc[-20:].to_numpy(dtype=float)
        mr = np.nanmean(r_last, axis=0)
        mv = np.nanmean(v_last, axis=0)
        cov = np.nansum((r_last - mr) * (v_last - mv), axis=0)
        sr = np.sqrt(np.nansum((r_last - mr) ** 2, axis=0))
        sv = np.sqrt(np.nansum((v_last - mv) ** 2, axis=0))
        out["amt_vol_ratio_20"] = pd.Series(cov / (sr * sv), index=cols)
    else:
        out["obv_slope_20"] = pd.Series(np.nan, index=cols)
        out["amt_vol_ratio_20"] = pd.Series(np.nan, index=cols)

    # ---------- momentum & volatility & technical ----------
    for n in (1, 3, 5, 10, 20, 60):
        out[f"mom_ret_{n}d"] = (c / c.shift(n) - 1.0).loc[target_time]
    ma5 = c.rolling(5, min_periods=5).mean()
    ma20 = c.rolling(20, min_periods=20).mean()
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
    low9 = l.rolling(9, min_periods=9).min()
    high9 = h.rolling(9, min_periods=9).max()
    rsv = (c - low9) / (high9 - low9).replace(0, np.nan) * 100.0
    # Official L1 KDJ uses EMA span=3 (alpha=0.5) in QuantDB.
    kdj_k = rsv.ewm(span=3, adjust=False).mean()
    kdj_d = kdj_k.ewm(span=3, adjust=False).mean()
    out["mom_kdj_k"] = kdj_k.loc[target_time]
    out["mom_kdj_d"] = kdj_d.loc[target_time]
    out["mom_kdj_j"] = (3.0 * kdj_k - 2.0 * kdj_d).loc[target_time]
    for n in (5, 10, 20):
        out[f"vol_std_{n}"] = ret.rolling(n, min_periods=n).std().loc[target_time]
    prev = c.shift(1)
    tr = pd.DataFrame(
        np.maximum(
            np.maximum((h - l).to_numpy(), (h - prev).abs().to_numpy()),
            (l - prev).abs().to_numpy(),
        ),
        index=c.index, columns=c.columns,
    )
    out["vol_atr_14"] = tr.rolling(14, min_periods=14).mean().loc[target_time]
    lnhl = np.log(h / l.replace(0, np.nan))
    out["vol_parkinson_20"] = np.sqrt(
        ((lnhl ** 2) / (4.0 * np.log(2.0))).rolling(20, min_periods=20).mean()
    ).loc[target_time]
    lnco = np.log(c / o.replace(0, np.nan))
    gk_base = (0.5 * lnhl ** 2 - (2.0 * np.log(2.0) - 1.0) * lnco ** 2).clip(lower=0)
    out["vol_gk_20"] = np.sqrt(gk_base.rolling(20, min_periods=20).mean()).loc[target_time]
    amp = (h - l) / c.replace(0, np.nan)
    out["vol_amp_1"] = amp.loc[target_time]
    out["vol_amp_20"] = amp.rolling(20, min_periods=20).mean().loc[target_time]
    std20 = c.rolling(20, min_periods=20).std()
    bb_mid = ma20
    bb_up = bb_mid + 2.0 * std20
    bb_lo = bb_mid - 2.0 * std20
    out["tech_bb_width"] = ((bb_up - bb_lo) / bb_mid).loc[target_time]
    out["tech_bb_pos"] = ((c - bb_lo) / (bb_up - bb_lo).replace(0, np.nan)).loc[target_time]
    # CCI target row: rolling mean of |TP - rolling_mean(TP)| (official QuantDB convention)
    cci_series = _cci(h, l, c, 20)
    out["tech_cci_20"] = cci_series.loc[target_time]
    out["tech_adx_14"] = _adx(h, l, c, 14).loc[target_time]
    out["tech_close_to_high_20"] = (1.0 - c / h.rolling(20, min_periods=20).max()).loc[target_time]
    out["tech_max_drawdown_20"] = (1.0 - c / c.rolling(20, min_periods=20).max()).loc[target_time]

    # ---------- fundamental ----------
    vdf = valuation_target.drop_duplicates("symbol").set_index("symbol").reindex(cols)
    out["fun_float_mv"] = pd.Series(np.log(vdf["float_mv"].astype(float).clip(lower=1)), index=cols)
    out["fun_total_mv"] = pd.Series(np.log(vdf["total_mv"].astype(float).clip(lower=1)), index=cols)
    out["fun_mv_rank"] = vdf["float_mv"].astype(float).rank(pct=True)
    out["fun_pe"] = vdf["pe_ttm"].astype(float)
    out["fun_pb"] = vdf["pb"].astype(float)
    out["fun_bp"] = 1.0 / out["fun_pb"].replace(0, np.nan)
    out["fun_ep"] = vdf["net_profit_ttm"].astype(float) / vdf["total_mv"].astype(float).replace(0, np.nan)
    out["fun_roe"] = vdf["net_profit_ttm"].astype(float) / vdf["equity"].astype(float).replace(0, np.nan) * 100.0
    # zscore composite (cross-sectional z-scores of EP and BP)
    ep = out["fun_ep"]
    bp = out["fun_bp"]
    z_ep = (ep - ep.mean()) / ep.std(ddof=1)
    z_bp = (bp - bp.mean()) / bp.std(ddof=1)
    out["fun_value_zscore"] = (z_ep + z_bp) / 2.0
    # growth / peg from latest TTM net profit vs one year ago (official QuantDB formula)
    growth_raw = pd.Series(np.nan, index=cols, dtype=float)
    one_year_ago = (target_time - pd.Timedelta(days=365)).strftime("%Y%m%d")
    val_dates = [d for d in list_partition_dates(root, "5_technical_derived/valuation") if d <= one_year_ago]
    if val_dates:
        pvdf = pd.read_parquet(
            partition_path(root, "5_technical_derived/valuation", val_dates[-1]),
            columns=["symbol", "net_profit_ttm"],
        )
        pvdf["symbol"] = pvdf["symbol"].astype(str)
        np_prev = (
            pvdf.drop_duplicates("symbol").set_index("symbol")["net_profit_ttm"]
            .astype(float).reindex(cols)
        )
        np_cur = vdf["net_profit_ttm"].astype(float)
        growth_raw = (np_cur - np_prev) / np_prev.replace(0, np.nan) * 100.0
        growth_raw = growth_raw.where(np_prev.notna() & np_cur.notna())
    if not growth_raw.notna().any():
        if prev_l1 is None:
            dates = [d for d in list_partition_dates(root, "6_ml_datasets/l1_factors") if d < target_date]
            if dates:
                prev_l1 = pd.read_parquet(
                    partition_path(root, "6_ml_datasets/l1_factors", dates[-1]),
                    columns=["symbol", "fun_np_growth"],
                )
        if prev_l1 is not None:
            pv = prev_l1.drop_duplicates("symbol").set_index("symbol").reindex(cols)
            growth_raw = pv.get("fun_np_growth", pd.Series(np.nan, index=cols)).astype(float)
    out["fun_np_growth"] = growth_raw
    out["fun_peg"] = out["fun_pe"] / growth_raw.replace(0, np.nan)

    # ---------- chip ----------
    chip = _chip_factors(o, h, l, c, v, t1)
    out.update(chip)

    # ---------- style ----------
    # Official QuantDB style factors use CSI 500 (000905.SH) simple returns as market benchmark.
    bench_close: dict[pd.Timestamp, float] = {}
    for ts in c.index:
        ds = pd.Timestamp(ts).strftime("%Y%m%d")
        ip = root / "1_kline_data" / "index_daily" / f"dt={ds}" / "data.parquet"
        if not ip.is_file():
            continue
        idf = pd.read_parquet(ip, columns=["symbol", "time", "close"])
        row = idf[idf["symbol"].astype(str) == "000905.SH"]
        if len(row):
            bench_close[pd.Timestamp(row["time"].iloc[0])] = float(row["close"].iloc[0])
    bench_series = pd.Series(bench_close).reindex(c.index).astype(float)
    bench_ret = bench_series.pct_change()
    if bench_ret.notna().sum() < 30:
        bench_ret = ret.mean(axis=1)
    cov20 = ret.rolling(20, min_periods=20).cov(bench_ret)
    var20 = bench_ret.rolling(20, min_periods=20).var()
    beta20 = cov20.div(var20.replace(0, np.nan), axis=0)
    cov60 = ret.rolling(60, min_periods=60).cov(bench_ret)
    var60 = bench_ret.rolling(60, min_periods=60).var()
    beta60 = cov60.div(var60.replace(0, np.nan), axis=0)
    resid20 = ret.sub(beta20.mul(bench_ret, axis=0))
    out["style_beta_20"] = beta20.loc[target_time]
    out["style_beta_60"] = beta60.loc[target_time]
    out["style_idio_vol_20"] = resid20.rolling(20, min_periods=20).std().loc[target_time]
    out["style_idio_vol_60"] = resid20.rolling(60, min_periods=60).std().loc[target_time]
    out["style_residual_ret_20"] = resid20.rolling(20, min_periods=20).sum().loc[target_time]

    # L2 net inflow (万元) is required by official ind_netflow_rank_20 / concept_flow_rank.
    flow_arr = None
    if l2_flow_net is not None:
        flow_arr = l2_flow_net.reindex(cols).to_numpy(dtype=float)
    else:
        l2p = root / "6_ml_datasets" / "l1_l2_factors" / f"dt={target_date}" / "data.parquet"
        if l2p.is_file():
            try:
                l2df = pd.read_parquet(l2p, columns=["symbol", "flow_net_amount"])
                l2df["symbol"] = l2df["symbol"].astype(str)
                flow_arr = (
                    l2df.drop_duplicates("symbol").set_index("symbol")["flow_net_amount"]
                    .astype(float).reindex(cols).to_numpy(dtype=float)
                )
            except Exception:  # noqa: BLE001
                flow_arr = None
    if flow_arr is None or not np.isfinite(flow_arr).any():
        # Fallback before L2 is available: signed amount proxy (not official exact formula).
        flow_arr = (amt * sgn).loc[target_time].reindex(cols).to_numpy(dtype=float)

    # ---------- industry ----------
    if instrument_detail is None:
        p = root / "2_base_sector" / "instrument_detail" / "instrument_list.parquet"
        instrument_detail = pd.read_parquet(p)
    inst = instrument_detail.copy()
    inst = inst.rename(columns={"Symbol": "symbol"})
    if "rs_hycode_sim" in inst.columns:
        ind_map = inst.drop_duplicates("symbol").set_index("symbol")["rs_hycode_sim"].reindex(cols)
    else:
        ind_map = pd.Series(index=cols, dtype=object)
    ind_map = ind_map.fillna("UNKNOWN")
    industries = sorted(ind_map.unique())
    n_ind = len(industries)
    # industry daily returns: mean of member stock returns (equal-weight)
    ind_daily = pd.DataFrame(
        {g: ret.loc[:, ind_map.index[ind_map == g].tolist()].mean(axis=1) for g in industries},
        index=ret.index,
    )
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
    mkt_r20 = stock_ret20.loc[target_time].mean()
    out["ind_ret_5"] = pd.Series(ind_map.map(rank5), index=cols)
    out["ind_ret_10"] = pd.Series(ind_map.map(rank10), index=cols)
    out["ind_ret_20"] = pd.Series(ind_map.map(rank20), index=cols)
    out["ind_strength_20"] = (stock_ret20.loc[target_time] - pd.Series(ind_map.map(ind_r20), index=cols)).to_numpy()
    # dispersion and breadth within industry
    s20 = stock_ret20.loc[target_time]
    out["ind_dispersion_20"] = s20.groupby(ind_map).std(ddof=1).reindex(ind_map.values).set_axis(cols).to_numpy()
    out["ind_breadth_up_20"] = (s20 > 0).groupby(ind_map).mean().reindex(ind_map.values).set_axis(cols).to_numpy()
    # industry amount share and rank
    amt_target = amt.loc[target_time]
    ind_amt = amt_target.groupby(ind_map).sum()
    ind_share_rank = (ind_amt / ind_amt.sum()).rank(pct=True)
    out["ind_volume_ratio_20"] = pd.Series(ind_map.map(ind_share_rank), index=cols).to_numpy()
    out["ind_crowding_20"] = out["ind_volume_ratio_20"]
    # industry net inflow rank from same-day L2 flow_net_amount (or proxy fallback)
    ind_nf = pd.Series(flow_arr, index=cols).groupby(ind_map).sum()
    out["ind_netflow_rank_20"] = pd.Series(ind_map.map(ind_nf.rank(pct=True)), index=cols).to_numpy()
    # relative PE rank (industry median PE vs market median)
    pe_s = vdf["pe_ttm"].astype(float)
    pe_med_ind = pe_s.groupby(ind_map).median()
    pe_ratio = pe_med_ind / (pe_s.median() if pe_s.median() and np.isfinite(pe_s.median()) else np.nan)
    pe_rank = pe_ratio.rank(pct=True)
    out["ind_relative_pe"] = pd.Series(ind_map.map(pe_rank), index=cols).to_numpy()
    # concentration: top5 float_mv / total float_mv per industry
    fv = vdf["float_mv"].astype(float)
    ind_conc = {}
    for g in industries:
        vals = fv[ind_map.index[ind_map == g].tolist()].dropna().sort_values(ascending=False)
        ind_conc[g] = float(vals.head(5).sum() / vals.sum()) if len(vals) and vals.sum() > 0 else np.nan
    out["ind_concentration"] = pd.Series(ind_map.map(pd.Series(ind_conc)), index=cols).to_numpy()
    out["ind_relative_momentum_20"] = pd.Series(ind_map.map(ind_r20 - mkt_r20), index=cols).to_numpy()
    out["ind_momentum_decay"] = pd.Series(ind_map.map(ind_r5 - ind_r20), index=cols).to_numpy()
    # careful rotation overwritten above; recompute properly
    r5m = pd.Series(ind_r5.rank().reindex(ind_map.values).to_numpy(), index=cols)
    r20m = pd.Series(ind_r20.rank().reindex(ind_map.values).to_numpy(), index=cols)
    out["ind_rotation_speed_20"] = ((r5m - r20m).abs() / max(n_ind, 1))

    # ---------- concept (official QuantDB definitions calibrated against dt=20261218) ----------
    if sector_concept is None:
        p = root / "2_base_sector" / "sector_concept" / "sector_members.parquet"
        sector_concept = pd.read_parquet(p) if p.is_file() else pd.DataFrame(columns=["SectorCode", "SectorName", "SectorType", "Symbol"])
    concepts = sector_concept[sector_concept.get("SectorType") == "概念板块"] if "SectorType" in sector_concept.columns else sector_concept
    concepts = concepts[concepts["Symbol"].isin(cols)]
    pos = {s: i for i, s in enumerate(cols)}
    n_stock = len(cols)
    # Unique TDX concept membership per concept.
    concept_to_members: dict[str, list[int]] = {}
    for g, sub in concepts.groupby("SectorName"):
        idx = sorted({pos[s] for s in sub["Symbol"].astype(str) if s in pos})
        if idx:
            concept_to_members[str(g)] = idx
    g_names = sorted(concept_to_members)
    n_g = len(g_names)
    stock_cids: list[list[int]] = [[] for _ in range(n_stock)]
    R_amt = np.full((n_stock, n_g), np.nan, dtype=np.float64)
    g_ret5 = np.full(n_g, np.nan)
    g_ret20 = np.full(n_g, np.nan)
    g_amt = np.zeros(n_g)
    g_flow = np.zeros(n_g)
    ret5_arr = stock_ret5.loc[target_time].reindex(cols).to_numpy(dtype=float)
    ret20_arr = stock_ret20.loc[target_time].reindex(cols).to_numpy(dtype=float)
    amt_arr = amt.loc[target_time].reindex(cols).to_numpy(dtype=float)
    for gi, g in enumerate(g_names):
        idx = np.asarray(concept_to_members[g], dtype=np.int64)
        for si in idx:
            stock_cids[int(si)].append(gi)
        r5 = ret5_arr[idx]
        r20 = ret20_arr[idx]
        a = amt_arr[idx]
        f = flow_arr[idx]
        g_ret5[gi] = float(np.nanmean(r5)) if np.isfinite(r5).any() else np.nan
        g_ret20[gi] = float(np.nanmean(r20)) if np.isfinite(r20).any() else np.nan
        g_amt[gi] = float(np.nansum(a))
        g_flow[gi] = float(np.nansum(f))
        r_amt = pd.Series(a).rank(pct=True, method="average").to_numpy(dtype=float)
        R_amt[idx, gi] = r_amt
    total_amt_concept = float(np.nansum(amt_arr))
    total_amt_all = total_amt_concept if total_amt_concept > 0 else 1.0
    rank_amt_g = pd.Series(g_amt).rank(pct=True, method="average").to_numpy(dtype=float)
    rank_flow_g = pd.Series(g_flow).rank(pct=True, method="average").to_numpy(dtype=float)
    rank_ret5_g = pd.Series(g_ret5).rank(method="average").to_numpy(dtype=float)
    rank_ret20_g = pd.Series(g_ret20).rank(method="average").to_numpy(dtype=float)
    hot = np.zeros(n_stock, dtype=float)
    mom3 = np.zeros(n_stock, dtype=float)
    exp1 = np.zeros(n_stock, dtype=float)
    rot = np.zeros(n_stock, dtype=float)
    crowd = np.zeros(n_stock, dtype=float)
    flow_rank = np.zeros(n_stock, dtype=float)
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
            exp1[si] = float(R_amt[si, top_cid]) if np.isfinite(R_amt[si, top_cid]) else 0.0
        rr5 = rank_ret5_g[cids_arr]
        rr20 = rank_ret20_g[cids_arr]
        rdiff = np.abs(rr5 - rr20)
        rot[si] = float(np.nanmean(rdiff)) if np.isfinite(rdiff).any() else 0.0
        crowd[si] = float(np.nanmax(rank_amt_g[cids_arr])) if np.isfinite(rank_amt_g[cids_arr]).any() else 0.0
        flow_rank[si] = float(np.nanmean(rank_flow_g[cids_arr])) if np.isfinite(rank_flow_g[cids_arr]).any() else 0.0
        ramt_vals = R_amt[si, cids_arr]
        leader[si] = float(np.nanmean(ramt_vals)) if np.isfinite(ramt_vals).any() else 0.0
        volr[si] = float(np.nanmean(g_amt[cids_arr])) / total_amt_all
    out["concept_hot_score"] = pd.Series(hot, index=cols)
    out["concept_momentum_top3"] = pd.Series(mom3, index=cols)
    out["concept_exposure_top1"] = pd.Series(exp1, index=cols)
    out["concept_rotation_score"] = pd.Series(rot, index=cols)
    out["concept_crowding_max"] = pd.Series(crowd, index=cols)
    out["concept_diversity"] = pd.Series([len(c) for c in stock_cids], index=cols, dtype=float)
    out["concept_flow_rank"] = pd.Series(flow_rank, index=cols)
    out["concept_leader_score"] = pd.Series(leader, index=cols)
    out["concept_cross_sector"] = pd.Series(cross, index=cols)
    out["concept_volume_ratio"] = pd.Series(volr, index=cols)

    # ---------- official time-series recalculation on each stock's last 250 valid rows ----------
    n_compact = 250
    o_np = o.to_numpy(dtype=float)
    h_np = h.to_numpy(dtype=float)
    l_np = l.to_numpy(dtype=float)
    c_np = c.to_numpy(dtype=float)
    v_np = v.to_numpy(dtype=float)
    amt_np = amt.to_numpy(dtype=float)
    valid_hist = (
        np.isfinite(o_np) & np.isfinite(h_np) & np.isfinite(l_np)
        & np.isfinite(c_np) & np.isfinite(v_np)
    )
    comp = [np.full((n_compact, len(cols)), np.nan, dtype=float) for _ in range(6)]
    for j in range(len(cols)):
        pos = np.flatnonzero(valid_hist[:, j])
        if pos.size == 0:
            continue
        pos = pos[-n_compact:]
        start = n_compact - pos.size
        comp[0][start:, j] = o_np[pos, j]
        comp[1][start:, j] = h_np[pos, j]
        comp[2][start:, j] = l_np[pos, j]
        comp[3][start:, j] = c_np[pos, j]
        comp[4][start:, j] = v_np[pos, j]
        comp[5][start:, j] = amt_np[pos, j]
    o2d, h2d, l2d, c2d, v2d, amt2d = [pd.DataFrame(a, columns=cols) for a in comp]
    out["mom_rsi_6"] = _rsi_price(c2d, 6).iloc[-1]
    out["mom_rsi_14"] = _rsi_price(c2d, 14).iloc[-1]
    ema12_c = _ema_df(c2d, 12)
    ema26_c = _ema_df(c2d, 26)
    dif_c = ema12_c - ema26_c
    dea_c = dif_c.ewm(span=9, adjust=False).mean()
    out["mom_macd_dif"] = dif_c.iloc[-1]
    out["mom_macd_dea"] = dea_c.iloc[-1]
    out["mom_macd_hist"] = (2.0 * (dif_c - dea_c)).iloc[-1]
    low9_c = l2d.rolling(9, min_periods=1).min()
    high9_c = h2d.rolling(9, min_periods=1).max()
    den_c = high9_c - low9_c
    rsv_c = (c2d - low9_c) / den_c.replace(0, np.nan) * 100.0
    rsv_c = rsv_c.where(den_c > 0, 50.0).where(den_c.notna())
    kdj_k_c = rsv_c.ewm(span=3, adjust=False).mean()
    kdj_d_c = kdj_k_c.ewm(span=3, adjust=False).mean()
    out["mom_kdj_k"] = kdj_k_c.iloc[-1]
    out["mom_kdj_d"] = kdj_d_c.iloc[-1]
    out["mom_kdj_j"] = (3.0 * kdj_k_c - 2.0 * kdj_d_c).iloc[-1]
    out["tech_adx_14"] = _adx(h2d, l2d, c2d, 14).iloc[-1]
    tp_c = (h2d + l2d + c2d) / 3.0
    mf_c = tp_c * v2d
    pos_flow_c = mf_c.where(tp_c.diff() > 0, 0.0)
    neg_flow_c = mf_c.where(tp_c.diff() < 0, 0.0)
    pos14_c = pos_flow_c.rolling(14, min_periods=14).sum()
    neg14_c = neg_flow_c.rolling(14, min_periods=14).sum()
    out["mfi_14"] = (100.0 - 100.0 / (1.0 + pos14_c / neg14_c.replace(0, np.nan))).iloc[-1]
    ret_c = c2d.pct_change()
    r_last = ret_c.iloc[-20:].to_numpy(dtype=float)
    v_last = v2d.iloc[-20:].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        mr_c = np.nanmean(r_last, axis=0)
        mv_c = np.nanmean(v_last, axis=0)
        cov_c = np.nansum((r_last - mr_c) * (v_last - mv_c), axis=0)
        sr_c = np.sqrt(np.nansum((r_last - mr_c) ** 2, axis=0))
        sv_c = np.sqrt(np.nansum((v_last - mv_c) ** 2, axis=0))
        corr_c = cov_c / (sr_c * sv_c)
    out["amt_vol_ratio_20"] = pd.Series(corr_c, index=cols)
    amt_high_c = (
        (amt2d > amt2d.rolling(20, min_periods=20).mean()).astype(float)
        .rolling(10, min_periods=10).sum().shift(1)
    )
    out["amt_high_days_10"] = amt_high_c.iloc[-1]
    out["time"] = pd.Series(target_time, index=cols)

    result = pd.DataFrame({
        name: (series if isinstance(series, pd.Series) else pd.Series(series, index=cols)).reindex(cols)
        for name, series in out.items()
    })
    result.index.name = "symbol"
    result = result.reset_index()
    result["date"] = target_time
    result["time"] = target_time
    result = result.reindex(columns=L1_COLUMNS)
    # keep only rows with OHLCV present
    result = result[result["close"].notna()].sort_values("symbol").reset_index(drop=True)
    return result
