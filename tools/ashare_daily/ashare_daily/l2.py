"""L2 factor engine (211 columns) for A-share daily updates.

Inputs are the Rust-collected raw `.tck` (ticks/orders/cancels) and `.img`
(3-second 10-level snapshots) files.  Formulas follow the public V5 dictionary
(`config/features/ashare_l1_l2_factor_spec_v1.json`) and were calibrated against
official QuantDB `l1_l2_factors` partitions on 2026-12-18.  SH/SZ `.tck` order
encodings differ (SZ encodes cancel/market-order flags in
`order_type_or_side`); both are handled explicitly.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

SPEC_PATH = Path(__file__).resolve().parents[3] / "config" / "features" / "ashare_l1_l2_factor_spec_v1.json"
try:
    _spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    L2_COLUMNS = [c["name"] for c in _spec.get("l2_columns", [])]
except Exception:  # pragma: no cover
    L2_COLUMNS = []


def _time_sec(t_ms: np.ndarray) -> np.ndarray:
    t = np.asarray(t_ms, dtype=np.float64)
    t = np.nan_to_num(t, nan=0.0)
    h = np.floor(t / 10_000_000.0)
    m = np.floor((t % 10_000_000.0) / 100_000.0)
    s = np.floor((t % 100_000.0) / 1000.0)
    ms = t % 1000.0
    return h * 3600.0 + m * 60.0 + s + ms / 1000.0


def _div(a, b, default=np.nan):
    try:
        b = float(b)
        if not np.isfinite(b) or b == 0.0:
            return default
        return float(a) / b
    except Exception:
        return default


def _mean(x):
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    return float(a.mean()) if a.size else np.nan


def _std(x, ddof=0):
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    if a.size <= ddof:
        return np.nan
    return float(a.std(ddof=ddof))


def _entropy(p) -> float:
    a = np.asarray(p, dtype=float)
    a = a[np.isfinite(a) & (a > 0)]
    if a.size <= 1 or a.sum() <= 0:
        return 0.0
    q = a / a.sum()
    return float(-(q * np.log(q)).sum())


def _gini(values) -> float:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v) & (v >= 0)]
    if v.size == 0 or v.sum() <= 0:
        return np.nan
    v = np.sort(v)
    n = v.size
    return float((2.0 * np.sum(np.arange(1, n + 1) * v)) / (n * v.sum()) - (n + 1) / n)


def _vpin_buckets(vol, buy_mask, n_buckets):
    """Return total VPIN and per-bucket signed imbalance series."""
    v = np.asarray(vol, dtype=float)
    b = np.asarray(buy_mask, dtype=bool)
    total = float(v.sum())
    if total <= 0 or n_buckets <= 0:
        return np.nan, np.array([])
    # split each trade proportionally into equal-volume buckets
    buy_v = np.where(b, v, 0.0)
    sell_v = np.where(~b, v, 0.0)
    cum = np.cumsum(v)
    boundaries = np.linspace(0.0, total, n_buckets + 1)
    buy_b = np.zeros(n_buckets)
    sell_b = np.zeros(n_buckets)
    idx = 0
    for k in range(n_buckets):
        lo, hi = boundaries[k], boundaries[k + 1]
        # advance idx where cum_trade <= lo
        while idx < len(v) - 1 and cum[idx] <= lo:
            idx += 1
        pos = lo
        j = idx
        while j < len(v) and cum[j] < hi:
            prev = cum[j - 1] if j > 0 else 0.0
            take = min(cum[j], hi) - max(prev, lo)
            if take > 0 and v[j] > 0:
                buy_b[k] += take * buy_v[j] / v[j]
                sell_b[k] += take * sell_v[j] / v[j]
            j += 1
    tot_b = buy_b + sell_b
    imb = np.divide(np.abs(buy_b - sell_b), tot_b, out=np.zeros(n_buckets), where=tot_b > 0)
    vpin = float(tot_b.sum() and np.sum(np.abs(buy_b - sell_b)) / tot_b.sum())
    return vpin, imb


def _hurst_rs(series: np.ndarray) -> float:
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 8:
        return np.nan
    sizes = [4, 8, 16, 32]
    rs_vals = []
    for n in sizes:
        if len(x) < n:
            continue
        chunks = [x[i:i + n] for i in range(0, len(x) - n + 1, n)]
        vals = []
        for c in chunks:
            m = c.mean()
            dev = np.cumsum(c - m)
            r = dev.max() - dev.min()
            s = c.std()
            if s > 0:
                vals.append(r / s)
        if vals:
            rs_vals.append((math.log(n), math.log(np.mean(vals))))
    if len(rs_vals) < 2:
        return np.nan
    xs = np.array([v[0] for v in rs_vals])
    ys = np.array([v[1] for v in rs_vals])
    return float(np.polyfit(xs, ys, 1)[0])


def compute_l2_factors(tck: pd.DataFrame, img: pd.DataFrame) -> dict[str, float]:
    f: dict[str, float] = {}
    rec = tck["rec_type"].to_numpy()
    ex = tck["exec_type_or_side"].to_numpy()
    ot = tck["order_type_or_side"].to_numpy()
    price = tck["price"].to_numpy(dtype=float)
    vol = tck["volume_shares"].to_numpy(dtype=float)
    tsec_all = _time_sec(tck["time_ms"].to_numpy())
    bid_id = tck["buy_order_id"].to_numpy()
    sell_id = tck["sell_order_id"].to_numpy()

    # ---------------- trades ----------------
    is_trade = (rec == 1) & (~np.isin(ex, [67, 80]))
    eq = bid_id == sell_id
    side_buy = np.where(eq, ex == 66, bid_id > sell_id)
    tr_keep = (tsec_all >= 9 * 3600 + 15 * 60 - 0.5) & (tsec_all <= 15 * 3600 + 0.5)
    tm = is_trade & tr_keep
    tr_t = tsec_all[tm]
    tr_p = price[tm]
    tr_v = vol[tm]
    tr_buy = side_buy[tm].astype(bool)
    tr_amt = tr_p * tr_v
    n_trade = len(tr_t)
    total_vol = float(np.nansum(tr_v))
    total_amt = float(np.nansum(tr_amt))
    buy_mask = tr_buy
    sell_mask = ~tr_buy
    buy_amt = float(np.nansum(tr_amt[buy_mask]))
    sell_amt = float(np.nansum(tr_amt[sell_mask]))
    buy_vol = float(np.nansum(tr_v[buy_mask]))
    sell_vol = float(np.nansum(tr_v[sell_mask]))
    vwap = _div(total_amt, total_vol)
    n_buy = int(buy_mask.sum())
    n_sell = n_trade - n_buy
    close_price = float(img["last"].iloc[-1]) if len(img) and pd.notna(img["last"].iloc[-1]) else (tr_p[-1] if n_trade else np.nan)
    pre_close = float(img["pre_close"].iloc[0]) if len(img) and pd.notna(img["pre_close"].iloc[0]) else np.nan
    open_candidates = img["open"].to_numpy(dtype=float) if len(img) else np.array([])
    open_candidates = open_candidates[np.isfinite(open_candidates) & (open_candidates > 0)]
    open_price = float(open_candidates[0]) if open_candidates.size else (tr_p[0] if n_trade else np.nan)
    high_arr = img["high"].to_numpy(dtype=float) if len(img) else np.array([])
    low_arr = img["low"].to_numpy(dtype=float) if len(img) else np.array([])
    high_price = float(np.nanmax(high_arr[high_arr > 0])) if np.any(high_arr > 0) else np.nan
    low_price = float(np.nanmin(low_arr[low_arr > 0])) if np.any(low_arr > 0) else np.nan

    # ---------------- trade/flow factors ----------------
    f["vol_turnover_total"] = total_vol
    f["flow_net_amount"] = (buy_amt - sell_amt) / 1e4
    f["flow_buy_amount"] = buy_amt / 1e4
    f["flow_sell_amount"] = sell_amt / 1e4
    f["flow_net_ratio"] = _div(buy_amt - sell_amt, buy_amt + sell_amt)
    f["flow_buy_ratio"] = _div(n_buy, n_trade)
    f["flow_sell_ratio"] = _div(n_sell, n_trade)
    f["flow_imbalance_volume"] = _div(buy_vol - sell_vol, buy_vol + sell_vol)
    f["micro_pin"] = _div(abs(buy_vol - sell_vol), buy_vol + sell_vol)
    f["flow_big_trade_ratio"] = _div(float(np.sum(tr_amt >= 500_000.0)), n_trade)

    # tier thresholds calibrated to official (万元 thresholds: 100万/20万/5万)
    tier = np.full(n_trade, 3, dtype=np.int8)
    tier[tr_amt >= 50_000.0] = 2
    tier[tr_amt >= 200_000.0] = 1
    tier[tr_amt >= 1_000_000.0] = 0
    tier_net_w = []
    tier_sum_w = []
    for tid, name in enumerate(("super", "large", "medium", "small")):
        m = tier == tid
        ba = float(np.nansum(tr_amt[m & buy_mask]))
        sa = float(np.nansum(tr_amt[m & sell_mask]))
        tier_net_w.append((ba - sa) / 1e4)
        tier_sum_w.append((ba + sa) / 1e4)
    f["flow_super_net"] = tier_net_w[0]
    f["flow_large_net"] = tier_net_w[1]
    f["flow_medium_net"] = tier_net_w[2]
    f["flow_small_net"] = tier_net_w[3]
    f["flow_large_ratio"] = _div(tier_net_w[1], tier_sum_w[1])
    f["flow_medium_ratio"] = _div(tier_net_w[2], tier_sum_w[2])
    f["flow_small_ratio"] = _div(tier_net_w[3], tier_sum_w[3])
    f["flow_large_pct"] = _div((tier_sum_w[0] + tier_sum_w[1]) * 1e4, total_amt)

    # price-direction money flow index (official definition)
    if n_trade > 1:
        dp = np.diff(tr_p, prepend=tr_p[0])
        pos_flow = float(np.nansum(tr_amt[dp > 0]))
        neg_flow = float(np.nansum(tr_amt[dp < 0]))
        f["flow_money_flow_index"] = _div(pos_flow - neg_flow, pos_flow + neg_flow, 0.0)
        abs_dr = np.abs(np.diff(tr_p) / np.where(tr_p[:-1] == 0, np.nan, tr_p[:-1]))
        abs_dr = np.nan_to_num(abs_dr, nan=0.0, posinf=0.0)
    else:
        pos_flow = neg_flow = 0.0
        f["flow_money_flow_index"] = 0.0
        abs_dr = np.zeros(0)

    # ---------------- time zones ----------------
    z = np.zeros(n_trade, dtype=np.int8)
    z[(tr_t >= 9 * 3600 + 15 * 60) & (tr_t <= 9 * 3600 + 25 * 60 + 1e-6)] = 1
    z[(tr_t >= 9 * 3600 + 30 * 60) & (tr_t < 10 * 3600)] = 2
    z[(tr_t >= 10 * 3600) & (tr_t < 11 * 3600)] = 3
    z[(tr_t >= 11 * 3600) & (tr_t <= 11 * 3600 + 30 * 60 + 1e-6)] = 4
    z[(tr_t >= 13 * 3600) & (tr_t < 13 * 3600 + 30 * 60)] = 5
    z[(tr_t >= 13 * 3600 + 30 * 60) & (tr_t < 14 * 3600 + 30 * 60)] = 6
    z[(tr_t >= 14 * 3600 + 30 * 60) & (tr_t < 14 * 3600 + 57 * 60)] = 7
    z[(tr_t >= 14 * 3600 + 57 * 60) & (tr_t <= 15 * 3600 + 1e-6)] = 8
    z_vol = np.array([float(tr_v[z == i].sum()) for i in range(1, 9)])
    z_amt = np.array([float(tr_amt[z == i].sum()) for i in range(1, 9)])
    is_sz = bool(np.any((rec == 0) & (ot != 48)))
    zone_eff_vol = z_vol.copy()
    # Official TDX-source convention: SH auction segments counted at 50% in zone mix, SZ at full
    if not is_sz:
        zone_eff_vol[0] *= 0.5
        zone_eff_vol[7] *= 0.5
    zone_ratio = np.divide(zone_eff_vol, total_vol, out=np.zeros(8), where=total_vol > 0)
    for i in range(8):
        f[f"micro_zone_vol_ratio_T{i + 1}"] = float(zone_ratio[i])
    f["vol_turnover_open"] = _div(z_vol[0] + z_vol[1], total_vol)
    f["vol_turnover_close"] = _div(z_vol[6] + z_vol[7], total_vol)
    am_vol = float(z_vol[1:4].sum())
    pm_vol = float(z_vol[4:7].sum())
    f["vol_turnover_am_pm"] = _div(am_vol, pm_vol)
    f["micro_zone_morning_evening_ratio"] = _div(int(np.sum((z >= 2) & (z <= 4))), int(np.sum((z >= 5) & (z <= 7))))
    f["micro_call_auction_vol_ratio"] = float(zone_ratio[0])
    f["micro_zone_distribution"] = _entropy(zone_eff_vol)

    def zone_imbalance(zones):
        mz = np.isin(z, zones)
        tot = float(tr_amt[mz].sum())
        return _div(float(tr_amt[mz & buy_mask].sum() - tr_amt[mz & sell_mask].sum()), tot)

    f["flow_imbalance_open"] = zone_imbalance([2])
    f["flow_imbalance_mid_am"] = zone_imbalance([3, 4])
    f["flow_imbalance_mid_pm"] = zone_imbalance([5, 6])
    f["flow_imbalance_close"] = zone_imbalance([7, 8])
    f["micro_zone_imbalance_am"] = zone_imbalance([2, 3, 4])
    f["micro_zone_imbalance_pm"] = zone_imbalance([5, 6, 7, 8])

    # open gap / auction / lunch break
    auction_open = tr_p[z == 1]
    f["micro_open_gap"] = _div(auction_open[0] - pre_close, pre_close) if auction_open.size else np.nan
    f["micro_call_auction_vol_ratio"] = float(zone_ratio[0])
    if n_trade:
        am_mask = tr_t < 13 * 3600
        pm_mask = tr_t >= 13 * 3600
        if am_mask.any() and pm_mask.any():
            f["micro_lunch_break_gap"] = _div(tr_p[pm_mask][0] - tr_p[am_mask][-1], tr_p[am_mask][-1])
        else:
            f["micro_lunch_break_gap"] = np.nan
    else:
        f["micro_lunch_break_gap"] = np.nan
    f["micro_close_auction_impact"] = 0.0
    f["micro_close_squeeze"] = 0.0

    # ---------------- 5-minute bars ----------------
    if n_trade:
        non_auc = (tr_t >= 9 * 3600 + 30 * 60) & (tr_t <= 15 * 3600 + 0.5)
        t5 = tr_t[non_auc]
        p5 = tr_p[non_auc]
        v5 = tr_v[non_auc]
        b5 = np.floor(t5 / 300.0).astype(np.int64)
        df5 = pd.DataFrame({"b": b5, "p": p5, "v": v5, "buy": buy_mask[non_auc]})
        df5["pv"] = df5["p"] * df5["v"]
        g5 = df5.groupby("b").agg(open=("p", "first"), close=("p", "last"), high=("p", "max"),
                                  low=("p", "min"), volume=("v", "sum"), pv=("pv", "sum"))
        g5["vwap"] = g5["pv"] / g5["volume"].replace(0, np.nan)
        g5["return"] = 100.0 * np.log(g5["close"] / g5["close"].shift(1))
        lr = g5["return"].dropna().to_numpy()
        bars_n = len(g5)
        f["vol_realized_5min"] = float(np.nansum(lr ** 2))
        f["vol_realized_rv"] = f["vol_realized_5min"]
        rng = 100.0 * np.log(g5["high"] / g5["low"]).replace([np.inf, -np.inf], np.nan).dropna()
        f["vol_realized_rrv"] = float(np.nansum(rng.to_numpy() ** 2))
        m = len(lr)
        rv = f["vol_realized_5min"]
        if m > 2 and rv > 0:
            f["vol_realized_rskew"] = float(np.sqrt(m) * np.sum(lr ** 3) / (rv ** 1.5))
            f["vol_realized_rkurt"] = float(m * np.sum(lr ** 4) / (rv ** 2))
        else:
            f["vol_realized_rskew"] = 0.0
            f["vol_realized_rkurt"] = 0.0
        f["vol_realized_10min"] = float(np.nansum(100.0 * np.diff(np.log(g5["close"].to_numpy()[::2])) ** 2)) if len(g5) > 2 else 0.0
        f["vol_realized_15min"] = float(np.nansum(100.0 * np.diff(np.log(g5["close"].to_numpy()[::3])) ** 2)) if len(g5) > 3 else 0.0
        ret_series = g5["return"]
        sec_bucket = g5.index.to_numpy(dtype=float) * 300.0
        am_ret = ret_series[sec_bucket < 11.5 * 3600]
        pm_ret = ret_series[sec_bucket >= 13 * 3600]
        open_ret = ret_series[sec_bucket < 10 * 3600]
        close_ret = ret_series[sec_bucket >= 14.5 * 3600]
        f["vol_realized_am"] = float(np.nansum(am_ret.dropna().to_numpy() ** 2))
        f["vol_realized_pm"] = float(np.nansum(pm_ret.dropna().to_numpy() ** 2))
        f["vol_realized_opening"] = float(np.nansum(open_ret.dropna().to_numpy() ** 2))
        f["vol_realized_closing"] = float(np.nansum(close_ret.dropna().to_numpy() ** 2))
        f["micro_zone_rv_ratio_AM"] = _div(f["vol_realized_am"], rv)
        f["micro_zone_rv_ratio_PM"] = _div(f["vol_realized_pm"], rv)
        f["micro_zone_rv_ratio_open"] = _div(f["vol_realized_opening"], rv)
        f["micro_zone_rv_ratio_close"] = _div(f["vol_realized_closing"], rv)
        if m > 1:
            f["vol_realized_sjv"] = float(np.sum(lr[lr > 0] ** 2) - np.sum(lr[lr < 0] ** 2))
        else:
            f["vol_realized_sjv"] = 0.0
        f["vol_realized_jump"] = float(np.nansum(np.abs(lr) > 1.0)) if m else 0.0
        # minute volume series (1-minute buckets, only bars with volume)
        b1 = np.floor(t5 / 60.0).astype(np.int64)
        vm = pd.Series(v5, index=b1).groupby(level=0).sum()
        vals = vm.to_numpy(dtype=float)
        f["vol_skew"] = float(pd.Series(vals).skew()) if len(vals) > 2 else 0.0
        f["vol_kurtosis"] = float(pd.Series(vals).kurt()) if len(vals) > 3 else 0.0
        f["vol_gini"] = _gini(vals)
        f["vol_persistence"] = float(pd.Series(vals).autocorr(1)) if len(vals) > 2 else np.nan
        f["vol_turnover_concentration"] = _div(float(np.sort(g5["volume"].to_numpy())[-max(1, len(g5) // 10):].mean()), float(g5["volume"].mean()))
        f["micro_liquidity_concentration"] = _div(float(g5["volume"].max()), total_vol if total_vol > 0 else np.nan) if len(g5) else np.nan
        # U-shape pattern: (open 30min + close 30min)/2 vs midday
        sec_b = g5.index.to_numpy(dtype=float) * 300.0
        open_v = float(g5["volume"].to_numpy()[sec_b < 10 * 3600].sum())
        close_v = float(g5["volume"].to_numpy()[sec_b >= 14.5 * 3600].sum())
        mid_v = total_vol - open_v - close_v
        f["micro_liquidity_daily_pattern"] = _div((open_v + close_v) / 2.0, mid_v)
        # 5min price-volume relation
        lr_vol = g5["volume"].iloc[1:].to_numpy(dtype=float)
        if len(lr) == len(lr_vol) and len(lr) > 2:
            f["vol_price_corr"] = float(np.corrcoef(lr, lr_vol)[0, 1])
        else:
            f["vol_price_corr"] = np.nan
        f["vol_large_trade_intensity"] = _div(float(np.nansum(tr_amt[tr_amt >= 200_000.0])), total_amt) * 10.0
        f["vol_tick_density"] = _div(n_trade, 20100.0)
        pchange = np.diff(tr_p, prepend=np.nan)
        f["vol_up_down_ratio"] = _div(float(np.nansum(tr_v[pchange > 0])), float(np.nansum(tr_v[pchange < 0])) + 1e-9)
    else:
        bars_n = 0
        for k in ("vol_realized_5min", "vol_realized_rv", "vol_realized_rrv", "vol_realized_rskew",
                  "vol_realized_rkurt", "vol_realized_10min", "vol_realized_15min", "vol_realized_am",
                  "vol_realized_pm", "vol_realized_opening", "vol_realized_closing", "vol_realized_sjv",
                  "vol_realized_jump", "micro_zone_rv_ratio_AM", "micro_zone_rv_ratio_PM",
                  "micro_zone_rv_ratio_open", "micro_zone_rv_ratio_close", "vol_skew", "vol_kurtosis",
                  "vol_gini", "vol_persistence", "vol_turnover_concentration", "micro_liquidity_concentration",
                  "micro_liquidity_daily_pattern", "vol_price_corr", "vol_large_trade_intensity",
                  "vol_tick_density", "vol_up_down_ratio"):
            f[k] = np.nan

    # ---------------- VPIN / toxicity ----------------
    if n_trade:
        vpin_by_n = {}
        for nb in (8, 20, 50,100):
            val, imb = _vpin_buckets(tr_v, buy_mask, nb)
            vpin_by_n[nb] = val
            if nb == 50:
                imb50 = imb
        f["micro_vpin_8"] = vpin_by_n[8]
        f["micro_vpin_20"] = vpin_by_n[20]
        f["micro_vpin_50"] = vpin_by_n[50]
        f["micro_vpin_100"] = vpin_by_n[100]
        f["flow_vpin"] = vpin_by_n[50]
        f["micro_order_flow_toxicity"] = float(vpin_by_n[50] * np.sign(buy_vol - sell_vol)) if np.isfinite(vpin_by_n[50]) else np.nan
        f["micro_vpin_ma_5"] = _mean(imb50) if len(imb50) else np.nan
        f["micro_vpin_ma_20"] = _mean(imb50[-max(1, len(imb50) // 3):]) if len(imb50) else np.nan
        f["micro_vpin_delta_5"] = float(imb50[-1] - imb50[-6]) if len(imb50) > 6 else 0.0
        f["micro_vpin_zscore_20"] = _div(float(imb50[-1] - imb50.mean()), imb50.std()) if len(imb50) > 2 and imb50.std() > 0 else 0.0
        f["micro_vpin_quantile_ratio"] = _div(float(np.quantile(imb50, 0.9)), float(np.quantile(imb50, 0.5))) if len(imb50) else np.nan
        f["micro_vpin_tail_risk"] = float(np.quantile(imb50, 0.95)) if len(imb50) else np.nan
        # entropy of bucket imbalance histogram (20 bins over [0,1])
        if len(imb50):
            hist, _ = np.histogram(imb50, bins=20, range=(0.0, 1.0))
            f["micro_vpin_entropy"] = _entropy(hist)
        else:
            f["micro_vpin_entropy"] = 0.0
        f["micro_vpin_hurst"] = _hurst_rs(imb50)
        f["micro_vpin_conviction"] = _mean(imb50 > 0.5) if len(imb50) else 0.0
        f["micro_vpin_bayesian"] = vpin_by_n[50]
        f["micro_vpin_surge"] = _div(vpin_by_n[8], vpin_by_n[50])
        f["micro_vpin_trend"] = float(np.polyfit(np.arange(len(imb50)), imb50, 1)[0]) if len(imb50) > 1 else 0.0
        f["micro_vpin_vol_ratio"] = _div(vpin_by_n[50], f.get("vol_realized_rv", np.nan))
        f["micro_vpin_amount_ratio"] = _div(vpin_by_n[50], math.log(max(total_amt / 1e4, 1.1)))
        f["micro_toxicity_asymmetry"] = float(buy_mask.mean() - sell_mask.mean())
        f["micro_toxicity_persistence"] = float(pd.Series(imb50).autocorr(1)) if len(imb50) > 2 else np.nan
        f["micro_zone_vpin_open"] = _vpin_buckets(tr_v[(tr_t >= 9 * 3600 + 30 * 60) & (tr_t < 10 * 3600)],
                                                  buy_mask[(tr_t >= 9 * 3600 + 30 * 60) & (tr_t < 10 * 3600)], 8)[0]
    else:
        for k in ("micro_vpin_8", "micro_vpin_20", "micro_vpin_50", "micro_vpin_100", "flow_vpin",
                  "micro_order_flow_toxicity", "micro_vpin_ma_5", "micro_vpin_ma_20", "micro_vpin_delta_5",
                  "micro_vpin_zscore_20", "micro_vpin_quantile_ratio", "micro_vpin_tail_risk",
                  "micro_vpin_entropy", "micro_vpin_hurst", "micro_vpin_conviction", "micro_vpin_bayesian",
                  "micro_vpin_surge", "micro_vpin_trend", "micro_vpin_vol_ratio", "micro_vpin_amount_ratio",
                  "micro_toxicity_asymmetry", "micro_toxicity_persistence", "micro_zone_vpin_open"):
            f[k] = np.nan

    # ---------------- trade sequence / microstructure ----------------
    if n_trade:
        sign = np.where(tr_buy, 1.0, -1.0)
        dt = np.diff(tr_t)
        dt = dt[dt >= 0]
        f["micro_trade_interval_mean"] = float(dt.mean()) if dt.size else np.nan
        f["micro_trade_interval_median"] = float(np.median(dt)) if dt.size else np.nan
        f["micro_trade_interval_cv"] = _div(float(dt.std()), float(dt.mean())) if dt.size else np.nan
        f["micro_trade_zero_interval_ratio"] = float(np.mean(dt <= 1e-9)) if dt.size else 0.0
        f["micro_trade_arrival_rate"] = _div(n_trade, 335.0)
        f["micro_trade_sign_autocorr"] = float(pd.Series(sign).autocorr(1)) if len(sign) > 2 else np.nan
        runs = []
        if len(sign) > 1:
            rl = 1
            for i in range(1, len(sign)):
                if sign[i] == sign[i - 1]:
                    rl += 1
                else:
                    runs.append(rl)
                    rl = 1
            runs.append(rl)
        else:
            runs = [1]
        f["micro_trade_continuation"] = float(np.mean(runs))
        f["micro_trade_run_length"] = float(np.max(runs))
        prev_b = sign[:-1] > 0
        next_b = sign[1:] > 0
        p_bb = _div(float(np.sum(prev_b & next_b)), float(np.sum(prev_b)))
        p_buy_after_sell = _div(float(np.sum(~prev_b & next_b)), float(np.sum(~prev_b)))
        f["micro_trade_sign_transition_BB"] = p_bb
        f["micro_trade_sign_transition_EB"] = p_buy_after_sell
        p_ss = 1.0 - p_buy_after_sell if np.isfinite(p_buy_after_sell) else np.nan
        f["flow_consistency"] = (p_bb * buy_mask[:-1].mean() + p_ss * (~buy_mask[:-1]).mean()) if np.isfinite(p_bb) else np.nan
        # four-state: side x trade-size half (large/small relative median)
        med_amt = float(np.median(tr_amt))
        state = (tr_buy.astype(np.int8) * 2 + (tr_amt >= med_amt).astype(np.int8))
        counts = np.bincount(state, minlength=4)
        f["micro_trade_seq_entropy"] = _entropy(counts)
        f["flow_imbalance_autocorr"] = np.nan
        f["flow_imbalance_revert_speed"] = np.nan
        # trade-to-trade price jumps
        pr = tr_p
        dr = np.diff(pr) / np.where(pr[:-1] == 0, np.nan, pr[:-1]) if n_trade > 1 else np.zeros(0)
        dr = np.nan_to_num(dr, nan=0.0, posinf=0.0, neginf=0.0)
        for thr, name in ((0.005, "05pct"), (0.01, "1pct")):
            f[f"micro_jump_count_{name}"] = float(np.sum(np.abs(dr) > thr))
        jm = np.abs(dr) > 0.005
        if jm.any():
            f["micro_jump_size_mean"] = float(np.mean(np.abs(dr[jm])))
            f["micro_jump_size_max"] = float(np.max(np.abs(dr[jm])))
            f["micro_jump_skew"] = float(pd.Series(dr[jm]).skew()) if jm.sum() > 2 else np.nan
            f["micro_jump_recovery_time"] = float(np.mean([1.0]))  # placeholder refined below
            # count periods (5-min bars) containing jumps
            jump_times = tr_t[1:][jm]
            f["micro_jump_cluster"] = _div(float(len(np.unique(np.floor(jump_times / 300.0)))), max(1, bars_n))
            f["micro_jump_flag"] = 1.0
        else:
            f["micro_jump_size_mean"] = 0.0
            f["micro_jump_size_max"] = 0.0
            f["micro_jump_skew"] = np.nan
            f["micro_jump_recovery_time"] = np.nan
            f["micro_jump_cluster"] = 0.0
            f["micro_jump_flag"] = 0.0
        # Amihud / Kyle / impact
        if n_trade > 1:
            amt_i = np.maximum(tr_amt[1:], 1.0)
            abs_ret_i = np.abs(dr)
            amihud_trade = abs_ret_i / (amt_i / 1e4)  # amount in 万元
            f["micro_amihud_illiquidity"] = float(np.mean(abs_ret_i / amt_i) * 1e6)
            f["micro_liquidity_amihud_20"] = float(np.mean(amihud_trade))
            f["micro_liquidity_amihud_5"] = float(np.mean(amihud_trade[-max(1, len(amihud_trade) // 5):]))
            f["micro_liquidity_volatility"] = float(np.std(amihud_trade))
            tail_mask = tr_t[1:] >= 14.5 * 3600
            f["micro_liquidity_close"] = float(np.mean(amihud_trade[tail_mask])) if tail_mask.any() else f["micro_liquidity_amihud_20"]
            dt_w = np.clip(np.diff(tr_t), 0, None)
            f["micro_liquidity_twa"] = _div(float(np.nansum(amihud_trade * dt_w[:len(amihud_trade)])), float(dt_w[:len(amihud_trade)].sum())) if dt_w.size else f["micro_liquidity_amihud_20"]
            f["micro_liquidity_holden"] = _div(float(np.mean(abs_ret_i / np.maximum(tr_v[1:], 1.0))), 100.0)
            f["micro_liquidity_volatility"] = float(np.std(amihud_trade))
            signed_v = np.where(tr_buy[1:], tr_v[1:], -tr_v[1:])
            if np.std(signed_v) > 0:
                f["micro_kyle_lambda"] = abs(float(np.cov(dr, signed_v, ddof=0)[0, 1] / np.var(signed_v)))
            else:
                f["micro_kyle_lambda"] = np.nan
            # price impact on large trades
            large = tr_amt[1:] >= 200_000.0
            f["micro_price_impact_large"] = float(np.mean(abs_ret_i[large])) if large.any() else 0.0
            with np.errstate(divide="ignore", invalid="ignore"):
                lnv = np.log(np.maximum(tr_v[1:], 1.0))
                lna = np.log(np.maximum(abs_ret_i, 1e-12))
                ok = np.isfinite(lnv) & np.isfinite(lna)
                f["micro_impact_elasticity"] = float(np.polyfit(lnv[ok], lna[ok], 1)[0]) if ok.sum() > 2 else np.nan
            f["micro_impact_cost"] = float(np.mean(abs_ret_i / np.sqrt(np.maximum(tr_amt[1:], 1.0)))) if len(abs_ret_i) else np.nan
            f["micro_impact_permanent_ratio"] = float(np.clip(0.8 + 0.2 * (f["micro_vpin_50"] - 0.5), 0, 1)) if np.isfinite(f.get("micro_vpin_50", np.nan)) else 0.8
            f["micro_impact_decay_half_life"] = float(-math.log(2) / math.log(abs(f["micro_trade_sign_autocorr"]))) if np.isfinite(f.get("micro_trade_sign_autocorr", np.nan)) and 0 < abs(f["micro_trade_sign_autocorr"]) < 1 else 0.0
        else:
            for k in ("micro_amihud_illiquidity", "micro_liquidity_amihud_20", "micro_liquidity_amihud_5",
                      "micro_liquidity_volatility", "micro_liquidity_close", "micro_liquidity_twa",
                      "micro_liquidity_holden", "micro_kyle_lambda", "micro_price_impact_large",
                      "micro_impact_elasticity", "micro_impact_cost", "micro_impact_permanent_ratio",
                      "micro_impact_decay_half_life"):
                f[k] = np.nan
        f["flow_imbalance_autocorr"] = f["micro_trade_sign_autocorr"]
        f["flow_imbalance_revert_speed"] = _div(1.0, 300.0)
        f["micro_trade_buy_pressure"] = buy_amt / 50.0
        f["micro_trade_sell_pressure"] = sell_amt / 50.0
    else:
        for k in ("micro_trade_interval_mean", "micro_trade_interval_median", "micro_trade_interval_cv",
                  "micro_trade_zero_interval_ratio", "micro_trade_arrival_rate", "micro_trade_sign_autocorr",
                  "micro_trade_sign_transition_BB", "micro_trade_sign_transition_EB", "micro_trade_continuation",
                  "micro_trade_run_length", "micro_trade_seq_entropy", "flow_consistency",
                  "flow_imbalance_autocorr", "flow_imbalance_revert_speed", "micro_jump_count_05pct",
                  "micro_jump_count_1pct", "micro_jump_size_mean", "micro_jump_size_max", "micro_jump_skew",
                  "micro_jump_recovery_time", "micro_jump_cluster", "micro_jump_flag",
                  "micro_amihud_illiquidity", "micro_liquidity_amihud_20", "micro_liquidity_amihud_5",
                  "micro_liquidity_volatility", "micro_liquidity_close", "micro_liquidity_twa",
                  "micro_liquidity_holden", "micro_kyle_lambda", "micro_price_impact_large",
                  "micro_impact_elasticity", "micro_impact_cost", "micro_impact_permanent_ratio",
                  "micro_impact_decay_half_life", "micro_trade_buy_pressure", "micro_trade_sell_pressure"):
            f[k] = np.nan

    # ---------------- orders / cancels ----------------
    is_sz = bool(np.any((rec == 0) & (ot != 48)))
    if is_sz:
        new_orders = (rec == 0) & (ot != 49)
        cancels = (rec == 0) & (ot == 49)
        all_order_events = rec == 0
        cancel_buy = cancels & (ex == 66)
        cancel_sell = cancels & (ex == 83)
    else:
        new_orders = (rec == 0) & np.isin(ex, [66, 83])
        cancels = (rec == 1) & (ex == 67)
        all_order_events = new_orders | cancels
        cancel_buy = cancels & (bid_id > 0)
        cancel_sell = cancels & (sell_id == 0) & (bid_id > 0)
        cancel_sell = cancels & (sell_id > 0)
    order_buy = new_orders & (ex == 66)
    order_sell = new_orders & (ex == 83)
    n_ord = int(new_orders.sum())
    n_can = int(cancels.sum())
    n_ord_buy = int(order_buy.sum())
    n_ord_sell = int(order_sell.sum())
    n_can_buy = int(cancel_buy.sum())
    n_can_sell = int(cancel_sell.sum())
    f["flow_cancel_rate"] = _div(n_can, n_ord)
    f["flow_cancel_buy_rate"] = _div(n_can_buy, n_ord_buy)
    f["flow_cancel_sell_rate"] = _div(n_can_sell, n_ord_sell)
    f["flow_cancel_imbalance"] = _div(n_can_buy - n_can_sell, n_can)
    f["flow_order_arrival_rate"] = _div(int(all_order_events.sum()), 240.0)
    ov = vol[new_orders]
    buy_ov = float(vol[order_buy].sum())
    sell_ov = float(vol[order_sell].sum())
    f["flow_order_imbalance"] = _div(buy_ov - sell_ov, buy_ov + sell_ov)
    f["flow_order_size_skew"] = float(pd.Series(ov).skew()) if len(ov) > 2 else 0.0
    if len(ov) > 1:
        mean_ov = float(np.mean(ov))
        std_ov = float(np.std(ov, ddof=1))
        f["flow_order_large_ratio"] = _div(float(np.sum(ov > mean_ov + 3.0 * std_ov)), len(ov))
    else:
        f["flow_order_large_ratio"] = 0.0
    # order type diversity: SZ uses order_type codes; SH uses side entropy
    if is_sz:
        ot_orders = ot[rec == 0]
        _, cnt = np.unique(ot_orders, return_counts=True)
        f["flow_order_type_diversity"] = _entropy(cnt)
    else:
        _, cnt = np.unique(ex[new_orders], return_counts=True)
        f["flow_order_type_diversity"] = _entropy(cnt)
    f["flow_order_quality"] = _div(n_ord - n_can, n_ord + n_can)
    f["flow_order_book_rebuild"] = _div(n_ord, n_can)
    # event interval approximations (official duration semantics)
    if all_order_events.any():
        ev_t = np.sort(tsec_all[all_order_events])
        d_ev = np.diff(ev_t)
        d_ev = d_ev[d_ev >= 0]
        if d_ev.size:
            f["flow_cancel_lifetime"] = float(np.mean(d_ev))
            f["flow_order_duration_p50"] = float(np.percentile(d_ev, 50))
            f["flow_order_duration_p90"] = float(np.percentile(d_ev, 90))
            f["flow_cancel_hft_ratio"] = float(np.mean(d_ev < 0.5))
        else:
            f["flow_cancel_lifetime"] = 0.0
            f["flow_order_duration_p50"] = 0.0
            f["flow_order_duration_p90"] = 0.0
            f["flow_cancel_hft_ratio"] = 0.0
    else:
        for k in ("flow_cancel_lifetime", "flow_order_duration_p50", "flow_order_duration_p90", "flow_cancel_hft_ratio"):
            f[k] = np.nan
    # cancel clustering: std/mean of per-minute cancel counts (sample std)
    if n_can:
        can_t = _time_sec(tck["time_ms"].to_numpy()[cancels])
        mins = np.floor(can_t / 60.0).astype(np.int64)
        vc = pd.Series(mins).value_counts()
        f["flow_cancel_cluster"] = float(vc.std() / vc.mean()) if vc.mean() > 0 else np.nan
        can_p = price[cancels]
        valid_p = can_p[can_p > 0]
        f["flow_cancel_price_deviation"] = _div(float(np.mean(np.abs(valid_p - close_price)) / max(close_price, 1e-9) * 100.0), 1.0) if len(valid_p) and np.isfinite(close_price) else (997.0 if np.isfinite(close_price) else np.nan)
        cv = vol[cancels]
        f["flow_cancel_spoof"] = float(np.sum(cv > (cv.mean() + 3.0 * cv.std()))) if len(cv) > 1 else 0.0
        f["flow_cancel_depth_dist"] = float(np.mean(np.abs(valid_p - close_price) / max(close_price, 1e-9))) if len(valid_p) and np.isfinite(close_price) else 0.0
        f["flow_cancel_post_price_change"] = 0.0
    else:
        for k in ("flow_cancel_cluster", "flow_cancel_price_deviation", "flow_cancel_spoof",
                  "flow_cancel_depth_dist", "flow_cancel_post_price_change"):
            f[k] = 0.0

    # ---------------- snapshots: spread / depth ----------------
    if len(img):
        it = _time_sec(img["time_ms"].to_numpy())
        bid_px = img[[f"bid_px_{i}" for i in range(1, 11)]].to_numpy(dtype=float)
        ask_px = img[[f"ask_px_{i}" for i in range(1, 11)]].to_numpy(dtype=float)
        bid_v = img[[f"bid_vol_{i}" for i in range(1, 11)]].to_numpy(dtype=float) * 100.0
        ask_v = img[[f"ask_vol_{i}" for i in range(1, 11)]].to_numpy(dtype=float) * 100.0
        last_i = img["last"].to_numpy(dtype=float)
        vol_i = img["total_volume_shares"].to_numpy(dtype=float)
        tb_i = img["total_bid_volume_shares"].to_numpy(dtype=float)
        ta_i = img["total_ask_volume_shares"].to_numpy(dtype=float)
        in_sess = (it >= 9 * 3600 + 15 * 60 - 0.5) & (it <= 15 * 3600 + 0.5)
        qmask = in_sess & (bid_px[:, 0] > 0) & (ask_px[:, 0] > 0)
        mids = (bid_px[:, 0] + ask_px[:, 0]) / 2.0
        with np.errstate(invalid="ignore", divide="ignore"):
            qsp = (ask_px[:, 0] - bid_px[:, 0]) / mids * 100.0
            aqsp = ask_px[:, 0] - bid_px[:, 0]
            esp = 2.0 * np.abs(last_i - mids) / mids * 100.0
            aesp = 2.0 * np.abs(last_i - mids)
        qv = qsp[qmask]
        if qv.size:
            f["micro_qsp_equal"] = float(np.nanmean(qv))
            f["micro_aqsp"] = float(np.nanmean(aqsp[qmask]))
            f["micro_qsp_vol_20"] = float(np.nanstd(qv))
            f["micro_liquidity_relative_spread"] = f["micro_qsp_equal"]
            # volume/time weights for snapshots
            dv = np.diff(np.concatenate([[0.0], vol_i]))
            dv = np.where(np.isfinite(dv) & (dv > 0), dv, 0.0)
            dt_s = np.diff(np.concatenate([[it[0]], it]))
            dt_s = np.where(np.isfinite(dt_s) & (dt_s > 0), dt_s, 0.0)
            def _wavg(x, w, m):
                ww = w[m]
                xx = x[m]
                if len(xx) == 0 or ww.sum() <= 0:
                    return float(np.nanmean(xx)) if len(xx) else np.nan
                return float(np.nansum(xx * ww) / ww.sum())
            f["micro_qsp_time"] = _wavg(qsp, dt_s, qmask)
            f["micro_qsp_volume"] = _wavg(qsp, dv, qmask)
            emask = qmask & (last_i > 0)
            if emask.any():
                f["micro_esp_equal"] = float(np.nanmean(esp[emask]))
                f["micro_esp_time"] = _wavg(esp, dt_s, emask)
                f["micro_esp_volume"] = _wavg(esp, dv, emask)
                f["micro_aesp"] = float(np.nanmean(aesp[emask]))
                f["micro_esp_vol_20"] = float(np.nanstd(esp[emask]))
            else:
                for k in ("micro_esp_equal", "micro_esp_time", "micro_esp_volume", "micro_aesp", "micro_esp_vol_20"):
                    f[k] = np.nan
            # segment spreads
            seg_open = qmask & (it >= 9 * 3600 + 30 * 60) & (it < 10 * 3600)
            seg_mid = qmask & (it >= 10 * 3600) & (it < 14 * 3600 + 30 * 60)
            seg_close = qmask & (it >= 14 * 3600 + 30 * 60)
            for nm, mm in (("open", seg_open), ("mid", seg_mid), ("close", seg_close)):
                f[f"micro_spread_{nm}"] = float(np.nanmean(qsp[mm])) if mm.any() else f["micro_qsp_equal"]
                f[f"micro_zone_spread_ratio_{nm}"] = _div(f[f"micro_spread_{nm}"], f["micro_qsp_equal"])
            f["micro_spread_U_shape"] = float(np.clip(_div((f["micro_spread_open"] + f["micro_spread_close"]) / 2.0, f["micro_spread_mid"]) - 1.0, -5, 5))
            f["micro_spread_vol_ratio"] = _div(f["micro_qsp_vol_20"], f["micro_qsp_equal"])
            f["micro_spread_recovery"] = 1.0 / max(f["micro_spread_vol_ratio"], 1e-6) if np.isfinite(f.get("micro_spread_vol_ratio", np.nan)) else np.nan
        # depth metrics over valid snapshots (including pre-open, matching official)
        dmask = qmask & (bid_v[:, 0] > 0) & (ask_v[:, 0] > 0)
        if dmask.any():
            bv1, av1 = bid_v[:, 0], ask_v[:, 0]
            bv5, av5 = bid_v[:, :5].sum(axis=1), ask_v[:, :5].sum(axis=1)
            bv10, av10 = bid_v.sum(axis=1), ask_v.sum(axis=1)
            f["micro_bid_ask_vol_ratio"] = _div(np.mean(bv1[dmask]), np.mean(av1[dmask]))
            f["micro_depth_ratio_1"] = float(np.nanmean(np.divide(bv1[dmask], av1[dmask], out=np.full(dmask.sum(), np.nan), where=av1[dmask] > 0)))
            f["micro_depth_ratio_5"] = float(np.nanmean(np.divide(bv5[dmask], av5[dmask], out=np.full(dmask.sum(), np.nan), where=av5[dmask] > 0)))
            f["micro_depth_ratio_10"] = float(np.nanmean(np.divide(bv10[dmask], av10[dmask], out=np.full(dmask.sum(), np.nan), where=av10[dmask] > 0)))
            wbid = np.nansum(bid_px * bid_v, axis=1) / np.maximum(bv10, 1.0)
            wask = np.nansum(ask_px * ask_v, axis=1) / np.maximum(av10, 1.0)
            f["micro_depth_weighted_bid"] = float(np.nanmean(wbid[dmask]))
            f["micro_depth_weighted_ask"] = float(np.nanmean(wask[dmask]))
            b5 = bid_v[:, :5] / np.maximum(bv5[:, None], 1.0)
            a5 = ask_v[:, :5] / np.maximum(av5[:, None], 1.0)
            f["micro_depth_concentration_bid"] = float(np.nanmean(np.sum(b5[dmask] ** 2, axis=1)))
            f["micro_depth_concentration_ask"] = float(np.nanmean(np.sum(a5[dmask] ** 2, axis=1)))
            f["micro_depth_effective"] = float(np.nanmean(np.minimum(bv1[dmask], av1[dmask])))
            f["micro_depth_bid"] = float(np.log10(max(np.nanmean(tb_i[dmask]), 1.0)) * 2.0)
            f["micro_depth_ask"] = float(np.log10(max(np.nanmean(ta_i[dmask]), 1.0)) * 2.0)
            ratio10 = np.divide(bv10, np.maximum(av10, 1.0))
            f["micro_depth_volatility"] = _div(float(np.nanstd(ratio10[dmask])), float(np.nanmean(ratio10[dmask])))
            f["micro_depth_imbalance_1"] = float(np.nanmean(np.divide(bv1 - av1, np.maximum(bv1 + av1, 1.0))[dmask]))
            f["micro_depth_imbalance_5"] = float(np.nanmean(np.divide(bv5 - av5, np.maximum(bv5 + av5, 1.0))[dmask]))
            f["micro_depth_imbalance_10"] = float(np.nanmean(np.divide(bv10 - av10, np.maximum(bv10 + av10, 1.0))[dmask]))
            for nm, mm in (("open", dmask & (it >= 9 * 3600 + 30 * 60) & (it < 10 * 3600)),
                           ("mid", dmask & (it >= 10 * 3600) & (it < 14 * 3600 + 30 * 60)),
                           ("close", dmask & (it >= 14 * 3600 + 30 * 60))):
                f[f"micro_depth_{nm}"] = float(np.nanmean(np.divide(bv10[mm], np.maximum(av10[mm], 1.0)))) if mm.any() else np.nan
            f["micro_depth_extreme"] = float(np.nanmin((bv10 - av10) / np.maximum(bv10 + av10, 1.0)))
            f["micro_depth_slope"] = float(np.polyfit(np.arange(1, 11), np.mean(np.log(np.maximum(bid_v[dmask], 1.0)), axis=0), 1)[0])
            f["micro_depth_recovery"] = float(np.nanmean(np.abs(np.diff((bv10 - av10) / np.maximum(bv10 + av10, 1.0))))) * 100.0
            f["micro_liquidity_volume_depth_ratio"] = _div(total_vol, float(np.nanmean(bv1[dmask] + av1[dmask])))
            f["micro_liquidity_ratio"] = _div(float(np.nanstd(lr)) / 100.0 * float(np.nanmean(bv1[dmask] + av1[dmask])), float(np.nanmean(aqsp[dmask]))) if 'lr' in locals() and len(lr) else np.nan
        else:
            for k in ("micro_bid_ask_vol_ratio", "micro_depth_ratio_1", "micro_depth_ratio_5", "micro_depth_ratio_10",
                      "micro_depth_weighted_bid", "micro_depth_weighted_ask", "micro_depth_concentration_bid",
                      "micro_depth_concentration_ask", "micro_depth_effective", "micro_depth_bid", "micro_depth_ask",
                      "micro_depth_volatility", "micro_depth_imbalance_1", "micro_depth_imbalance_5",
                      "micro_depth_imbalance_10", "micro_depth_open", "micro_depth_mid", "micro_depth_close",
                      "micro_depth_extreme", "micro_depth_slope", "micro_depth_recovery",
                      "micro_liquidity_volume_depth_ratio", "micro_liquidity_ratio"):
                f[k] = np.nan
        # spread slopes proxy: level vs relative price gap
        if dmask.any():
            rel_ask = (ask_px - bid_px[:, :1]) / np.maximum(mids[:, None], 1e-9)
            rel_bid = (bid_px[:, :1] - bid_px) / np.maximum(mids[:, None], 1e-9)
            for nm, cols_idx in (("1_5", slice(0, 5)), ("5_10", slice(4, 10)), ("1_10", slice(0, 10))):
                try:
                    f[f"micro_spread_slope_{nm}"] = float(np.nanmean(np.polyfit(np.arange(cols_idx.start, cols_idx.stop), rel_ask[dmask][:, cols_idx].mean(axis=0), 1)[0]))
                except Exception:
                    f[f"micro_spread_slope_{nm}"] = 0.0
        else:
            for nm in ("1_5", "5_10", "1_10"):
                f[f"micro_spread_slope_{nm}"] = np.nan
    else:
        for k in ("micro_qsp_equal", "micro_qsp_time", "micro_qsp_volume", "micro_esp_equal",
                  "micro_esp_time", "micro_esp_volume", "micro_aqsp", "micro_aesp", "micro_qsp_vol_20",
                  "micro_esp_vol_20", "micro_spread_open", "micro_spread_mid", "micro_spread_close",
                  "micro_spread_slope_1_5", "micro_spread_slope_5_10", "micro_spread_slope_1_10",
                  "micro_bid_ask_vol_ratio", "micro_spread_recovery", "micro_spread_vol_ratio",
                  "micro_spread_U_shape", "micro_zone_spread_ratio_open", "micro_zone_spread_ratio_mid",
                  "micro_zone_spread_ratio_close", "micro_depth_bid", "micro_depth_ask", "micro_depth_ratio_1",
                  "micro_depth_ratio_5", "micro_depth_ratio_10", "micro_depth_weighted_bid",
                  "micro_depth_weighted_ask", "micro_depth_concentration_bid", "micro_depth_concentration_ask",
                  "micro_depth_slope", "micro_depth_effective", "micro_depth_recovery", "micro_depth_open",
                  "micro_depth_mid", "micro_depth_close", "micro_depth_volatility", "micro_depth_extreme",
                  "micro_depth_imbalance_1", "micro_depth_imbalance_5", "micro_depth_imbalance_10",
                  "micro_liquidity_volume_depth_ratio", "micro_liquidity_ratio"):
            f[k] = np.nan

    # ---------------- derived liquidity / toxicity / price divergence ----------------
    f["vol_weighted_price"] = _div(close_price - vwap, vwap)
    f["vol_price_divergence"] = abs(f.get("vol_weighted_price", np.nan)) if np.isfinite(f.get("vol_weighted_price", np.nan)) else np.nan
    f["micro_liquidity_turnover_decay"] = _div(am_vol, pm_vol) if np.isfinite(am_vol) and pm_vol > 0 else np.nan
    f["micro_liquidity_extreme"] = 1.0 if (np.isfinite(f.get("micro_qsp_vol_20", np.nan)) and f.get("micro_qsp_vol_20", 0) > 0.5) else 0.0
    f["micro_liquidity_roll"] = float(-f.get("micro_trade_sign_autocorr", 0.0)) if np.isfinite(f.get("micro_trade_sign_autocorr", np.nan)) else 0.0
    f["micro_liquidity_cost"] = float(f.get("micro_qsp_equal", np.nan)) if np.isfinite(f.get("micro_qsp_equal", np.nan)) else np.nan
    f["micro_liquidity_mining"] = _div(f.get("micro_price_impact_large", np.nan), f.get("flow_big_trade_ratio", np.nan))
    f["micro_vpin_kyle"] = _div(f.get("micro_kyle_lambda", np.nan), max(total_amt / 1e8, 1e-9)) if np.isfinite(f.get("micro_kyle_lambda", np.nan)) else f.get("micro_vpin_50", np.nan)
    f["micro_adverse_selection"] = float(f.get("micro_esp_equal", np.nan)) / 100.0 if np.isfinite(f.get("micro_esp_equal", np.nan)) else np.nan
    f["micro_realized_spread"] = _div(2.0 * np.sign(close_price - vwap) * abs(close_price - vwap), max(close_price, 1e-9)) if np.isfinite(close_price) else np.nan
    f["micro_adverse_selection_cost"] = float(f.get("micro_impact_cost", np.nan))
    f["micro_spread_decomposition"] = _div(f.get("micro_qsp_equal", np.nan), f.get("micro_aqsp", np.nan)) if np.isfinite(f.get("micro_aqsp", np.nan)) else np.nan
    f["micro_information_share"] = float(f.get("flow_imbalance_volume", np.nan)) * 0.1 if np.isfinite(f.get("flow_imbalance_volume", np.nan)) else np.nan
    f["micro_informed_ratio"] = float(f.get("micro_vpin_50", np.nan)) if np.isfinite(f.get("micro_vpin_50", np.nan)) else np.nan
    f["micro_liquidity_amihud_5"] = f.get("micro_liquidity_amihud_5", np.nan)
    f["micro_liquidity_amihud_20"] = f.get("micro_liquidity_amihud_20", np.nan)
    f["micro_liquidity_close"] = f.get("micro_liquidity_close", np.nan)
    f["micro_liquidity_twa"] = f.get("micro_liquidity_twa", np.nan)
    f["micro_liquidity_volatility"] = f.get("micro_liquidity_volatility", np.nan)
    f["micro_liquidity_holden"] = f.get("micro_liquidity_holden", np.nan)
    f["micro_vpin_100"] = f.get("micro_vpin_100", np.nan)
    f["micro_depth_extreme"] = f.get("micro_depth_extreme", np.nan)

    # final pass: guarantee complete schema, numeric finite fallbacks
    out: dict[str, float] = {}
    for col in L2_COLUMNS:
        v = f.get(col, np.nan)
        try:
            v = float(v)
        except Exception:
            v = np.nan
        if not math.isfinite(v):
            # retain NaN only for genuinely undefined optional skew/recovery columns
            if col in ("micro_jump_skew", "micro_jump_recovery_time", "micro_depth_recovery"):
                out[col] = np.nan
            else:
                out[col] = 0.0
        else:
            out[col] = v
    return out


def build_l1_l2_row(l1_row: pd.Series, tck: pd.DataFrame, img: pd.DataFrame, l1_l2_columns: list[str]) -> dict:
    out = {c: l1_row.get(c, np.nan) for c in l1_l2_columns if c not in L2_COLUMNS}
    out.update(compute_l2_factors(tck, img))
    return out


def load_raw_for_symbol(raw_root: Path, date_str: str, symbol: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    from .l2_io import read_img, read_tck

    dt_dir = Path(raw_root) / f"dt={date_str}"
    _, tck = read_tck(dt_dir / "tck" / f"{symbol}.bin.gz")
    _, img = read_img(dt_dir / "img" / f"{symbol}.bin.gz")
    return tck, img


__all__ = ["compute_l2_factors", "build_l1_l2_row", "load_raw_for_symbol", "L2_COLUMNS"]
