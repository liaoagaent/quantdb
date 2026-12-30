"""Derived dataset builders for A-share daily updates.

Covers:
- daily_forward / daily_backward incremental partitions from daily_unadjusted
- technical_indicators (35 cols, formulas validated against official)
- market_sentiment (17 cols, formulas validated against official)
- valuation (16 cols, carry-forward fundamentals + daily price recompute)
- features_daily (78 cols, composite of technical + valuation + instrument_detail)
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .fin_schema import is_a_share
from .instrument_snapshot import instrument_asof, with_frozen_industry

from .common import (
    atomic_write_parquet,
    data_dir,
    list_partition_dates,
    load_daily_range,
    partition_path,
    universe_symbols,
)

log = logging.getLogger("ashare_daily.derive")

TECH_COLUMNS = [
    "symbol", "time", "close", "ma5", "ma10", "ma20", "ma60",
    "ma_gap_5", "ma_gap_10", "ma_gap_20", "rsi_6", "rsi_14",
    "kdj_k", "kdj_d", "kdj_j", "macd_dif", "macd_dea", "macd_hist",
    "vol_std_5", "vol_std_20", "vol_std_60", "vol_atr_14",
    "vol_to_ma5", "vol_to_ma20", "volume_ma_3", "amount_ma_5",
    "volume_trend_3d", "future_return_1d", "future_return_3d",
    "future_return_5d", "future_return_10d", "future_return_20d",
    "future_return_60d", "pct_change", "beta_20",
]

SENTIMENT_COLUMNS = [
    "symbol", "time", "close", "price_range", "upper_shadow", "lower_shadow",
    "body_ratio", "amount_per_trade", "liquidity_score", "intraday_vol",
    "gap_up_down", "buy_pressure", "sell_pressure", "momentum_1d",
    "momentum_3d", "am_pm_trend", "volume_concentration",
]

VALUATION_COLUMNS = [
    "symbol", "time", "close", "total_capital", "circulating_capital",
    "total_mv", "float_mv", "net_profit_ttm", "revenue_ttm", "equity",
    "annual_net_profit", "pe_ttm", "pe_static", "pb", "ps_ttm",
    "dividend_rate",
]

FEATURE_DAILY_COLUMNS = [
    "symbol", "time", "close", "ma5", "ma10", "ma20", "ma60",
    "ma_gap_5", "ma_gap_10", "ma_gap_20", "rsi_6", "rsi_14",
    "kdj_k", "kdj_d", "kdj_j", "macd_dif", "macd_dea", "macd_hist",
    "vol_std_5", "vol_std_20", "vol_std_60", "vol_atr_14",
    "vol_to_ma5", "vol_to_ma20", "volume_ma_3", "amount_ma_5",
    "volume_trend_3d", "future_return_1d", "future_return_3d",
    "future_return_5d", "future_return_10d", "future_return_20d",
    "future_return_60d", "pct_change", "beta_20",
    "total_capital", "circulating_capital", "total_mv", "float_mv",
    "net_profit_ttm", "revenue_ttm", "equity", "annual_net_profit",
    "pe_ttm", "pe_static", "pb", "ps_ttm", "dividend_rate",
    "in_hs300", "is_hsgt", "is_margin", "is_kcb_creatable", "is_st",
    "is_quit_risk", "is_hk", "industry_code", "industry_name",
    "sector_code", "region_area_code", "region_area_name",
    "main_business", "list_date", "total_cap_yi", "float_mv_yi",
    "free_float_shares", "ipo_price", "zt_price", "dt_price",
    "hs_turnover", "seal_strength", "zaf", "beta_now", "dyna_pe",
    "static_pe_ttm", "div_yield", "pb_mrq", "ever_zt_count",
    "year_zt_days",
]

FEATURE_INST_MAP = {
    "in_hs300": "BelongHS300",
    "is_hsgt": "BelongHSGT",
    "is_margin": "BelongRZRQ",
    "is_kcb_creatable": "BelongHasKQZ",
    "is_st": "IsSTGP",
    "is_quit_risk": "IsQuitGP",
    "is_hk": "IsHKGP",
    "industry_code": "rs_hycode_sim",
    "industry_name": "rs_hyname",
    "sector_code": "blockzscode",
    "region_area_code": "tdx_dycode",
    "region_area_name": "tdx_dyname",
    "main_business": "MainBusiness",
    "list_date": "J_start",
    "free_float_shares": "FreeLtgb",
    "ipo_price": "IPO_Price",
    "seal_strength": "fLianB",
    "ever_zt_count": "EverZTCount",
    "year_zt_days": "YearZTDay",
}


def _round_dt(target_date: str) -> str:
    return str(target_date).replace("-", "")[:8]


def ensure_adjusted_daily(
    root: Path, date_str: str, *, gbbq_path: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build target-date daily_forward / daily_backward rows from daily_unadjusted.

    Uses prior official backward/unadjusted partitions to recover each
    symbol's multiplicative adjustment ratio; for the current date:
      backward[t] = unadjusted[t] * (backward/prev unadjusted ratio)
      forward[t]  = unadjusted[t] (latest anchor)
    Existing unadjusted target partition is required.
    """
    date_str = _round_dt(date_str)
    target_time = pd.Timestamp(date_str)
    u_path = partition_path(root, "1_kline_data/daily_unadjusted", date_str)
    if not u_path.is_file():
        raise FileNotFoundError(f"missing target daily_unadjusted: {u_path}")
    u = pd.read_parquet(u_path)
    # Yesterday's forward file excludes IPOs. The current raw bar determines
    # membership, with exchange-aware filtering for older mixed TDX files.
    u = u[u["symbol"].map(is_a_share)].copy()
    if u.empty or u["symbol"].duplicated().any():
        raise ValueError(f"empty or duplicate stock bars: {u_path}")
    u["time"] = pd.to_datetime(date_str)
    u = u[["symbol", "time", "open", "high", "low", "close", "volume", "amount"]]
    u = u.sort_values("symbol").reset_index(drop=True)

    # latest prior official backward/unadjusted partition to derive factor
    rel_b = "1_kline_data/daily_backward"
    rel_u = "1_kline_data/daily_unadjusted"
    prev_dates_b = [d for d in list_partition_dates(root, rel_b) if d < date_str]
    prev_dates_u = [d for d in list_partition_dates(root, rel_u) if d < date_str]
    factor_map: dict[str, float] = {}
    if prev_dates_b and prev_dates_u:
        pb = partition_path(root, rel_b, prev_dates_b[-1])
        pu = partition_path(root, rel_u, prev_dates_b[-1])
        if pb.is_file() and pu.is_file():
            b_prev = pd.read_parquet(pb, columns=["symbol", "close"])
            u_prev = pd.read_parquet(pu, columns=["symbol", "close"])
            m = b_prev.merge(u_prev, on="symbol", suffixes=("_b", "_u"))
            m = m[m["close_u"] > 0]
            factor_map = dict(zip(m["symbol"], m["close_b"] / m["close_u"], strict=True))
    if prev_dates_b and not factor_map:
        raise ValueError(f"missing prior adjustment inputs for {prev_dates_b[-1]}")
    # Ex-dividend events on the target date change the cumulative qfq ratio.
    # Use the updated local dividend_factors (TDX gbbq) only for symbols with
    # an event dated today; all other symbols keep the prior ratio.
    try:
        from .reference_update import _load_gbbq_dividend_cached
        from .tdx_dividend import DEFAULT_GBBQ_PATH

        events = _load_gbbq_dividend_cached(gbbq_path or DEFAULT_GBBQ_PATH)
        if len(events):
            event_syms = set(
                events.loc[
                    pd.to_datetime(events["time"]) == target_time, "Symbol"
                ].astype(str)
            )
            div_base = root / "3_financial_data" / "dividend_factors"
            for sym in event_syms:
                dpath = div_base / f"{sym}.parquet"
                if not dpath.is_file() and gbbq_path and sym in factor_map:
                    raise ValueError(f"{date_str}: missing dividend factor for {sym}")
                if not dpath.is_file():
                    continue
                div = pd.read_parquet(dpath, columns=["time", "adj_factor"])
                div = div[pd.to_datetime(div["time"]) == target_time]
                if gbbq_path and sym in factor_map and (
                    div.empty or not np.isfinite(div["adj_factor"]).all()
                    or not div["adj_factor"].gt(0).all()
                ):
                    raise ValueError(f"{date_str}: invalid dividend factor for {sym}")
                if not len(div):
                    continue
                last_factor = div.sort_values("time")["adj_factor"].dropna()
                if len(last_factor) and np.isfinite(float(last_factor.iloc[-1])):
                    factor_map[sym] = float(last_factor.iloc[-1])
    except Exception as exc:  # noqa: BLE001
        if gbbq_path:
            raise
        log.debug("ex-dividend factor lookup skipped: %s", exc)
    fac = u["symbol"].map(factor_map).astype(float)
    # symbols without prior factor default 1.0 (no adjustment events)
    fac = fac.fillna(1.0)
    backward = u.copy()
    for c in ("open", "high", "low", "close"):
        backward[c] = backward[c] * fac
    forward = u.copy()
    return forward, backward


def _pivot_sorted(df: pd.DataFrame, value_cols: list[str], symbols: set[str], target_date: str) -> dict[str, pd.DataFrame]:
    sub = df[df["symbol"].isin(symbols)].copy()
    sub["time"] = pd.to_datetime(sub["time"])
    sub = sub[sub["time"] <= pd.Timestamp(target_date)]
    sub = sub.drop_duplicates(["time", "symbol"], keep="last")
    out: dict[str, pd.DataFrame] = {}
    for col in value_cols:
        out[col] = sub.pivot(index="time", columns="symbol", values=col).sort_index()
    return out


def _row_to_df(row: pd.Series, target_time: pd.Timestamp, columns: list[str]) -> pd.DataFrame:
    df = row.to_frame(name=columns[0]).reset_index()
    df.columns = ["symbol", columns[0]]
    df["time"] = target_time
    return df


def compute_technical(
    root: Path,
    target_date: str,
    backward_hist: pd.DataFrame | None = None,
    unadjusted_hist: pd.DataFrame | None = None,
    index_hist: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute technical_indicators target partition (35 cols), vectorized."""
    target_date = _round_dt(target_date)
    target_time = pd.Timestamp(target_date)
    universe = set(universe_symbols(root, target_date))
    if backward_hist is None:
        backward_hist = load_daily_range(
            root,
            "1_kline_data/daily_backward",
            target_date,
            lookback=320,
            columns=["symbol", "time", "open", "high", "low", "close", "volume", "amount"],
        )
    if unadjusted_hist is None:
        unadjusted_hist = load_daily_range(
            root,
            "1_kline_data/daily_unadjusted",
            target_date,
            lookback=320,
            columns=["symbol", "time", "close"],
        )
    if index_hist is None:
        index_hist = load_daily_range(
            root,
            "1_kline_data/index_daily",
            target_date,
            lookback=320,
            columns=["symbol", "time", "close"],
        )
    mats = _pivot_sorted(
        backward_hist, ["open", "high", "low", "close", "volume", "amount"], universe, target_date
    )
    c = mats["close"].astype(float)
    h = mats["high"].astype(float)
    low = mats["low"].astype(float)
    v = mats["volume"].astype(float)
    a = mats["amount"].astype(float)
    if target_time not in c.index:
        return pd.DataFrame(columns=TECH_COLUMNS)
    r = c.pct_change() * 100.0
    out: dict[str, pd.Series] = {"close": c.loc[target_time]}
    for n in (5, 10, 20, 60):
        ma = c.rolling(n).mean()
        out[f"ma{n}"] = ma.loc[target_time]
        if n in (5, 10, 20):
            out[f"ma_gap_{n}"] = ((c / ma - 1.0) * 100.0).loc[target_time]
    for n in (6, 14):
        d = c.diff()
        gain = d.clip(lower=0)
        loss = (-d).clip(lower=0)
        ag = gain.ewm(alpha=1.0 / n, adjust=False).mean()
        al = loss.ewm(alpha=1.0 / n, adjust=False).mean()
        rs = ag / al.replace(0, np.nan)
        rsi = 100.0 - 100.0 / (1.0 + rs)
        rsi = rsi.mask((al == 0) & (ag > 0), 100.0)
        out[f"rsi_{n}"] = rsi.loc[target_time]
    low9 = low.rolling(9).min()
    high9 = h.rolling(9).max()
    rng = (high9 - low9).replace(0, np.nan)
    rsv = (c - low9) / rng * 100.0
    k = rsv.ewm(com=2, adjust=False).mean()
    dk = k.ewm(com=2, adjust=False).mean()
    out["kdj_k"] = k.loc[target_time]
    out["kdj_d"] = dk.loc[target_time]
    out["kdj_j"] = (3.0 * k - 2.0 * dk).loc[target_time]
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    dea = dif.ewm(span=9, adjust=False).mean()
    out["macd_dif"] = dif.loc[target_time]
    out["macd_dea"] = dea.loc[target_time]
    out["macd_hist"] = (2.0 * (dif - dea)).loc[target_time]
    out["vol_std_5"] = r.rolling(5).std().loc[target_time]
    out["vol_std_20"] = r.rolling(20).std().loc[target_time]
    out["vol_std_60"] = r.rolling(60).std().loc[target_time]
    prev = c.shift(1)
    tr = pd.DataFrame(
        np.maximum(np.maximum((h - low).to_numpy(), (h - prev).abs().to_numpy()), (low - prev).abs().to_numpy()),
        index=c.index,
        columns=c.columns,
    )
    out["vol_atr_14"] = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean().loc[target_time]
    vma5 = v.rolling(5).mean()
    vma20 = v.rolling(20).mean()
    out["vol_to_ma5"] = (v / vma5).loc[target_time]
    out["vol_to_ma20"] = (v / vma20).loc[target_time]
    out["volume_ma_3"] = v.rolling(3).mean().loc[target_time]
    out["amount_ma_5"] = a.rolling(5).mean().loc[target_time]
    out["volume_trend_3d"] = (v.pct_change().rolling(3).mean()).loc[target_time]
    for n in (1, 3, 5, 10, 20, 60):
        out[f"future_return_{n}d"] = ((c.shift(-n) / c - 1.0) * 100.0).loc[target_time]
    out["pct_change"] = r.loc[target_time]
    # beta_20: unadjusted stock returns vs CSI300 (validated against official)
    u = unadjusted_hist[unadjusted_hist["symbol"].isin(universe)].copy()
    u["time"] = pd.to_datetime(u["time"])
    u = u[u["time"] <= target_time].drop_duplicates(["time", "symbol"], keep="last")
    cu = u.pivot(index="time", columns="symbol", values="close").sort_index().reindex(c.index)
    ur = cu.pct_change() * 100.0
    idx_df = index_hist[index_hist["symbol"] == "000300.SH"].copy()
    idx_df["time"] = pd.to_datetime(idx_df["time"])
    ir = (
        idx_df.drop_duplicates("time", keep="last")
        .set_index("time")["close"]
        .sort_index()
        .pct_change()
        * 100.0
    )
    ir = ir.reindex(c.index)
    mx = ur.rolling(20).mean()
    my = ir.rolling(20).mean()
    cov = (ur.mul(ir, axis=0).rolling(20).mean() - mx.mul(my, axis=0)) * (20.0 / 19.0)
    var_y = ir.rolling(20).var()
    beta = cov.div(var_y, axis=0)
    out["beta_20"] = beta.loc[target_time]
    result = pd.DataFrame(index=c.columns)
    result.index.name = "symbol"
    for name, series in out.items():
        result[name] = series.reindex(result.index)
    result = result.reset_index()
    result["time"] = target_time
    result = result.reindex(columns=TECH_COLUMNS)
    result = result[result["close"].notna()].sort_values("symbol").reset_index(drop=True)
    return result


def compute_market_sentiment(
    root: Path,
    target_date: str,
    technical: pd.DataFrame | None = None,
    unadjusted_hist: pd.DataFrame | None = None,
) -> pd.DataFrame:
    target_date = _round_dt(target_date)
    target_time = pd.Timestamp(target_date)
    universe = set(universe_symbols(root, target_date))
    if unadjusted_hist is None:
        unadjusted_hist = load_daily_range(
            root,
            "1_kline_data/daily_unadjusted",
            target_date,
            lookback=40,
            columns=["symbol", "time", "open", "high", "low", "close", "volume", "amount"],
        )
    mats = _pivot_sorted(
        unadjusted_hist, ["open", "high", "low", "close", "volume", "amount"], universe, target_date
    )
    o = mats["open"].astype(float)
    h = mats["high"].astype(float)
    low = mats["low"].astype(float)
    c = mats["close"].astype(float)
    v = mats["volume"].astype(float)
    a = mats["amount"].astype(float)
    if target_time not in c.index:
        return pd.DataFrame(columns=SENTIMENT_COLUMNS)
    hl = (h - low).replace(0, np.nan)
    out: dict[str, pd.Series] = {}
    out["close"] = c.loc[target_time]
    out["price_range"] = ((h - low) / c).loc[target_time]
    # vectorized upper/lower shadows
    out["upper_shadow"] = ((h - np.maximum(o, c)) / c).loc[target_time]
    out["lower_shadow"] = ((np.minimum(o, c) - low) / c).loc[target_time]
    out["body_ratio"] = ((c - o).abs() / hl).loc[target_time]
    out["amount_per_trade"] = (a * 10000.0 / v.replace(0, np.nan)).loc[target_time]
    out["liquidity_score"] = (v / v.rolling(20).mean()).loc[target_time]
    out["intraday_vol"] = out["price_range"]
    out["gap_up_down"] = (o / c.shift(1) - 1.0).loc[target_time]
    out["buy_pressure"] = ((c - low) / hl).loc[target_time]
    out["sell_pressure"] = ((h - c) / hl).loc[target_time]
    out["momentum_1d"] = (c.pct_change() * 100.0).loc[target_time]
    out["momentum_3d"] = ((c / c.shift(3) - 1.0) * 100.0).loc[target_time]
    out["am_pm_trend"] = ((c - o) / hl).loc[target_time]
    out["volume_concentration"] = (v / v.rolling(5).mean()).loc[target_time]
    result = pd.DataFrame(index=c.columns)
    result.index.name = "symbol"
    for name, series in out.items():
        result[name] = series.reindex(result.index)
    result = result.reset_index()
    result["time"] = target_time
    result = result.reindex(columns=SENTIMENT_COLUMNS)
    result = result[result["close"].notna()].sort_values("symbol").reset_index(drop=True)
    return result


def compute_valuation(
    root: Path,
    target_date: str,
    prev_valuation: pd.DataFrame | None = None,
    target_unadjusted: pd.DataFrame | None = None,
) -> pd.DataFrame:
    target_date = _round_dt(target_date)
    target_time = pd.Timestamp(target_date)
    universe = set(universe_symbols(root, target_date))
    if target_unadjusted is None:
        p = partition_path(root, "1_kline_data/daily_unadjusted", target_date)
        if not p.is_file():
            raise FileNotFoundError(f"missing target daily_unadjusted: {p}")
        target_unadjusted = pd.read_parquet(p, columns=["symbol", "close"])
    u = target_unadjusted[target_unadjusted["symbol"].isin(universe)].copy()
    u = u.drop_duplicates("symbol", keep="last").set_index("symbol")["close"].astype(float)
    if prev_valuation is None:
        rel = "5_technical_derived/valuation"
        dates = [d for d in list_partition_dates(root, rel) if d < target_date]
        if dates:
            prev_valuation = pd.read_parquet(partition_path(root, rel, dates[-1]))
        else:
            return pd.DataFrame(columns=VALUATION_COLUMNS)
    v = prev_valuation.set_index("symbol").reindex(u.index)
    prev_close = v["close"].astype(float)
    out = pd.DataFrame({"symbol": u.index, "time": target_time, "close": u.values})
    for col in (
        "total_capital", "circulating_capital", "net_profit_ttm", "revenue_ttm",
        "equity", "annual_net_profit",
    ):
        out[col] = v[col].to_numpy()
    close = out["close"].astype(float)
    total_cap = out["total_capital"].astype(float)
    circ_cap = out["circulating_capital"].astype(float)
    out["total_mv"] = close * total_cap
    out["float_mv"] = close * circ_cap
    out["pe_ttm"] = out["total_mv"] / out["net_profit_ttm"].replace(0, np.nan)
    out["pe_static"] = out["total_mv"] / out["annual_net_profit"].replace(0, np.nan)
    out["pb"] = out["total_mv"] / out["equity"].replace(0, np.nan)
    out["ps_ttm"] = out["total_mv"] / out["revenue_ttm"].replace(0, np.nan)
    # dividend per share stays constant unless an event updates it; recompute yield from price
    div_per_share = v["dividend_rate"].astype(float) * prev_close
    out["dividend_rate"] = div_per_share.to_numpy() / close.replace(0, np.nan)
    out = out.reindex(columns=VALUATION_COLUMNS)
    return out.sort_values("symbol").reset_index(drop=True)


def compute_features_daily(
    root: Path,
    target_date: str,
    technical: pd.DataFrame,
    valuation: pd.DataFrame,
    instrument_detail: pd.DataFrame | None = None,
    target_unadjusted: pd.DataFrame | None = None,
    prev_features: pd.DataFrame | None = None,
) -> pd.DataFrame:
    target_date = _round_dt(target_date)
    if instrument_detail is None:
        instrument_detail = instrument_asof(root, target_date)
    instrument_detail = with_frozen_industry(instrument_detail, root, target_date)
    if prev_features is None:
        rel_f = "6_ml_datasets/features_daily"
        dates = [d for d in list_partition_dates(root, rel_f) if d < target_date]
        if dates:
            prev_features = pd.read_parquet(partition_path(root, rel_f, dates[-1]))
    # features_daily excludes BJ 920xxx (official excludes 360 BJ stocks)
    tech = technical.copy()
    tech = tech[~tech["symbol"].str.startswith("920")]
    val = valuation.copy()
    merged = tech.merge(
        val.drop(columns=["close"], errors="ignore"),
        on=["symbol", "time"],
        how="left",
        suffixes=("", "_v"),
    )
    inst = instrument_detail.rename(columns={"Symbol": "symbol"})
    # Some columns may not exist on old instrument snapshots
    for fc, ic in FEATURE_INST_MAP.items():
        if ic in inst.columns:
            merged = merged.merge(
                inst[["symbol", ic]].rename(columns={ic: fc}), on="symbol", how="left"
            )
        else:
            merged[fc] = np.nan
    # Derived fields
    merged["total_cap_yi"] = merged["total_mv"] / 1e8
    merged["float_mv_yi"] = merged["float_mv"] / 1e8
    # limit prices: official features match instrument ZTPrice/DTPrice (numeric strings)
    inst_num = inst.set_index("symbol")
    for fc, ic in (("zt_price", "ZTPrice"), ("dt_price", "DTPrice")):
        if ic in inst_num.columns:
            vals = pd.to_numeric(inst_num[ic], errors="coerce")
            merged[fc] = merged["symbol"].map(vals)
        else:
            merged[fc] = np.nan
    # fallback compute from previous day unadjusted close when instrument lacks it
    rel_u = "1_kline_data/daily_unadjusted"
    dates = [d for d in list_partition_dates(root, rel_u) if d < target_date]
    if dates:
        p = partition_path(root, rel_u, dates[-1])
        if p.is_file():
            prev_u = pd.read_parquet(p, columns=["symbol", "close"]).drop_duplicates("symbol")
            pc = merged["symbol"].map(prev_u.set_index("symbol")["close"].astype(float)).astype(float)
            limit = np.where(
                merged["is_st"].fillna(0).astype(float) > 0, 0.05,
                np.where(
                    merged["symbol"].str.startswith(("300", "301", "688", "689")), 0.20,
                    np.where(merged["symbol"].str.endswith(".BJ"), 0.30, 0.10),
                ),
            )
            zt_fallback = (pc * (1.0 + limit) + 1e-9).round(2)
            dt_fallback = (pc * (1.0 - limit) + 1e-9).round(2)
            merged["zt_price"] = merged["zt_price"].fillna(zt_fallback)
            merged["dt_price"] = merged["dt_price"].fillna(dt_fallback)
    # turnover (%), returns, beta, PE related fields
    if target_unadjusted is None:
        up = partition_path(root, "1_kline_data/daily_unadjusted", target_date)
        if up.is_file():
            target_unadjusted = pd.read_parquet(up, columns=["symbol", "volume"])
    if target_unadjusted is not None and "volume" in target_unadjusted.columns:
        merged = merged.merge(
            target_unadjusted[["symbol", "volume"]].drop_duplicates("symbol"),
            on="symbol",
            how="left",
        )
        merged["hs_turnover"] = (
            merged["volume"].astype(float) / merged["circulating_capital"].astype(float) * 100.0
        )
    else:
        merged["hs_turnover"] = np.nan
    merged["zaf"] = merged["pct_change"]
    merged["beta_now"] = merged["beta_20"]
    merged["static_pe_ttm"] = merged["pe_ttm"]
    merged["div_yield"] = merged["dividend_rate"] * 100.0
    merged["pb_mrq"] = merged["pb"]
    # Rarely-updated / complex fields: prefer previous official features partition carry-forward
    merged["seal_strength"] = pd.to_numeric(merged.get("seal_strength"), errors="coerce")
    if "DynaPE" in inst_num.columns:
        merged["dyna_pe"] = pd.to_numeric(merged["symbol"].map(inst_num["DynaPE"]), errors="coerce")
    else:
        merged["dyna_pe"] = np.nan
    if prev_features is not None:
        carry_cols = [
            "free_float_shares", "dyna_pe", "ever_zt_count", "year_zt_days",
            "ipo_price", "list_date",
        ]
        prev = prev_features.drop_duplicates("symbol").set_index("symbol")
        for c in carry_cols:
            if c in prev.columns:
                merged[c] = prev[c].reindex(merged["symbol"]).to_numpy()
    for fc in ("ever_zt_count", "year_zt_days"):
        if fc in merged.columns:
            merged[fc] = pd.to_numeric(merged[fc], errors="coerce")
    # type casts for flags/strings
    for fc in ("in_hs300", "is_hsgt", "is_margin", "is_kcb_creatable", "is_st", "is_quit_risk", "is_hk"):
        if fc in merged.columns:
            merged[fc] = pd.to_numeric(merged[fc], errors="coerce").fillna(0).astype(float)
    out = merged.reindex(columns=FEATURE_DAILY_COLUMNS)
    return out.sort_values("symbol").reset_index(drop=True)


def write_partition(root: Path, rel: str, date_str: str, df: pd.DataFrame) -> Path:
    path = partition_path(root, rel, _round_dt(date_str))
    atomic_write_parquet(df, path)
    return path


__all__ = [
    "compute_technical",
    "compute_market_sentiment",
    "compute_valuation",
    "compute_features_daily",
    "ensure_adjusted_daily",
    "write_partition",
    "TECH_COLUMNS",
    "SENTIMENT_COLUMNS",
    "VALUATION_COLUMNS",
    "FEATURE_DAILY_COLUMNS",
]
