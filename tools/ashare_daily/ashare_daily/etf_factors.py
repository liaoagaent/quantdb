"""Build / validate ``6_ml_datasets/etf_factors`` (288 columns) from ETF panels.

Data source: official ``4_bond_etf/etf_kline`` partitions (OHLCV base) combined
with self-built ``3_financial_data/etf_adjust_factors`` per-symbol adj_factor
(adjusted OHLC = raw OHLC * adj_factor, same convention as official snapshot),
plus benchmark indices for market/beta factors.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from .factor_dictionary import COLUMN_FORMULA_OVERRIDES as FD_OVERRIDES
from .factor_expr_np import (
    FactorEvaluatorNP,
    _cumsum_rolling,
    _obs_ewm,
    _pd_rolling,
    obs_shift,
)
from .fin_schema import REPO_ROOT, cache_dir, load_legacy_schemas

log = logging.getLogger("ashare_daily.etf_factors")
DEFAULT_LOOKBACK = 600
BENCHMARKS = ("000300.SH", "000905.SH")


def _dq(path: Path) -> str:
    return str(path).replace("\\", "/")


def etf_columns() -> list[str]:
    return list(load_legacy_schemas()["etf_factors"]["columns"])


def _panel_cache_path(end_date: str, lookback: int) -> Path:
    return cache_dir() / "etf_panel" / f"etf_panel_{end_date}_{lookback}.npz"


def _default_adj_root(data_root: Path | None) -> Path:
    own = REPO_ROOT / "data" / "ashare_build" / "reference" / "3_financial_data" / "etf_adjust_factors"
    if own.is_dir() and any(own.glob("*.parquet")):
        return own
    base = data_root if data_root else REPO_ROOT / "data" / "quantdb"
    return base / "3_financial_data" / "etf_adjust_factors"


def _load_adj_matrix(
    con: duckdb.DuckDBPyConnection,
    adj_root: Path,
    idx: pd.DatetimeIndex,
    cols: pd.Index,
) -> np.ndarray:
    out = np.ones((len(idx), len(cols)), dtype=np.float64)
    if not adj_root.is_dir():
        log.warning("etf adj root missing %s; using adj_factor=1", adj_root)
        return out
    glob = _dq(adj_root / "*.parquet")
    try:
        adj = con.execute(
            f"SELECT Symbol AS symbol, time, adj_factor FROM read_parquet('{glob}')"
        ).fetchdf()
    except Exception as exc:  # noqa: BLE001
        log.warning("etf adj load failed %s: %s; using adj_factor=1", adj_root, exc)
        return out
    if adj.empty:
        return out
    adj["symbol"] = adj["symbol"].astype(str)
    piv = (
        adj.pivot(index="time", columns="symbol", values="adj_factor")
        .reindex(index=idx, columns=cols)
        .ffill()
    )
    arr = piv.to_numpy(dtype=np.float64)
    return np.where(np.isfinite(arr), arr, 1.0)


def load_etf_panel(
    end_date: str,
    *,
    lookback: int = DEFAULT_LOOKBACK,
    data_root: str | Path | None = None,
    adj_root: str | Path | None = None,
    refresh: bool = False,
) -> Path:
    end_date = str(end_date).replace("-", "")[:8]
    cache = _panel_cache_path(end_date, lookback)
    if cache.is_file() and not refresh:
        return cache
    cache.parent.mkdir(parents=True, exist_ok=True)
    root = Path(data_root) if data_root else REPO_ROOT / "data" / "quantdb"
    adj_dir = Path(adj_root) if adj_root else _default_adj_root(Path(data_root) if data_root else None)
    con = duckdb.connect()
    try:
        kdir = root / "4_bond_etf" / "etf_kline"
        all_dates = sorted(
            p.name[3:]
            for p in kdir.glob("dt=*")
            if p.name[3:].isdigit() and p.name[3:] <= end_date
        )
        dates = all_dates[-lookback:]
        start_date = dates[0]
        t0 = time.time()
        glob = _dq(kdir / "dt=*" / "data.parquet")
        df = con.execute(
            f"""
            SELECT symbol, time, open, high, low, close, volume, amount
            FROM read_parquet('{glob}')
            WHERE time >= TIMESTAMP '{start_date[:4]}-{start_date[4:6]}-{start_date[6:]}'
              AND time <= TIMESTAMP '{end_date[:4]}-{end_date[4:6]}-{end_date[6:]}'
            """
        ).fetchdf()
        log.info("etf kline rows=%d symbols=%d (%.1fs)", len(df), df["symbol"].nunique(), time.time() - t0)
        df = df.sort_values(["symbol", "time"])
        idx = pd.to_datetime([f"{d[:4]}-{d[4:6]}-{d[6:]}" for d in dates])
        symbols = sorted(set(df["symbol"].astype(str)))
        cols = pd.Index(symbols)
        adj = _load_adj_matrix(con, adj_dir, idx, cols)
        arrays: dict[str, Any] = {}
        for col in ["open", "high", "low", "close", "volume", "amount"]:
            piv = df.pivot(index="time", columns="symbol", values=col).reindex(
                index=idx, columns=cols
            )
            arr = piv.to_numpy(dtype=np.float64)
            if col in ("open", "high", "low", "close"):
                arr = arr * adj
            arrays[f"W_{col}"] = arr
        arrays["W_adj"] = adj
        # benchmark indices
        idx_glob = _dq(root / "1_kline_data" / "index_daily" / "dt=*" / "data.parquet")
        bidx = con.execute(
            f"""
            SELECT symbol, time, open, close FROM read_parquet('{idx_glob}')
            WHERE symbol IN ({', '.join(repr(b) for b in BENCHMARKS)})
              AND time >= TIMESTAMP '{start_date[:4]}-{start_date[4:6]}-{start_date[6:]}'
              AND time <= TIMESTAMP '{end_date[:4]}-{end_date[4:6]}-{end_date[6:]}'
            """
        ).fetchdf()
        for bench in BENCHMARKS:
            sub = bidx[bidx["symbol"].astype(str) == bench]
            sub = sub.set_index("time").reindex(idx)
            for col in ["open", "close"]:
                arrays[f"B_{bench}_{col}"] = sub[col].to_numpy(dtype=np.float64)
        arrays["dates"] = np.array(dates)
        arrays["symbols"] = np.array(list(cols))
        target = pd.read_parquet(
            kdir / f"dt={end_date}" / "data.parquet", columns=["symbol"]
        )
        arrays["target_symbols"] = np.array(sorted(set(target["symbol"].astype(str))))
        tmp = cache.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **arrays)
        tmp.replace(cache)
        log.info("etf panel cache saved %s (%.1fs)", cache, time.time() - t0)
    finally:
        con.close()
    return cache


def _roll_mean(x: np.ndarray, w: int) -> np.ndarray:
    return _cumsum_rolling(x, w, "mean", min_periods=max(1, w // 2))


def _roll_sum(x: np.ndarray, w: int) -> np.ndarray:
    return _cumsum_rolling(x, w, "sum", min_periods=max(1, w // 2))


def _roll_std(x: np.ndarray, w: int) -> np.ndarray:
    return _cumsum_rolling(x, w, "std", min_periods=max(2, w // 2), ddof=1)


def _roll_corr(x: np.ndarray, y: np.ndarray, w: int) -> np.ndarray:
    return _cumsum_rolling(x, w, "corr", y=y, min_periods=max(2, w // 2), ddof=1)


def _roll_max(x: np.ndarray, w: int, min_periods: int | None = None) -> np.ndarray:
    mp = max(1, w // 2) if min_periods is None else min_periods
    return _pd_rolling(x, w, "max", min_periods=mp)


def _roll_min(x: np.ndarray, w: int, min_periods: int | None = None) -> np.ndarray:
    mp = max(1, w // 2) if min_periods is None else min_periods
    return _pd_rolling(x, w, "min", min_periods=mp)


def _rank_pct_last(x: np.ndarray) -> np.ndarray:
    s = pd.Series(x, dtype="float64")
    return s.rank(pct=True).to_numpy(dtype=np.float64)


def _winsor_z_last(x: np.ndarray, p: float = 0.01) -> np.ndarray:
    s = pd.Series(x, dtype="float64")
    lo, hi = s.quantile(p), s.quantile(1.0 - p)
    sc = s.clip(lo, hi)
    mu = sc.mean()
    sd = sc.std(ddof=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = ((sc - mu) / sd).to_numpy(dtype=np.float64)
    return np.where(np.isfinite(x), out, np.nan)


def load_etf_variables(panel_npz: str | Path) -> tuple[dict[str, np.ndarray], list[str], list[str], list[str]]:
    d = np.load(panel_npz, allow_pickle=True)
    dates = [str(x) for x in d["dates"]]
    symbols = [str(x) for x in d["symbols"]]
    targets = [str(x) for x in d["target_symbols"]]

    def M(k: str) -> np.ndarray:
        return np.asarray(d[k], dtype=np.float64)

    o, h, l, c = M("W_open"), M("W_high"), M("W_low"), M("W_close")
    v, amt = M("W_volume"), M("W_amount")
    adj = M("W_adj") if "W_adj" in d.files else np.ones_like(c)
    dc = obs_shift(c, 1)
    ret = c / dc - 1.0
    log_vol = np.log(v + 1.0)
    vwap = (amt * 10000.0 / (v + 1e-12)) * adj
    A = (amt * 10000.0).astype(np.float64)
    ma5 = _roll_mean(c, 5)
    ma10 = _roll_mean(c, 10)
    ma20 = _roll_mean(c, 20)
    ma60 = _roll_mean(c, 60)
    tr = np.maximum.reduce([h - l, np.abs(h - dc), np.abs(l - dc)]).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_hl = np.log(h / l)
        log_co = np.log(c / o)
    gk_var = 0.5 * log_hl * log_hl - (2.0 * np.log(2.0) - 1.0) * log_co * log_co
    amp = ((h - l) / c).astype(np.float64)
    log_amt = np.log(np.where(amt > 0, amt, np.nan)).astype(np.float64)
    sign_ret = np.sign(ret)
    obv = np.cumsum(np.where(np.isfinite(ret), sign_ret * v, 0.0), axis=0).astype(np.float64)
    shape = c.shape

    def b2(arr: np.ndarray) -> np.ndarray:
        return np.broadcast_to(arr[:, None], shape).copy()

    b_c = b2(np.asarray(d["B_000905.SH_close"], dtype=np.float64))
    b_o = b2(np.asarray(d["B_000905.SH_open"], dtype=np.float64))
    b_ret = b_c / obs_shift(b_c, 1) - 1.0
    b300_c = b2(np.asarray(d["B_000300.SH_close"], dtype=np.float64))
    b300_ret = b300_c / obs_shift(b300_c, 1) - 1.0
    adv = {w: _roll_mean(A, w) for w in (5, 10, 15, 20, 30, 40, 50, 60, 80, 150, 180)}
    variables = {
        "o": o, "h": h, "l": l, "c": c, "v": v,
        "open": o, "high": h, "low": l, "close": c, "volume": v,
        "amount": amt, "A": A, "a": A, "vwap": vwap,
        "ret": ret, "returns": ret, "r": ret, "dc": dc, "log_vol": log_vol,
        "ma5": ma5, "ma10": ma10, "ma20": ma20, "ma60": ma60, "tr": tr,
        "gk_var": gk_var, "amp": amp, "log_amt": log_amt, "obv": obv,
        "adv20": adv[20], "adv5": adv[5], "adv10": adv[10], "adv15": adv[15],
        "adv30": adv[30], "adv40": adv[40], "adv50": adv[50], "adv60": adv[60],
        "adv80": adv[80], "adv150": adv[150], "adv180": adv[180],
        "bench_ret": b_ret, "bench_c": b_c, "bench_o": b_o,
        "bench300_ret": b300_ret, "bench300_c": b300_c,
        "mkt_ret": b300_ret,
    }
    return variables, dates, symbols, targets


def _direct_columns(
    vd: dict[str, np.ndarray],
    dates: list[str],
) -> dict[str, np.ndarray]:
    """Compute non-DSL / missing-from-V5 columns as last-row vectors."""
    o, h, l, c, v = vd["o"], vd["h"], vd["l"], vd["c"], vd["v"]
    amt, ret, dc, tr = vd["amount"], vd["ret"], vd["dc"], vd["tr"]
    vwap = vd["vwap"]
    last = lambda arr: np.asarray(arr[-1], dtype=np.float64).copy()  # noqa: E731
    out: dict[str, np.ndarray] = {}

    # momentum
    for n in (1, 3, 5, 10, 20, 60, 120, 250):
        out[f"mom_ret_{n}d"] = last(c / obs_shift(c, n) - 1.0)
    out["mom_12_1"] = last(obs_shift(c, 20) / obs_shift(c, 250) - 1.0)
    out["mom_ma_gap_5"] = last(c / _roll_mean(c, 5) - 1.0)
    out["mom_ma_gap_20"] = last(c / _roll_mean(c, 20) - 1.0)
    out["mom_ma_gap_60"] = last(c / _roll_mean(c, 60) - 1.0)

    # position
    mx20, mn20 = _roll_max(h, 20), _roll_min(l, 20)
    out["pos_close_20"] = last((c - mn20) / (mx20 - mn20))
    out["pos_dist_high_250"] = last(c / _roll_max(c, 250) - 1.0)
    out["pos_dist_low_250"] = last(c / _roll_min(c, 250) - 1.0)
    flag_hi = np.where(np.isfinite(c), (c >= _roll_max(c, 20)).astype(float), np.nan)
    flag_hi = np.where(np.isfinite(_roll_max(c, 20)), flag_hi, np.nan)
    out["pos_high_days_20"] = last(obs_shift(_roll_sum(flag_hi, 20), 1))
    up = np.where(np.isfinite(c) & np.isfinite(dc), (c > dc).astype(float), np.nan)
    out["pos_up_ratio_20"] = last(_roll_mean(up, 20))
    out["pos_dd_60"] = last(1.0 - c / _roll_max(c, 60))

    # volatility
    out["vol_std_60"] = last(_roll_std(ret, 60))
    with np.errstate(divide="ignore", invalid="ignore"):
        out["vol_parkinson_20"] = last(
            np.sqrt(_roll_mean(np.log(h / l) ** 2, 20) / (4.0 * np.log(2.0)))
        )
    out["vol_downside_20"] = last(_roll_std(np.minimum(ret, 0.0), 20))
    b300 = vd["bench300_ret"]
    beta = _roll_corr(ret, b300, 60) * _roll_std(ret, 60) / _roll_std(b300, 60)
    out["vol_beta_300_60"] = last(beta)

    # liquidity / amount
    out["amt_ratio_1_5"] = last(amt / _roll_mean(amt, 5))
    out["vol_ratio_5_20"] = last(_roll_mean(v, 5) / _roll_mean(v, 20))
    out["amt_amihud_20"] = last(_roll_mean(np.abs(ret) / (amt + 1e-12), 20) * 1e5)
    out["amt_corr_pv_20"] = last(_roll_corr(ret, v, 20))

    # non-DSL technical indicators
    out["vol_amp_1"] = last((h - l) / c)
    out["vol_amp_20"] = last(_roll_mean((h - l) / c, 20))
    out["vol_gk_20"] = last(np.sqrt(_roll_mean(np.maximum(vd["gk_var"], 0.0), 20)))
    # MFI14 on typical price money flow
    typ = (h + l + c) / 3.0
    dtyp = typ - obs_shift(typ, 1)
    mf = typ * v
    pos_mf = np.where(dtyp > 0, mf, 0.0)
    neg_mf = np.where(dtyp < 0, mf, 0.0)
    pos_s = _cumsum_rolling(pos_mf, 14, "sum", min_periods=7)
    neg_s = _cumsum_rolling(neg_mf, 14, "sum", min_periods=7)
    out["mfi_14"] = last(100.0 - 100.0 / (1.0 + pos_s / (neg_s + 1e-12)))
    # Bollinger
    mid = _roll_mean(c, 20)
    sd20 = _roll_std(c, 20)
    up_bb, lo_bb = mid + 2.0 * sd20, mid - 2.0 * sd20
    out["tech_bb_width"] = last((up_bb - lo_bb) / mid)
    out["tech_bb_pos"] = last((c - lo_bb) / (up_bb - lo_bb))
    # CCI20
    typ_ma = _roll_mean(typ, 20)
    md = _roll_mean(np.abs(typ - typ_ma), 20)
    out["tech_cci_20"] = last((typ - typ_ma) / (0.015 * md))
    # ADX14 (Wilder smoothing via ewm alpha=1/14)
    up_move = h - obs_shift(h, 1)
    dn_move = obs_shift(l, 1) - l
    plus_dm = np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0)
    atr = _obs_ewm(tr, 1.0 / 14.0)
    pdi = 100.0 * _obs_ewm(plus_dm, 1.0 / 14.0) / (atr + 1e-12)
    mdi = 100.0 * _obs_ewm(minus_dm, 1.0 / 14.0) / (atr + 1e-12)
    dx = 100.0 * np.abs(pdi - mdi) / (pdi + mdi + 1e-12)
    out["tech_adx_14"] = last(_obs_ewm(dx, 1.0 / 14.0))
    # MACD
    ema12 = _obs_ewm(c, 2.0 / 13.0)
    ema26 = _obs_ewm(c, 2.0 / 27.0)
    dif = ema12 - ema26
    dea = _obs_ewm(dif, 2.0 / 10.0)
    out["tech_macd_dif"] = last(dif)
    out["tech_macd_dea"] = last(dea)
    out["tech_macd_hist"] = last(2.0 * (dif - dea))
    # RSI
    d1 = c - dc
    gain = np.maximum(d1, 0.0)
    loss = np.maximum(-d1, 0.0)
    for span in (6, 14):
        ag = _obs_ewm(gain, 1.0 / span)
        al = _obs_ewm(loss, 1.0 / span)
        out[f"tech_rsi_{span}"] = last(100.0 - 100.0 / (1.0 + ag / (al + 1e-12)))
    # KDJ (9-day RSV, span=3 ewm)
    hh9 = pd.DataFrame(h).rolling(9, min_periods=1).max().to_numpy(dtype=np.float64)
    ll9 = pd.DataFrame(l).rolling(9, min_periods=1).min().to_numpy(dtype=np.float64)
    rsv = np.where(hh9 > ll9, (c - ll9) / (hh9 - ll9) * 100.0, np.nan)
    kdj_k = _obs_ewm(rsv, 0.5)
    kdj_d = _obs_ewm(kdj_k, 0.5)
    out["tech_kdj_k"] = last(kdj_k)
    out["tech_kdj_d"] = last(kdj_d)
    out["tech_kdj_j"] = last(3.0 * kdj_k - 2.0 * kdj_d)
    out["tech_ma_bull_align"] = last(
        ((_roll_mean(c, 5) > _roll_mean(c, 10))
         & (_roll_mean(c, 10) > _roll_mean(c, 20))
         & (_roll_mean(c, 20) > _roll_mean(c, 60))).astype(float)
    )

    # form
    out["form_gap_1"] = last(o / dc - 1.0)
    up_bool = np.where(np.isfinite(c) & np.isfinite(dc), (c > dc).astype(float), 0.0)
    consec = np.zeros_like(up_bool)
    for i in range(consec.shape[0]):
        consec[i] = np.where(up_bool[i] > 0, (consec[i - 1] + 1.0) if i else 1.0, 0.0)
    out["form_consec_up_5"] = last(np.minimum(consec, 4.0))
    skew20 = pd.DataFrame(ret).rolling(20, min_periods=10).skew().to_numpy(dtype=np.float64)
    kurt20 = pd.DataFrame(ret).rolling(20, min_periods=10).kurt().to_numpy(dtype=np.float64)
    out["form_ret_skew_20"] = last(skew20)
    out["form_ret_kurt_20"] = last(kurt20)

    # cross-section ranks / z
    log_amt20 = np.log(_roll_mean(amt, 20))
    mom20 = c / obs_shift(c, 20) - 1.0
    vol20 = _roll_std(ret, 20)
    out["cs_mom_20_rank"] = _rank_pct_last(mom20[-1])
    out["cs_vol_20_rank"] = _rank_pct_last(vol20[-1])
    out["cs_amt_20_rank"] = _rank_pct_last(log_amt20[-1])
    out["cs_mom_20_z"] = _winsor_z_last(mom20[-1], 0.01)
    out["cs_amt_20_z"] = _winsor_z_last(log_amt20[-1], 0.01)

    # named missing columns solvable from V5 / Alpha158 definitions
    out["LOW10"] = last(obs_shift(l, 10) / c)
    out["a158_KLOW"] = last((np.minimum(o, c) - l) / o)
    out["a158_KUP"] = last((h - np.maximum(o, c)) / o)
    d_up = np.maximum(c - dc, 0.0)
    d_abs = np.abs(c - dc)
    out["a158_SUMP5"] = last(_roll_sum(d_up, 5) / (1.0 + _roll_sum(d_abs, 5)))
    out["a158_VMA5"] = last(_roll_mean(v, 5) / (v + 1.0))
    out["Alpha191_015"] = out["form_gap_1"].copy()
    out["feat_log_vol"] = _rank_pct_last(vd["log_vol"][-1])

    return out


def _merge_overrides() -> dict[str, str]:
    ov = dict(FD_OVERRIDES)
    return ov


# Columns absent from V5_FIELDS or whose official implementation differs from the
# V5 dictionary text, recovered from the public QuantDB field dictionary
# (https://quantdb.cn/docs/fields.html) and verified against dt=20261218.
ETF_EXTRA_FORMULAS: dict[str, str] = {
    "a101_061": "(R(vwap - MIN(vwap, 16)) < R(CORR(vwap, adv180, 18)))",
    "a101_077": "rank(decay_linear(correlation(high, adv60, 3.54576), 5.79691))",
    "a101_082": (
        "rank(decay_linear(delta(open, 1.01668), 10.7383))"
        "*rank(decay_linear(correlation(open, adv10, 3.42396), 7.36179))"
    ),
    "a101_094": (
        "rank(decay_linear(correlation(vwap, adv60, 4.90982), 5.129))"
        "*ts_rank(decay_linear(ts_rank(correlation("
        "ts_rank(vwap, 5.71423), ts_rank(close, 5.71423), 10.4069), 19.4169), 19.4169), 2.54415)"
    ),
    "feat_wq_a027": "IF(R(MEAN(CORR(R(vwap), R(v), 6), 2)) > 0.5, -1.0, 1.0)",
    "gtja_006": "(RANK(SIGN(DELTA((((OPEN*0.85)+(HIGH*0.15))),4)))*-1)",
    "gtja_010": "R(MAX(POWER(IF(ret < 0, STD(ret, 20), c), 2), 5))",
    "gtja_044": (
        "TSRANK(DECAYLINEAR(CORR(((LOW)),MEAN(VOLUME,10),7),6),4)"
        "+TSRANK(DECAYLINEAR(DELTA((VWAP),3),10),15)"
    ),
    "gtja_083": "(-1*RANK(COVIANCE(RANK(HIGH),RANK(VOLUME),5)))",
    "gtja_087": (
        "((RANK(DECAYLINEAR(DELTA(VWAP,4),7))"
        "+TSRANK(DECAYLINEAR(((((LOW*0.9)+(LOW*0.1))-VWAP)"
        "/(OPEN-((HIGH+LOW)/2))),11),7))*-1)"
    ),
    "Alpha191_158": "(h - l) / c",
    "feat_day_vol_vbr": "v / (MAX(v, 20) + 1e-12)",
    "feat_labs_bs": "Z(MEAN(IF(ret > 0, v, 0), 20) / (MEAN(v, 20) + 1e-12))",
    "feat_realised_skewness_20": "MEAN(POWER(ret - MEAN(ret, 20), 3), 20)",
    "feat_ret_skew_b3": "MEAN(POWER(MEAN(ret, 3) - MEAN(ret, 20), 3), 20)",
    "feat_qtfm_at": "(h - l) / (h + l + 1e-12) * SIGN(DELTA(c, 5))",
    "f13_0291": "MEAN((c - o) / (o + 1e-12), 20)",
    "f13_0550": "SUM(v * (c - o) / (c + 1e-12), 20) / (SUM(v, 20) + 1e-12)",
    "JQ110_CCI_020": "CCI($close, $high, $low, 20)",
    "JQ110_VOSC": "VOSC($volume, 5, 20)",
    "TDXGS_ATR20_RATIO": (
        "0.5 * MEAN(MAX2(MAX2(h - l, ABS(h - dc)), ABS(l - dc)), 20) / (c + 1e-12)"
    ),
}


def compute_etf_factor_arrays(
    panel_npz: str | Path,
    *,
    cache_size: int = 32,
) -> tuple[dict[str, np.ndarray], dict[str, str], list[str], list[str], list[str]]:
    vd, dates, symbols, targets = load_etf_variables(panel_npz)
    direct = _direct_columns(vd, dates)
    from backend.services.engine.data_platform.quantdb_factor_v5 import V5_FIELDS

    ev = FactorEvaluatorNP(vd, cache_size=cache_size)
    overrides = _merge_overrides()
    results: dict[str, np.ndarray] = {}
    errors: dict[str, str] = {}
    cols = etf_columns()
    base_cols = {"symbol", "date", "time", "open", "high", "low", "close", "volume", "amount"}
    for col in cols:
        if col in base_cols:
            continue
        if col in direct:
            results[col] = direct[col]
            continue
        meta = V5_FIELDS.get(col)
        formula = overrides.get(col) or ETF_EXTRA_FORMULAS.get(col) or str((meta or {}).get("formula") or "")
        if not formula.strip():
            continue
        try:
            res = ev.evaluate(formula)
            if isinstance(res, np.ndarray):
                arr = res[-1] if res.ndim == 2 else np.full(len(symbols), float(res))
            else:
                arr = np.full(len(symbols), float(res))
            if arr.dtype == np.bool_:
                arr = arr.astype(np.float64)
            results[col] = np.asarray(arr, dtype=np.float64)
        except Exception as exc:  # noqa: BLE001
            errors[col] = f"{type(exc).__name__}: {exc}"
    return results, errors, vd, dates, symbols


def build_etf_factor_snapshot(
    end_date: str,
    *,
    out_root: str | Path | None = None,
    data_root: str | Path | None = None,
    adj_root: str | Path | None = None,
    lookback: int = DEFAULT_LOOKBACK,
    cache_size: int = 32,
    write: bool = True,
    panel_refresh: bool = False,
) -> dict[str, Any]:
    end_date = str(end_date).replace("-", "")[:8]
    t0 = time.time()
    cache = _panel_cache_path(end_date, lookback)
    if panel_refresh or not cache.is_file():
        panel_path = load_etf_panel(
            end_date,
            lookback=lookback,
            data_root=data_root,
            adj_root=adj_root,
            refresh=panel_refresh,
        )
    else:
        panel_path = cache
    results, errors, vd, dates, symbols = compute_etf_factor_arrays(panel_path, cache_size=cache_size)
    d = np.load(panel_path, allow_pickle=True)
    targets = [str(x) for x in d["target_symbols"]]
    sym_idx = {s: i for i, s in enumerate(symbols)}
    idx = np.array([sym_idx.get(s, -1) for s in targets], dtype=np.int64)
    good = idx >= 0

    def pick(arr: np.ndarray) -> np.ndarray:
        vals = np.full(len(targets), np.nan, dtype=np.float64)
        if arr.ndim == 2:
            arr = arr[-1]
        vals[good] = np.asarray(arr, dtype=np.float64)[idx[good]]
        return vals

    cols = etf_columns()
    data: dict[str, Any] = {
        "symbol": np.array(targets, dtype=object),
        "date": pd.Timestamp(end_date),
        "time": pd.Timestamp(end_date),
    }
    for col in ("open", "high", "low", "close", "volume", "amount"):
        data[col] = pick(vd[col])
    for col in cols:
        if col in data:
            continue
        if col in results:
            data[col] = pick(results[col])
        else:
            data[col] = np.full(len(targets), np.nan, dtype=np.float64)
    out = pd.DataFrame(data)[cols]
    out_path = None
    if write:
        base = (
            Path(out_root) / "6_ml_datasets" / "etf_factors"
            if out_root
            else REPO_ROOT / "data" / "ashare_build" / "reference" / "6_ml_datasets" / "etf_factors"
        )
        target = base / f"dt={end_date}" / "data.parquet"
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.parent / ".tmp-data.parquet"
        out.to_parquet(tmp, index=False)
        tmp.replace(target)
        out_path = str(target)
    covered = sum(1 for c in cols if c not in ("symbol", "date", "time") and c in results)
    return {
        "dataset": "etf_factors",
        "end_date": end_date,
        "rows": int(len(out)),
        "columns": int(len(out.columns)),
        "factor_columns_covered": covered,
        "formula_errors": len(errors),
        "error_sample": dict(list(errors.items())[:12]),
        "output": out_path,
        "elapsed_seconds": round(time.time() - t0, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--date", required=True)
    ap.add_argument("--out-root", default="")
    ap.add_argument("--data-root", default="")
    ap.add_argument("--adj-root", default="")
    ap.add_argument("--lookback", type=int, default=DEFAULT_LOOKBACK)
    ap.add_argument("--cache-size", type=int, default=32)
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--refresh-panel", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    rep = build_etf_factor_snapshot(
        args.date,
        out_root=Path(args.out_root) if args.out_root else None,
        data_root=Path(args.data_root) if args.data_root else None,
        adj_root=Path(args.adj_root) if args.adj_root else None,
        lookback=args.lookback,
        cache_size=args.cache_size,
        write=not args.no_write,
        panel_refresh=args.refresh_panel,
    )
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
