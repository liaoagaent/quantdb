"""Build / validate ``6_ml_datasets/factor_dictionary`` (V5, 571 columns).

The 231 base columns are copied from the official ``l1_l2_factors`` partition;
the remaining 340 formula columns are evaluated from the V5 dictionary
``quantdb_factor_v5.V5_FIELDS`` on a wide stock panel (daily_backward prices
blended with l1_l2 cell corrections, valuation fundamentals and 000001.SH
benchmark).  Evaluation runs on float64 NumPy matrices in worker processes.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from .factor_expr import compile_formula
from .factor_expr_np import (
    FactorEvaluatorNP,
    _cumsum_rolling,
    obs_shift,
)
from .fin_schema import REPO_ROOT, cache_dir, load_legacy_schemas

log = logging.getLogger("ashare_daily.factor_dictionary")

SCHEMA_KEY = "6_ml_datasets/factor_dictionary"
DEFAULT_LOOKBACK = 900
# Extra rows kept before a formula's computed lookback to absorb internal
# one-day shifts (PSY/BR) and rolling-kernel boundary effects.
_SLICE_MARGIN = 2
_LOOKBACK_INF = 10**9
# Stateful rolling kernels (pandas rolling sum/corr, Kahan mean) carry tiny
# floating-point history into each row.  A few formulas turn that into
# near-tie cross-sectional rank flips; keep them on the full panel so their
# values stay bit-identical to the full-history evaluation.
_FULL_PANEL_COLUMNS = frozenset({
    "JQ110_CCI_010",
    "a158_CORR30",
    "a158_STD5",
    "f13_0221",
    "feat_ar_mid_ma21",
    "feat_ar_vw_ma21",
    "feat_coin_ret_ac_ma21",
    "feat_d1_dazzling_vol_mod_z",
    "feat_dstd_amt_ma21",
    "feat_patv_std",
    "feat_plv_valley_n_ma21",
    "feat_surge_volatility",
    "feat_vol_ac1_b3",
    "feat_vol_valley_ma21",
    "feat_wq_a015",
    "feat_wq_a029",
    "feat_wq_a040",
    "feat_wq_a045",
    "feat_yyc_step_ma21",
})
_ROLL_WIN_ARGS = {
    "sum": (1,),
    "mean": (1,),
    "std": (1,),
    "stddev": (1,),
    "decay": (1,),
    "decaylinear": (1,),
    "tsrank": (1,),
    "ts_rank": (1,),
    "pricerank": (1,),
    "tsargmax": (1,),
    "ts_argmax": (1,),
    "tsargmin": (1,),
    "ts_argmin": (1,),
    "idxmax": (1,),
    "idxmin": (1,),
    "highday": (1,),
    "lowday": (1,),
    "qtl": (1,),
    "quantile": (1,),
    "reg": (1,),
    "resi": (1,),
    "ols_slope": (1,),
    "skew": (1,),
    "ma": (1,),
    "moving_average": (1,),
    "tsmin": (1,),
    "tsmax": (1,),
    "tssum": (1,),
    "count": (1,),
    "sumif": (1,),
    "aroonup": (1,),
    "boll_dn": (1,),
    "cci": (3,),
    "ar": (4,),
    "br": (4,),
    "psy": (1,),
    "corr": (2,),
    "correlation": (2,),
    "cov": (2,),
    "coviance": (2,),
    "covariance": (2,),
}
_INF_HISTORY_FUNCS = frozenset({"ema", "ema_span", "sma", "mass", "psyma"})
_ELEMENTWISE_FUNCS = frozenset({
    "abs", "log", "ln", "sqrt", "power", "signedpower", "sign", "max2", "min2",
    "greater", "and", "or", "if", "r", "rank", "z", "winsor_z", "scale",
})


def _const_int(node: Any) -> int | None:
    if isinstance(node, tuple) and node and node[0] == "num":
        return int(round(float(node[1])))
    return None


def _formula_lookback(node: Any) -> int:
    """Estimate the minimum history rows needed for a formula AST.

    Returns ``_LOOKBACK_INF`` when the formula contains recursive/exponential
    operators or unknown functions; callers fall back to the full panel.
    """
    if not isinstance(node, tuple):
        return 0
    kind = node[0]
    if kind in ("num", "var"):
        return 0
    if kind == "call":
        fname = str(node[1]).lower()
        args = node[2]
        if fname in _INF_HISTORY_FUNCS:
            return _LOOKBACK_INF
        if fname in ("ref", "delay", "delta"):
            n = _const_int(args[1]) if len(args) > 1 else None
            if n is None:
                return _LOOKBACK_INF
            return _formula_lookback(args[0]) + max(0, n)
        if fname == "rank" and len(args) >= 2:
            w = _const_int(args[1])
            if w is None:
                return _LOOKBACK_INF
            return _formula_lookback(args[0]) + max(0, w - 1)
        if fname in ("max", "min") and len(args) >= 2:
            w = _const_int(args[1])
            if w is None:
                return max((_formula_lookback(a) for a in args), default=0)
            return _formula_lookback(args[0]) + max(0, w - 1)
        if fname == "vosc":
            if len(args) < 3:
                return _LOOKBACK_INF
            wins = [_const_int(args[1]), _const_int(args[2])]
            if any(w is None for w in wins):
                return _LOOKBACK_INF
            data_lb = max((_formula_lookback(a) for a in args), default=0)
            return data_lb + max(0, max(wins) - 1)
        widx = _ROLL_WIN_ARGS.get(fname)
        if widx is not None:
            if max(widx) >= len(args):
                return _LOOKBACK_INF
            wins = [_const_int(args[i]) for i in widx]
            if any(w is None for w in wins):
                return _LOOKBACK_INF
            data_lb = max((_formula_lookback(a) for a in args), default=0)
            return data_lb + max(0, max(wins) - 1)
        if fname in _ELEMENTWISE_FUNCS:
            return max((_formula_lookback(a) for a in args), default=0)
        return _LOOKBACK_INF
    best = 0
    for child in node[1:]:
        if isinstance(child, tuple):
            best = max(best, _formula_lookback(child))
        elif isinstance(child, list):
            best = max(best, max((_formula_lookback(x) for x in child), default=0))
    return best
VALUATION_FIELDS = [
    "total_mv",
    "float_mv",
    "net_profit_ttm",
    "equity",
    "pb",
    "pe_ttm",
    "total_capital",
    "circulating_capital",
    "annual_net_profit",
    "revenue_ttm",
]
BENCHMARKS = ("000905.SH",)


def _dq(path: Path) -> str:
    return str(path).replace("\\", "/")


def _panel_cache_path(end_date: str, lookback: int) -> Path:
    return cache_dir() / "factor_panel" / f"panel_{end_date}_{lookback}.npz"


def load_panel(
    end_date: str,
    *,
    lookback: int = DEFAULT_LOOKBACK,
    data_root: str | Path | None = None,
    refresh: bool = False,
) -> Path:
    """Build/load a wide cache panel for ``end_date`` and return its npz path."""
    end_date = str(end_date).replace("-", "")[:8]
    cache = _panel_cache_path(end_date, lookback)
    if cache.is_file() and not refresh:
        return cache
    cache.parent.mkdir(parents=True, exist_ok=True)
    root = Path(data_root) if data_root else REPO_ROOT / "data" / "quantdb"
    con = duckdb.connect()
    try:
        # trading dates from daily_backward partitions
        part_dir = root / "1_kline_data" / "daily_backward"
        all_dates = sorted(
            p.name[3:]
            for p in part_dir.glob("dt=*")
            if p.name[3:].isdigit() and p.name[3:] <= end_date
        )
        if not all_dates:
            raise RuntimeError(f"no daily_backward partitions <= {end_date}")
        dates = all_dates[-lookback:]
        start_date = dates[0]
        t0 = time.time()
        bw_glob = _dq(root / "1_kline_data" / "daily_backward" / "dt=*" / "data.parquet")
        bw = con.execute(
            f"""
            SELECT symbol, time, open, high, low, close, volume, amount
            FROM read_parquet('{bw_glob}')
            WHERE time >= TIMESTAMP '{start_date[:4]}-{start_date[4:6]}-{start_date[6:]}'
              AND time <= TIMESTAMP '{end_date[:4]}-{end_date[4:6]}-{end_date[6:]}'
            """
        ).fetchdf()
        log.info("panel base rows=%d symbols=%d (%.1fs)", len(bw), bw["symbol"].nunique(), time.time() - t0)
        bw = bw.sort_values(["symbol", "time"])
        symbols_set = set(bw["symbol"].astype(str))
        idx = pd.to_datetime(
            [f"{d[:4]}-{d[4:6]}-{d[6:]}" for d in dates]
        )
        start_ts = idx[0]
        end_ts = idx[-1]
        W: dict[str, pd.DataFrame] = {}
        for col in ["open", "high", "low", "close", "volume", "amount"]:
            W[col] = bw.pivot(index="time", columns="symbol", values=col).reindex(
                index=idx
            )
        # l1_l2 corrections (later snapshots update a handful of adjusted prices)
        l2_glob = _dq(root / "6_ml_datasets" / "l1_l2_factors" / "dt=*" / "data.parquet")
        l2 = con.execute(
            f"""
            SELECT symbol, date, open, high, low, close, volume, amount
            FROM read_parquet('{l2_glob}')
            WHERE date >= TIMESTAMP '{start_date[:4]}-{start_date[4:6]}-{start_date[6:]}'
              AND date <= TIMESTAMP '{end_date[:4]}-{end_date[4:6]}-{end_date[6:]}'
            """
        ).fetchdf()
        log.info("panel l2 rows=%d (%.1fs)", len(l2), time.time() - t0)
        l2 = l2.sort_values(["symbol", "date"])
        l2_syms = sorted(set(l2["symbol"].astype(str)))
        all_syms = sorted(symbols_set | set(l2_syms))
        cols = pd.Index(all_syms)
        for col in list(W):
            W[col] = W[col].reindex(columns=cols)
        for col in ["open", "high", "low", "close", "volume", "amount"]:
            piv = l2.pivot(index="date", columns="symbol", values=col).reindex(
                index=idx, columns=cols
            )
            arr = W[col].to_numpy(dtype=np.float64, copy=True)
            l2arr = piv.to_numpy(dtype=np.float64)
            mask = np.isfinite(l2arr)
            arr[mask] = l2arr[mask]
            W[col] = pd.DataFrame(arr, index=idx, columns=cols)
        del bw, l2
        # unadjusted close -> adjusted vwap
        raw_glob = _dq(root / "1_kline_data" / "daily_unadjusted" / "dt=*" / "data.parquet")
        raw = con.execute(
            f"""
            SELECT symbol, time, close FROM read_parquet('{raw_glob}')
            WHERE time >= TIMESTAMP '{start_date[:4]}-{start_date[4:6]}-{start_date[6:]}'
              AND time <= TIMESTAMP '{end_date[:4]}-{end_date[4:6]}-{end_date[6:]}'
            """
        ).fetchdf()
        rawc = raw.pivot(index="time", columns="symbol", values="close").reindex(
            index=idx, columns=cols
        )
        # Symbols outside the l1_l2 snapshot universe rely on daily_backward
        # directly.  A transient adjustment factor update can leave their
        # cumulative backward factor below its historical peak (e.g. a
        # one-day factor spike followed by a stale lower value).  Restore the
        # cumulative level by scaling the whole history for such symbols;
        # a constant factor preserves returns and rolling statistics.
        l2_sym_set = set(l2_syms)
        non_l2 = [c for c in cols if c not in l2_sym_set]
        if non_l2:
            c_arr = W["close"][non_l2].to_numpy(dtype=np.float64, copy=False)
            u_arr = rawc[non_l2].to_numpy(dtype=np.float64, copy=False)
            ratios = c_arr / u_arr
            repaired = 0
            for j, col in enumerate(non_l2):
                r = ratios[:, j]
                if not np.isfinite(r[-1]) or r[-1] <= 0:
                    continue
                valid = np.isfinite(r) & (r > 0)
                peak = float(r[valid].max())
                last = float(r[-1])
                if peak > last * (1.0 + 1e-4):
                    scale = peak / last
                    for k in ("open", "high", "low", "close"):
                        W[k].loc[:, col] = W[k][col] * scale
                    repaired += 1
            if repaired:
                log.info(
                    "panel repaired cumulative adjustment level for %d non-l2 symbols",
                    repaired,
                )
        # Repair one-day cumulative-factor glitches across the whole panel
        # (both l2-covered names such as 000615.SZ on 20251229 and non-l2
        # names such as 920978.BJ on 20260710).  The backward adjustment
        # factor must be piecewise-monotone between corporate actions; a
        # transient one-day spike/dip relative to both neighbouring finite
        # ratios is a data glitch.  Clamp the ratio into the neighbour
        # interval so event-day factor steps are preserved.
        ratio = W["close"] / rawc
        r_arr = ratio.to_numpy(dtype=np.float64)
        prev_r = ratio.shift(1).ffill().to_numpy(dtype=np.float64)
        next_r = ratio.shift(-1).bfill().to_numpy(dtype=np.float64)
        lo_r = np.minimum(prev_r, next_r)
        hi_r = np.maximum(prev_r, next_r)
        bad_ratio = (
            np.isfinite(r_arr)
            & (r_arr > 0)
            & np.isfinite(lo_r)
            & np.isfinite(hi_r)
            & ((r_arr > hi_r * (1.0 + 1e-4)) | (r_arr < lo_r * (1.0 - 1e-4)))
        )
        if bad_ratio.any():
            clamped = np.clip(r_arr, lo_r, hi_r)
            scale = np.ones_like(r_arr)
            scale[bad_ratio] = clamped[bad_ratio] / r_arr[bad_ratio]
            repaired_cells = int(bad_ratio.sum())
            for k in ("open", "high", "low", "close"):
                arr = W[k].to_numpy(dtype=np.float64, copy=True)
                arr[bad_ratio] *= scale[bad_ratio]
                W[k] = pd.DataFrame(arr, index=W[k].index, columns=W[k].columns)
            log.info(
                "panel repaired %d transient adjustment-factor cells",
                repaired_cells,
            )
        adj = W["close"] / rawc
        # amount/volume is undefined on suspended (zero-volume) days; keep NaN so
        # cross-sectional ranks / rolling statistics skip them like the official engine.
        vwap = (
            W["amount"] * 10000.0 * adj / W["volume"].where(W["volume"] > 0)
        ).astype(np.float64)
        # valuation fields
        val_glob = _dq(root / "5_technical_derived" / "valuation" / "dt=*" / "data.parquet")
        val = con.execute(
            f"""
            SELECT symbol, time, {', '.join(VALUATION_FIELDS)}
            FROM read_parquet('{val_glob}')
            WHERE time >= TIMESTAMP '{start_date[:4]}-{start_date[4:6]}-{start_date[6:]}'
              AND time <= TIMESTAMP '{end_date[:4]}-{end_date[4:6]}-{end_date[6:]}'
            """
        ).fetchdf()
        log.info("panel valuation rows=%d (%.1fs)", len(val), time.time() - t0)
        val = val.sort_values(["symbol", "time"])
        val_cols = sorted(set(val["symbol"].astype(str)) | set(all_syms))
        cols = pd.Index(val_cols)
        for k in list(W):
            W[k] = W[k].reindex(columns=cols)
        vwap = vwap.reindex(columns=cols)
        V: dict[str, np.ndarray] = {}
        for col in VALUATION_FIELDS:
            V[col] = (
                val.pivot(index="time", columns="symbol", values=col)
                .reindex(index=idx, columns=cols)
                .to_numpy(dtype=np.float64)
            )
        del val, raw, rawc
        arrays: dict[str, Any] = {}
        for k, df in W.items():
            arrays[f"W_{k}"] = df.to_numpy(dtype=np.float64)
        arrays["W_vwap"] = vwap.to_numpy(dtype=np.float64)
        for k, arr in V.items():
            arrays[f"V_{k}"] = arr
        # benchmark index
        idx_glob = _dq(root / "1_kline_data" / "index_daily" / "dt=*" / "data.parquet")
        bidx = con.execute(
            f"""
            SELECT symbol, time, open, close FROM read_parquet('{idx_glob}')
            WHERE time >= TIMESTAMP '{start_date[:4]}-{start_date[4:6]}-{start_date[6:]}'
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
        tmp = cache.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **arrays)
        tmp.replace(cache)
        log.info("panel cache saved %s (%.1fs)", cache, time.time() - t0)
    finally:
        con.close()
    return cache


def load_base_variables(panel_npz: str | Path) -> tuple[dict[str, np.ndarray], list[str], list[str]]:
    d = np.load(panel_npz, allow_pickle=True)
    dates = [str(x) for x in d["dates"]]
    symbols = [str(x) for x in d["symbols"]]
    def M(k: str) -> np.ndarray:
        return np.asarray(d[k], dtype=np.float64)
    o, h, l, c = M("W_open"), M("W_high"), M("W_low"), M("W_close")
    v, amt, vwap = M("W_volume"), M("W_amount"), M("W_vwap")
    # Legacy panel caches stored vwap=0 on zero-volume days; treat as undefined.
    vwap = np.where(v > 0, vwap, np.nan).astype(np.float64)
    V = {k: M("V_" + k) for k in VALUATION_FIELDS}
    dc = obs_shift(c, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret = (c / dc - 1.0).astype(np.float64)
        # Official factor engine defines log_vol = LOG(volume); zero-volume days are missing.
        log_vol = np.where(v > 0, np.log(np.where(v > 0, v, np.nan)), np.nan).astype(np.float64)
    b_close = np.asarray(d["B_000905.SH_close"], dtype=np.float64)
    b_open = np.asarray(d["B_000905.SH_open"], dtype=np.float64)
    n = len(b_close)
    shape = c.shape
    def b2(arr: np.ndarray) -> np.ndarray:
        return np.broadcast_to(arr[:, None], shape).copy()
    b_c = b2(b_close)
    b_o = b2(b_open)
    b_ret = (b_c / obs_shift(b_c, 1) - 1.0).astype(np.float64)
    # ``A`` in the V5 formula DSL is the raw amount column in 万元 (not yuan);
    # additive hidden "+1" constants in formulas are calibrated on this scale.
    A = amt.astype(np.float64)
    turn = v / np.where(V["circulating_capital"] > 0, V["circulating_capital"], np.nan)
    roe = V["net_profit_ttm"] / np.where(V["equity"] != 0, V["equity"], np.nan) * 100.0
    adv20 = _cumsum_rolling(amt.astype(np.float64), 20, "mean", min_periods=11)
    variables = {
        "o": o, "h": h, "l": l, "c": c, "v": v,
        "open": o, "high": h, "low": l, "close": c, "volume": v,
        "amount": amt, "A": A, "vwap": vwap,
        "ret": ret, "returns": ret, "dc": dc, "log_vol": log_vol,
        "turn": turn, "mv": V["total_mv"], "np_ttm": V["net_profit_ttm"],
        "pb": V["pb"], "roe": roe, "pe_ttm": V["pe_ttm"],
        "bench_ret": b_ret, "bench_c": b_c, "bench_o": b_o,
        "adv20": adv20,
    }
    return variables, dates, symbols


def _fd_columns() -> list[str]:
    return list(load_legacy_schemas()["factor_dictionary"]["columns"])


def _l2_columns() -> set[str]:
    import pyarrow.parquet as pq

    latest = sorted((REPO_ROOT / "data" / "quantdb" / "6_ml_datasets" / "l1_l2_factors").glob("dt=*"))
    if not latest:
        raise FileNotFoundError("l1_l2_factors partitions not found")
    return set(pq.read_schema(latest[-1] / "data.parquet").names)


def extra_formula_columns() -> list[str]:
    fd_cols = _fd_columns()
    l2_cols = _l2_columns()
    return [c for c in fd_cols if c not in l2_cols]


def base_columns() -> list[str]:
    fd_cols = _fd_columns()
    l2_cols = _l2_columns()
    return [c for c in fd_cols if c in l2_cols]


COLUMN_FORMULA_OVERRIDES: dict[str, str] = {
    # Official QuantDB factor engine keeps the original "+1" numerical
    # smoothing constants.  The generated V5 dictionary text rendered those
    # constants as "+1e-12"; restoring "+1" (and the raw-amount unit for A)
    # aligns the multi-date snapshots below.
    "JQ110_ARBR": (
        "AR($open,$close,$high,$low,20) / (BR($open,$close,$high,$low,20) + 1)"
    ),
    "JQ110_ROC_120": "($close-Ref($close,120))/(Ref($close,120)+1)",
    "JQ110_VROC_06": "($volume-Ref($volume,6))/(Ref($volume,6)+1)",
    "VOLUME11": "Ref($volume, 11) / ($volume + 1)",
    "VOLUME13": "Ref($volume, 13) / ($volume + 1)",
    "VOLUME14": "Ref($volume, 14) / ($volume + 1)",
    "VOLUME15": "Ref($volume, 15) / ($volume + 1)",
    "VOLUME16": "Ref($volume, 16) / ($volume + 1)",
    "VOLUME17": "Ref($volume, 17) / ($volume + 1)",
    "VOLUME18": "Ref($volume, 18) / ($volume + 1)",
    "VOLUME19": "Ref($volume, 19) / ($volume + 1)",
    "VOLUME20": "Ref($volume, 20) / ($volume + 1)",
    "VOLUME21": "Ref($volume, 21) / ($volume + 1)",
    "VOLUME22": "Ref($volume, 22) / ($volume + 1)",
    "VOLUME23": "Ref($volume, 23) / ($volume + 1)",
    "VOLUME24": "Ref($volume, 24) / ($volume + 1)",
    "VOLUME25": "Ref($volume, 25) / ($volume + 1)",
    "VOLUME27": "Ref($volume, 27) / ($volume + 1)",
    "VOLUME29": "Ref($volume, 29) / ($volume + 1)",
    "VOLUME30": "Ref($volume, 30) / ($volume + 1)",
    "VOLUME31": "Ref($volume, 31) / ($volume + 1)",
    "VOLUME33": "Ref($volume, 33) / ($volume + 1)",
    "VOLUME35": "Ref($volume, 35) / ($volume + 1)",
    "VOLUME38": "Ref($volume, 38) / ($volume + 1)",
    "VOLUME4": "Ref($volume, 4) / ($volume + 1)",
    "VOLUME40": "Ref($volume, 40) / ($volume + 1)",
    "VOLUME42": "Ref($volume, 42) / ($volume + 1)",
    "VOLUME48": "Ref($volume, 48) / ($volume + 1)",
    "VOLUME50": "Ref($volume, 50) / ($volume + 1)",
    "VOLUME52": "Ref($volume, 52) / ($volume + 1)",
    "VOLUME54": "Ref($volume, 54) / ($volume + 1)",
    "VOLUME56": "Ref($volume, 56) / ($volume + 1)",
    "VOLUME58": "Ref($volume, 58) / ($volume + 1)",
    "VOLUME7": "Ref($volume, 7) / ($volume + 1)",
    "VOLUME8": "Ref($volume, 8) / ($volume + 1)",
    "VOLUME9": "Ref($volume, 9) / ($volume + 1)",
    "a158_RSV30": "(c - MIN(l, 30)) / (MAX(h, 30) - MIN(l, 30) + 1)",
    "a158_RSV60": "(c - MIN(l, 60)) / (MAX(h, 60) - MIN(l, 60) + 1)",
    "a158_VMA10": "Mean($volume, 10)/($volume+1)",
    "a158_VMA60": "Mean($volume, 60)/($volume+1)",
    "a158_VSTD30": "Std($volume, 30)/($volume+1)",
    "a158_VSTD60": "Std($volume, 60)/($volume+1)",
    "a158_WVMA20": (
        "Std(Abs($close/Ref($close, 1)-1)*$volume, 20)/(Mean(Abs($close/Ref($close, "
        "1)-1)*$volume, 20)+1)"
    ),
    "a158_WVMA30": (
        "Std(Abs($close/Ref($close, 1)-1)*$volume, 30)/(Mean(Abs($close/Ref($close, "
        "1)-1)*$volume, 30)+1)"
    ),
    "f13_0121": (
        "((mv / (np_ttm + 1)) - REF(mv / (np_ttm + 1), 60)) / (ABS(REF(mv / (np_ttm + "
        "1), 60)) + 1)"
    ),
    "f13_0233": "(h - EMA_SPAN(c, 13)) / (c + 1)",
    "f13_0291": "MEAN((c - o) / (h - l + 1), 20)",
    "f13_0310": "(h - MAX2(o, c) - l + MIN2(o, c)) / (dc + 1)",
    "f13_0317": (
        "((MAX(h, 9) + MIN(l, 9)) / 2 - (MAX(h, 26) + MIN(l, 26)) / 2) / (c + 1)"
    ),
    "f13_0350": (
        "(ABS(o - MEAN(c, 20)) + ABS(h - MEAN(c, 20)) + ABS(l - MEAN(c, 20)) + ABS(c - "
        "MEAN(c, 20))) / (MEAN(c, 20) + 1)"
    ),
    "f13_0394": (
        "(EMA_SPAN(SUM(v * (2 * c - h - l) / (h - l + 1), 60), 12) - EMA_SPAN(SUM(v * "
        "(2 * c - h - l) / (h - l + 1), 60), 26)) / (SUM(v, 60) + 1)"
    ),
    "f13_0439": (
        "EMA_SPAN(100 * SUM(MAX2(c - MEAN(c, 20), 0), 20) / (SUM(MAX2(c - MEAN(c, 20), "
        "0), 20) + SUM(MAX2(MEAN(c, 20) - c, 0), 20) + 1), 6)"
    ),
    "f13_0502": (
        "SQRT(MAX2((SUM(IF(ret < 0, POWER(ret, 2), 0), 20) / (SUM(IF(ret < 0, 1, 0), "
        "20) + 1)) - POWER((SUM(IF(ret < 0, ret, 0), 20) / (SUM(IF(ret < 0, 1, 0), 20) "
        "+ 1)), 2), 0))"
    ),
    "f13_0534": (
        "SQRT(DECAY(POWER(((ret - MEAN(ret, 20)) - (COV(ret, bench_ret, 20) / "
        "(STD(bench_ret, 20) + 1)) * (bench_ret - MEAN(bench_ret, 20))), 2), 20))"
    ),
    "f13_0539": "MEAN(A, 20) / (STD(A, 20) + 1)",
    "f13_0550": "SUM(v * (c - o) / (h - l + 1), 20) / (SUM(v, 20) + 1)",
    "f13_0667": "SUM(IF(v < REF(v, 1), (c - REF(c, 1)) / (c + 1), 0), 144)",
    "f13_0669": (
        "(SUM(IF(c > REF(c, 1), A, 0), 40) + 0.5 * SUM(IF(AND(c >= REF(c, 1), c <= "
        "REF(c, 1)), A, 0), 40)) / (SUM(IF(c < REF(c, 1), A, 0), 40) + 0.5 * "
        "SUM(IF(AND(c >= REF(c, 1), c <= REF(c, 1)), A, 0), 40) + 1)"
    ),
    "f13_0670": "SUM(IF(v > REF(v, 1), (c - REF(c, 1)) / (c + 1), 0), 240)",
    "f13_0698": (
        "MEAN((c - MEAN(c, 6)) / (MEAN(c, 6) + 1) - REF((c - MEAN(c, 6)) / (MEAN(c, 6) "
        "+ 1), 18), 20)"
    ),
    "f13_1202": (
        "MEAN(ABS(ret) / (A + 1), 20) * (1 + (c - (h + l + c) / 3) / ((h + l + c) / 3 +"
        " 1)) / (1 + STD(ret, 20))"
    ),
    "f13_1245": "R(1 / (pb + 1)) + R(roe)",
    "feat_abnr_ab": "(o / (dc + 1) - 1) - (c / (o + 1) - 1)",
    "feat_aevl_ae": (
        "R(SUM(ret, 20) / (STD(ret, 20) + 1)) * R(MEAN(A, 5) / (MEAN(A, 20) + 1))"
    ),
    "feat_aevl_vl": "R(MEAN(A, 5) / (MEAN(A, 20) + 1)) * R(-CORR(c, v, 20))",
    "feat_afrg_rg": "TSRANK((h - l) / (dc + 1), 60)",
    "feat_alev_al": "R(-SUM(ret, 5)) * R(v / (MEAN(v, 20) + 1))",
    "feat_amt_attn_diff": (
        "(Z(1e12 * MEAN(ABS(ret) / (A + 1), 20)) + Z(CORR(REF(A, 1), ret, 20)) + "
        "Z(-ABS(DELTA(c, 20)) / (SUM(ABS(DELTA(c, 1)), 20) + 1))) / 3"
    ),
    "feat_anar_disp": "STD(REG(c, 20).resid, 20) / (c + 1)",
    "feat_arow_bw": (
        "R(SUM(ret, 20) * IF(STD(ret, 20) < MEAN(STD(ret, 20), 60), 1, -1) / (STD(ret, "
        "20) + 1))"
    ),
    "feat_asrf_01": (
        "-1 * STD(ret, 60) * (1 + ABS(MEAN(POWER((ret - MEAN(ret, 60)) / (STD(ret, 60) "
        "+ 1), 3), 60)) + MEAN(POWER((ret - MEAN(ret, 60)) / (STD(ret, 60) + 1), 4), "
        "60))"
    ),
    "feat_attn_abn_ret_ma21": (
        "MEAN(ABS(c / (REF(c, 5) + 1) - 1) * (turn / (MEAN(turn, 20) + 1)), 21)"
    ),
    "feat_auto_ap": "Z(DELTA(LOG(mv + 1), 20) - DELTA(MEAN(LOG(A + 1), 20), 20))",
    "feat_cmic_cl": "R((h - l) / (dc + 1)) * R(v / (MEAN(v, 20) + 1))",
    "feat_d1_dazzling_vol_rank": "R(STD(ret, 5) * (v / (MEAN(v, 20) + 1)))",
    "feat_d2_dazzling_vol_std21": "R(STD(ret, 21) * (v / (MEAN(v, 21) + 1)))",
    "feat_day_rt_ai": "(c / (REF(c, 5) + 1) - 1) - (REF(c, 5) / (REF(c, 10) + 1) - 1)",
    "feat_dfm_nl_score": (
        "R(SIGN(MEAN(ret, 20)) * POWER(ABS(MEAN(ret, 20)), 2) / (STD(ret, 20) + 1)) * "
        "R(MAX(v, 20) / (SUM(v, 20) + 1))"
    ),
    "feat_diff_beta3": (
        "CORR(DELTA(log_vol, 1), ret, 60) * (STD(ret, 60) / (STD(DELTA(log_vol, 1), 60)"
        " + 1))"
    ),
    "feat_dpls_dp": "R(Z(SUM(ret, 20)) + Z(v / (MEAN(v, 20) + 1)))",
    "feat_dspo_sr": "Z((h - l) / (dc + 1) * SIGN(MEAN(ret, 20)))",
    "feat_dstd_amt_ma21": "MEAN(Z(STD(A, 20) / (MEAN(A, 20) + 1)), 21)",
    "feat_eifa_01": (
        "(R(c / (REF(c, 20) + 1) - 1) + R(turn) - R(c / (REF(c, 5) + 1) - 1)) / 3"
    ),
    "feat_emmt_em": "Z(MEAN(A, 5) / (MEAN(A, 60) + 1) - 1)",
    "feat_erupt_int_ma21": "MEAN(R(MAX(v / (MEAN(v, 20) + 1), 20)), 21)",
    "feat_esg_ddrec": "R((c - MIN(c, 60)) / (MAX(c, 252) - MIN(c, 252) + 1))",
    "feat_gbsk_sk": "Z(STD(ret, 120)) + Z(turn / (MEAN(turn, 120) + 1))",
    "feat_hgat_tech": (
        "(Z(MEAN(ret, 20) / (STD(ret, 60) + 1)) + Z(-STD(ret, 20)) + Z(-turn) + "
        "Z(-LOG(mv))) / 4"
    ),
    "feat_hivol_ret_std21": (
        "MEAN(IF(STD(ret, 5) > MEAN(STD(ret, 5), 21), ret, 0), 21) / (STD(ret, 21) + 1)"
    ),
    "feat_hml_ratio_ma21": (
        "MEAN((c - MIN(l, 60)) / (MAX(h, 60) - MIN(l, 60) + 1) * v / (MEAN(v, 60) + "
        "1e-12), 21)"
    ),
    "feat_ieph_ie": (
        "Z((SUM(IF(ret > STD(ret, 60), 1, 0), 60) - SUM(IF(ret < -1 * STD(ret, 60), 1, "
        "0), 60)) / (SUM(IF(ABS(ret) > STD(ret, 60), 1, 0), 60) + 1))"
    ),
    "feat_jason_o": (
        "(A - (MEAN(A, 60) + COV(A, REF(A, 1), 60) / (POWER(STD(REF(A, 1), 60), 2) + 1)"
        " * (REF(A, 1) - MEAN(A, 60)) + COV(A, DELTA(v, 1), 60) / (POWER(STD(DELTA(v, "
        "1), 60), 2) + 1) * (DELTA(v, 1) - MEAN(DELTA(v, 1), 60)))) / (STD(A, 60) + 1)"
    ),
    "feat_jason_o_ma21": (
        "MEAN((A - (MEAN(A, 60) + COV(A, REF(A, 1), 60) / (POWER(STD(REF(A, 1), 60), 2)"
        " + 1) * (REF(A, 1) - MEAN(A, 60)) + COV(A, DELTA(v, 1), 60) / "
        "(POWER(STD(DELTA(v, 1), 60), 2) + 1) * (DELTA(v, 1) - MEAN(DELTA(v, 1), 60))))"
        " / (STD(A, 60) + 1), 21)"
    ),
    "feat_lg_mix": (
        "Z(R(c / (REF(c, 20) + 1) - 1) - R(c / (REF(c, 5) + 1) - 1) - R(STD(ret, 20)))"
    ),
    "feat_liq_beta_amt": (
        "COV(ABS(ret), A / (MEAN(A, 20) + 1), 60) / (STD(A / (MEAN(A, 20) + 1), 60) + "
        "1)"
    ),
    "feat_loser_pretom": "R(-MEAN(ret, 20)) * ((MAX(h, 240) - c) / (MAX(h, 240) + 1))",
    "feat_med_mean_skew_ma21": (
        "MEAN(Z((QTL(ret, 60, 0.5) - MEAN(ret, 60)) / (STD(ret, 60) + 1)), 21)"
    ),
    "feat_mesf_sf": "R(SUM(IF(ret > 0, v, -v), 5) / (MEAN(A, 20) + 1))",
    "feat_mom_nonpretom": (
        "DELTA(c, 20) / (REF(c, 20) + 1) - DELTA(c, 6) / (REF(c, 6) + 1)"
    ),
    "feat_nhtm_nh": "(R(turn) + R(v / (MEAN(v, 20) + 1))) / 2",
    "feat_noise_skew": (
        "Z(MEAN(POWER(ret - bench_ret, 3), 60) / (POWER(STD(ret - bench_ret, 60), 3) + "
        "1))"
    ),
    "feat_noise_skew_ma21": (
        "MEAN(Z(MEAN(POWER(ret - bench_ret, 3), 60) / (POWER(STD(ret - bench_ret, 60), "
        "3) + 1)), 21)"
    ),
    "feat_patv_mean": "Z(MEAN(v / (MEAN(v, 20) + 1), 20))",
    "feat_patv_mean_ma21": "MEAN(Z(MEAN(v / (MEAN(v, 20) + 1), 20)), 21)",
    "feat_pidx_pi": "ABS(MIN2(MEAN(ret, 20), 0)) / (STD(ret, 20) + 1)",
    "feat_pkir_pk": "Z(c / (REF(c, 240) + 1) - 1) - Z(STD(ret, 60))",
    "feat_prefer_sigma": "R(STD(ret, 20) * MEAN(v, 5) / (MEAN(v, 60) + 1))",
    "feat_qtcn_tcn": "Z(DECAY((v / (MEAN(v, 20) + 1) - 1) * SIGN(ret), 20))",
    "feat_qtfm_at": "((h - l) / (REF(c, 1) + 1)) * SIGN(DELTA(c, 5))",
    "feat_ratf_rf": "R(-MEAN(turn, 20) / (STD(ret, 20) + 1))",
    "feat_rvsb_rv": "STD(R(c / (REF(c, 20) + 1) - 1), 20)",
    "feat_sm_s20_share": "SUM(IF(A > QTL(A, 60, 0.8), A, 0), 20) / (SUM(A, 20) + 1)",
    "feat_stmm_st": "TSRANK(c / (REF(c, 60) + 1) - 1, 240)",
    "feat_trend_share_ma21": (
        "MEAN(Z(MEAN(IF(ret > 0, v, 0), 20) / (MEAN(v, 20) + 1)), 21)"
    ),
    "feat_twcr_cr": "R(DELTA(c, 5) / (REF(c, 5) + 1)) * R(TSRANK(log_vol, 240))",
    "feat_va_mmd": "ABS(v / (SUM(v, 20) + 1) - A / (SUM(A, 20) + 1))",
    "feat_vol_bin_ent_proxy": "R(STD(v, 60) / (MEAN(v, 60) + 1))",
    "feat_vol_inflect": "R(DELTA(MEAN(v, 5), 5) / (MEAN(v, 20) + 1))",
    "feat_vol_valley_ma21": (
        "MEAN(0.25 * (CORR(A / (MEAN(A, 20) + 1), v / (MEAN(v, 20) + 1), 20) + "
        "TSRANK(STD(ret, 20), 250) + MEAN(IF(STD(ret, 20) > MEAN(STD(ret, 20), 60), "
        "ret, 0), 20) + (h - l) / (MEAN(A, 20) / (MEAN(v, 20) + 1) + 1)), 21)"
    ),
    "feat_yunyue_cai_ma21": (
        "MEAN(Z(R(c / (REF(c, 20) + 1) - 1) + R(v / (MEAN(v, 20) + 1))) * SIGN(c / "
        "(REF(c, 20) + 1) - 1), 21)"
    ),
    "gtja_023": (
        "SMA(IF(CLOSE>DELAY(CLOSE,1), STD(CLOSE,20), 0),20,1) / "
        "(SMA(IF(CLOSE>DELAY(CLOSE,1), STD(CLOSE,20), 0),20,1) + "
        "SMA(IF(CLOSE<=DELAY(CLOSE,1), STD(CLOSE,20), 0),20,1))*100"
    ),
}


def _worker_init(panel_npz: str, cache_size: int) -> None:
    global _G_EVAL, _G_VARS, _G_LAST_IDX, _G_T, _G_CACHE_SIZE
    vars_, dates, symbols = load_base_variables(panel_npz)
    _G_VARS = vars_
    _G_EVAL = FactorEvaluatorNP(vars_, cache_size=cache_size)
    _G_SYMBOLS = symbols
    _G_T = len(dates)
    _G_LAST_IDX = _G_T - 1
    _G_CACHE_SIZE = cache_size


def _worker_eval(name: str) -> tuple[str, Any, str | None]:
    from backend.services.engine.data_platform.quantdb_factor_v5 import V5_FIELDS

    try:
        meta = V5_FIELDS.get(name)
        formula = COLUMN_FORMULA_OVERRIDES.get(name) or str((meta or {}).get("formula") or "")
        if not formula.strip():
            return name, None, "missing formula"
        ast = compile_formula(formula)
        lb = _formula_lookback(ast)
        ev = _G_EVAL
        if lb < _LOOKBACK_INF and name not in _FULL_PANEL_COLUMNS:
            # Causal formulas only need their last ``lb + margin + 1`` rows.
            start = max(0, _G_LAST_IDX - min(lb, _G_LAST_IDX) - _SLICE_MARGIN)
            if start > 0:
                sliced = {}
                for key, arr in _G_VARS.items():
                    if (
                        isinstance(arr, np.ndarray)
                        and arr.ndim >= 1
                        and arr.shape[0] == _G_T
                    ):
                        sliced[key] = arr[start:]
                    else:
                        sliced[key] = arr
                ev = FactorEvaluatorNP(sliced, cache_size=_G_CACHE_SIZE)
                ev._z_valid_cols = _G_EVAL._z_valid_cols
        res = ev.evaluate(ast)
        if isinstance(res, np.ndarray):
            if res.ndim == 2:
                res = res[-1]
            return name, np.asarray(res, dtype=np.float64), None
        return name, np.full(len(_G_SYMBOLS), float(res), dtype=np.float64), None
    except Exception as exc:  # noqa: BLE001
        return name, None, f"{type(exc).__name__}: {exc}"


def evaluate_extra_columns(
    panel_npz: str | Path,
    *,
    columns: list[str] | None = None,
    workers: int = 8,
    cache_size: int = 16,
) -> tuple[dict[str, np.ndarray], dict[str, str], list[str]]:
    cols = columns or extra_formula_columns()
    panel_npz = str(panel_npz)
    results: dict[str, np.ndarray] = {}
    errors: dict[str, str] = {}
    if workers <= 1:
        _worker_init(panel_npz, cache_size)
        symbols = list(_G_SYMBOLS)
        for name in cols:
            _, arr, err = _worker_eval(name)
            if err or arr is None:
                errors[name] = err or "empty"
            else:
                results[name] = arr
        return results, errors, symbols
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_worker_init,
        initargs=(panel_npz, cache_size),
    ) as pool:
        futs = {pool.submit(_worker_eval, name): name for name in cols}
        done = 0
        for fut in as_completed(futs):
            name, arr, err = fut.result()
            done += 1
            if err or arr is None:
                errors[name] = err or "empty"
            else:
                results[name] = arr
            if done % 20 == 0:
                log.info("evaluated %d/%d (errors=%d)", done, len(cols), len(errors))
            last_symbols = None
    # symbols from panel
    d = np.load(panel_npz, allow_pickle=True)
    symbols = [str(x) for x in d["symbols"]]
    return results, errors, symbols


def build_factor_dictionary_snapshot(
    end_date: str,
    *,
    out_root: str | Path | None = None,
    data_root: str | Path | None = None,
    lookback: int = DEFAULT_LOOKBACK,
    workers: int = 8,
    cache_size: int = 16,
    write: bool = True,
    panel_refresh: bool = False,
) -> dict[str, Any]:
    end_date = str(end_date).replace("-", "")[:8]
    t0 = time.time()
    panel_path = load_panel(end_date, lookback=lookback, data_root=data_root, refresh=panel_refresh)
    results, errors, symbols = evaluate_extra_columns(
        panel_path, workers=workers, cache_size=cache_size
    )
    root = Path(data_root) if data_root else REPO_ROOT / "data" / "quantdb"
    l2_path = root / "6_ml_datasets" / "l1_l2_factors" / f"dt={end_date}" / "data.parquet"
    if not l2_path.is_file():
        raise FileNotFoundError(l2_path)
    l2 = pd.read_parquet(l2_path)
    l2["symbol"] = l2["symbol"].astype(str)
    fd_cols = _fd_columns()
    bcols = base_columns()
    base_part = l2[["symbol"] + [c for c in bcols if c != "symbol" and c in l2.columns]].copy()
    base_part["date"] = pd.Timestamp(end_date)
    base_part = base_part.sort_values("symbol").reset_index(drop=True)
    sym_idx = {s: i for i, s in enumerate(symbols)}
    base_syms = base_part["symbol"].astype(str).tolist()
    col_data: dict[str, Any] = {
        "symbol": base_part["symbol"].values,
        "date": pd.Timestamp(end_date),
    }
    out_len = len(base_part)
    for c in fd_cols:
        if c in ("symbol", "date"):
            continue
        if c in results:
            arr = results[c]
            idx_arr = np.array([sym_idx.get(s, -1) for s in base_syms], dtype=np.int64)
            vals = np.full(out_len, np.nan, dtype=np.float64)
            good = idx_arr >= 0
            vals[good] = arr[idx_arr[good]]
            # Official factor columns are stored as float32; match its schema
            # and avoid spurious 1e-5 ``exact`` mismatches on large magnitudes.
            col_data[c] = vals.astype(np.float32)
        elif c in base_part.columns:
            col_data[c] = base_part[c].to_numpy()
        else:
            col_data[c] = np.full(out_len, np.nan, dtype=np.float32)
    out = pd.DataFrame(col_data)[fd_cols]
    out_path = None
    if write:
        out_dir = (
            Path(out_root) / "factor_dictionary"
            if out_root
            else REPO_ROOT / "data" / "ashare_build" / "reference" / "6_ml_datasets"
            / "factor_dictionary"
        )
        target = out_dir / f"dt={end_date}" / "data.parquet"
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.parent / ".tmp-data.parquet"
        out.to_parquet(tmp, index=False)
        tmp.replace(target)
        out_path = str(target)
    return {
        "dataset": "factor_dictionary",
        "end_date": end_date,
        "rows": len(out),
        "columns": len(out.columns),
        "extra_ok": len(results),
        "extra_errors": len(errors),
        "error_sample": dict(list(errors.items())[:12]),
        "output": out_path,
        "elapsed_seconds": round(time.time() - t0, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--date", required=True)
    ap.add_argument("--data-root", default="")
    ap.add_argument("--out-root", default="")
    ap.add_argument("--lookback", type=int, default=DEFAULT_LOOKBACK)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cache-size", type=int, default=16)
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--refresh-panel", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    rep = build_factor_dictionary_snapshot(
        args.date,
        out_root=Path(args.out_root) if args.out_root else None,
        data_root=Path(args.data_root) if args.data_root else None,
        lookback=args.lookback,
        workers=args.workers,
        cache_size=args.cache_size,
        write=not args.no_write,
        panel_refresh=args.refresh_panel,
    )
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
