"""Build / validate ``6_ml_datasets/factor_dictionary`` (V5, 571 columns).

The 231 base columns are copied from the target ``l1_l2_factors`` partition;
the remaining 340 formula columns are evaluated from the V5 dictionary
``quantdb_factor_v5.V5_FIELDS`` on a wide stock panel (daily_backward prices
blended with l1_l2 cell corrections, valuation fundamentals and 000905.SH
benchmark).  Evaluation runs on float64 NumPy matrices in worker processes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from .common import (
    DEFAULT_DATA_DIR,
    atomic_write_parquet,
    data_dir,
    list_partition_dates,
    partition_path,
)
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
PANEL_CACHE_VERSION = 2
DEFAULT_OUTPUT = REPO_ROOT / "data/ashare_build/reference/6_ml_datasets"
# Storage is indexed by trading days. V5's rolling state starts at the first
# session on or after T - 1300 *calendar* days (inclusive).
HISTORY_DAYS = 1300
ACTIVE_DAYS = 90
# Inferred from the suspension boundary in the December replay. Only the
# volume rank uses this eligibility test. Keep the entire correlation history.
_A003_VOLUME_SESSIONS = 45
# These nested correlations rank historical prices and volumes separately.
_NESTED_VOLUME_RANKS = frozenset({"Alpha191_179", "feat_wq_a015"})
TECHNICAL_SOURCE = "5_technical_derived/technical_indicators"
PANEL_SOURCES = (
    "1_kline_data/daily_backward",
    "1_kline_data/daily_unadjusted",
    "1_kline_data/index_daily",
    "5_technical_derived/valuation",
    "6_ml_datasets/l1_l2_factors",
)
INTEGER_COLUMNS = {"micro_jump_count_05pct", "micro_trade_run_length"}
# Extra rows kept before a formula's computed lookback to absorb internal
# one-day shifts (PSY/BR) and rolling-kernel boundary effects.
_SLICE_MARGIN = 2
_LOOKBACK_INF = 10**9
# Truncation changes ties in ranked rolling statistics and strict comparisons
# with moving averages. Keep the full calendar window for these expressions.
_FULL_PANEL_COLUMNS = frozenset({
    "JQ110_CCI_010",
    "Alpha191_005",
    "Alpha191_035",
    "Alpha191_064",
    "Alpha95V1",
    "JQ110_boll_down",
    "a158_CORD30",
    "a158_CORD5",
    "a158_CORR10",
    "a158_CORR30",
    "a158_CORR5",
    "a158_STD10",
    "a158_STD5",
    "feat_astk_tk",
    "feat_coin_ret_ac",
    "feat_coin_ret_ac_ma21",
    "feat_d1_dazzling_vol_mod_z",
    "feat_d3_combo_cs_z",
    "feat_dstd_amt_ma21",
    "feat_jason_o_ma21",
    "feat_lead_lag_va",
    "feat_nac_diff_ma21",
    "feat_patv_std",
    "feat_rvsb_rv",
    "feat_sfag_sf",
    "feat_snr_l3",
    "feat_surge_volatility",
    "feat_vattn_tech",
    "feat_vol_valley_ma21",
    "feat_wq_a003",
    "feat_wq_a006",
    "feat_wq_a026",
    "feat_wq_a040",
    "feat_wq_a044",
    "feat_wq_a055",
    "feat_yyc_step_ma21",
    "Alpha191_036",
    "Alpha191_074",
    *_NESTED_VOLUME_RANKS,
    "feat_vol_ac1_b3",
    "feat_wq_a029",
    "feat_wq_a045",
    "f13_0221",
    "feat_chip_prt",
    "feat_wq_a050",
    "Alpha191_090",
    "feat_mk_amt_ac",
    "f13_0357",
    "a101_018",
    "feat_jason_o",
    "feat_amt_attn_diff",
    "feat_amt_lead_min10_ma21",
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
    return path.as_posix().replace("'", "''")


def _is_stock_symbol(symbol: str) -> bool:
    """Return whether ``symbol`` is an A-share stock code (not an index)."""
    text = str(symbol)
    if len(text) != 9 or text[6] != ".":
        return False
    code, market = text[:6], text[6:]
    if not code.isdigit():
        return False
    if market == ".SH":
        return code.startswith(("60", "68", "90"))
    if market == ".SZ":
        return code.startswith(("00", "20", "30"))
    if market == ".BJ":
        return code.startswith(("43", "83", "87", "88", "92"))
    return False


def _clean_min1_price(value: float) -> float:
    """Recover the decimal tick price behind a float32 minute bar."""
    if not np.isfinite(value):
        return float(value)
    return float(
        np.format_float_positional(
            np.float32(value), unique=True, trim="-"
        )
    )


def _min1_extra_daily_bars(
    con: duckdb.DuckDBPyConnection,
    root: Path,
    dates: list[str],
    bw: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate partial-session stock bars that exist only in minute data.

    A few placeholder listings have only a partial minute series (for example
    a single 09:31 bar) on a session while absent from ``daily_backward``.
    The official factor universe still ranks those symbols cross-sectionally,
    so materialise their daily OHLCV bars before building the panel.
    Full-day zero-volume suspension placeholders (240 minute bars) are not
    added: the daily feed intentionally omits those historical sessions.
    Index symbols in minute partitions are excluded by ``_is_stock_symbol``.
    """
    paths = []
    path_by_day: dict[str, str] = {}
    for day in dates:
        path = partition_path(root, "1_kline_data/min1_kline", day)
        if path.is_file():
            path_by_day[day] = path.as_posix()
            paths.append(path.as_posix())
    if not paths or bw.empty:
        return pd.DataFrame(columns=bw.columns)
    day_key = (
        pd.to_datetime(bw["time"])
        .dt.strftime("%Y%m%d")
        .to_numpy(dtype=object)
    )
    daily_pairs = set(zip(day_key, bw["symbol"].astype(str)))
    pairs = con.execute(
        """
        SELECT CAST(dt AS VARCHAR) AS dt, symbol
        FROM read_parquet(?)
        GROUP BY 1, 2
        HAVING COUNT(*) < 240
        """,
        [paths],
    ).fetchall()
    extra_keys = [
        (str(day)[:8], str(symbol))
        for day, symbol in pairs
        if (str(day)[:8], str(symbol)) not in daily_pairs
        and _is_stock_symbol(symbol)
    ]
    if not extra_keys:
        return pd.DataFrame(columns=bw.columns)
    keys = pd.DataFrame(extra_keys, columns=["dt", "symbol"])
    extra_paths = [
        path_by_day[day]
        for day in sorted(keys["dt"].unique().tolist())
        if day in path_by_day
    ]
    con.register("_min1_extra_keys", keys)
    try:
        bars = con.execute(
            """
            SELECT CAST(m.dt AS VARCHAR) AS dt, m.symbol,
                   arg_min(m.open, m.time) AS open,
                   max(m.high) AS high,
                   min(m.low) AS low,
                   arg_max(m.close, m.time) AS close,
                   sum(m.volume) AS volume,
                   sum(m.amount) AS amount
            FROM read_parquet(?) m
            JOIN _min1_extra_keys k
              ON CAST(m.dt AS VARCHAR) = k.dt AND m.symbol = k.symbol
            GROUP BY 1, 2
            """,
            [extra_paths],
        ).fetchdf()
    finally:
        con.unregister("_min1_extra_keys")
    if bars.empty:
        return pd.DataFrame(columns=bw.columns)
    bars["time"] = pd.to_datetime(bars["dt"].astype(str), format="%Y%m%d")
    for col in ("open", "high", "low", "close"):
        bars[col] = bars[col].map(_clean_min1_price)
    bars = bars.reindex(columns=bw.columns)
    for col in ("open", "high", "low", "close", "volume", "amount"):
        bars[col] = bars[col].astype(np.float64)
    return bars


def _panel_cache_path(end_date: str, lookback: int, root: Path) -> Path:
    folder = cache_dir() / "factor_panel"
    if root.resolve() != DEFAULT_DATA_DIR.resolve():
        key = hashlib.sha256(str(root.resolve()).encode()).hexdigest()[:16]
        folder = folder / key
    return folder / f"panel_{end_date}_{lookback}.npz"


def _panel_selection(panel, universe_days: int = HISTORY_DAYS):
    """Select the V5 state window before shifts, then its quoted symbols."""
    if not 0 < universe_days <= HISTORY_DAYS:
        raise ValueError(f"universe_days must be in 1..{HISTORY_DAYS}")
    dates = panel["dates"].astype(str)
    end = datetime.strptime(str(dates[-1]), "%Y%m%d")
    cutoff = (end - timedelta(days=HISTORY_DAYS)).strftime("%Y%m%d")
    start = int(dates.searchsorted(cutoff))
    close = panel["W_close"][start:]
    active = (end - timedelta(days=universe_days)).strftime("%Y%m%d")
    keep = np.isfinite(close[dates[start:] >= active]).any(axis=0)
    return start, keep, close[:, keep]


def _missing_inputs(root: Path, end_date: str) -> list[str]:
    return [
        rel for rel in PANEL_SOURCES
        if not partition_path(root, rel, end_date).is_file()
    ]


def _check_inputs(root: Path, end_date: str) -> None:
    missing = _missing_inputs(root, end_date)
    if missing:
        raise FileNotFoundError(f"{end_date} missing partitions: {', '.join(missing)}")


def _technical_history(root: Path, dates: list[str]) -> tuple[list[str], str]:
    """Independent historical closes only. Local technicals reuse daily_backward."""
    paths = []
    signature = hashlib.sha256()
    for date in dates:
        path = partition_path(root, TECHNICAL_SOURCE, date)
        if not path.is_file():
            continue
        provenance = path.with_name("provenance.json")
        if provenance.is_file():
            meta = json.loads(provenance.read_text(encoding="utf-8-sig"))
            if meta.get("source") == "self_built_ashare_daily":
                continue
        paths.append(path.as_posix())
        signature.update(f"{date}:{path.stat().st_mtime_ns};".encode())
    return paths, signature.hexdigest()


def _align_adjusted_prices(prices, historical_close: pd.DataFrame) -> None:
    """Preserve adjustment steps and exact closes without adding missing quotes."""
    for symbol, anchor in historical_close.items():
        close = prices["close"][symbol]
        valid = np.isfinite(close) & (close > 0) & np.isfinite(anchor) & (anchor > 0)
        scale = anchor[valid] / close[valid]
        for key in ("open", "high", "low"):
            prices[key].loc[valid, symbol] = prices[key].loc[valid, symbol] * scale
        prices["close"].loc[valid, symbol] = anchor[valid]


def _rank_open(
    opening: pd.Series, close: pd.Series, raw: pd.DataFrame, repaired: list[str]
) -> np.ndarray:
    """Avoid a second scaling of repaired quotes in the open/close rank."""
    result = opening.copy()
    quotes = raw.reindex(repaired)
    direct = quotes["open"] * (close.reindex(repaired) / quotes["close"])
    valid = (
        np.isfinite(direct) & (quotes["close"] > 0)
        & np.isfinite(opening.reindex(repaired))
    )
    result.update(direct[valid])
    return result.to_numpy(dtype=np.float64)


def load_panel(
    end_date: str,
    *,
    lookback: int = DEFAULT_LOOKBACK,
    data_root: str | Path | None = None,
    refresh: bool = False,
) -> Path:
    """Build/load a wide cache panel for ``end_date`` and return its npz path."""
    end_date = str(end_date).replace("-", "")[:8]
    datetime.strptime(end_date, "%Y%m%d")
    if lookback < 1:
        raise ValueError("lookback must be positive")
    root = Path(data_root) if data_root else data_dir()
    _check_inputs(root, end_date)
    # Use both date sets so that a missing adjusted day cannot silently
    # shorten rolling windows. Only use completed, as-of partitions.
    sessions = {
        date
        for rel in PANEL_SOURCES[:2]
        for date in list_partition_dates(root, rel)
        if date <= end_date and partition_path(root, rel, date).is_file()
    }
    dates = sorted(sessions)[-lookback:]
    technical_paths, technical_key = _technical_history(root, dates)
    cache = _panel_cache_path(end_date, lookback, root)
    latest = max(
        partition_path(root, rel, date).stat().st_mtime_ns
        for date in dates
        for rel in PANEL_SOURCES
    )
    min1_latest = max(
        (
            path.stat().st_mtime_ns
            for date in dates
            if (
                path := partition_path(
                    root, "1_kline_data/min1_kline", date
                )
            ).is_file()
        ),
        default=0,
    )
    latest = max(latest, min1_latest)
    if not refresh and cache.is_file() and cache.stat().st_mtime_ns >= latest:
        with np.load(cache) as panel:
            if (
                np.array_equal(panel["dates"], dates)
                and "rank_open" in panel
                and "technical_key" in panel
                and panel["technical_key"].item() == technical_key
                and "panel_cache_version" in panel
                and panel["panel_cache_version"].item() == PANEL_CACHE_VERSION
            ):
                return cache
    cache.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    try:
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
        extra_bw = _min1_extra_daily_bars(con, root, dates, bw)
        if not extra_bw.empty:
            log.info("panel min1-only stock daily rows=%d", len(extra_bw))
            bw = pd.concat([bw, extra_bw], ignore_index=True)
        bw = bw.sort_values(["symbol", "time"])
        symbols_set = set(bw["symbol"].astype(str))
        idx = pd.to_datetime(
            [f"{d[:4]}-{d[4:6]}-{d[6:]}" for d in dates]
        )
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
        repaired = []
        if non_l2:
            c_arr = W["close"][non_l2].to_numpy(dtype=np.float64, copy=False)
            u_arr = rawc[non_l2].to_numpy(dtype=np.float64, copy=False)
            ratios = c_arr / u_arr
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
                    repaired.append(col)
            if repaired:
                log.info(
                    "panel repaired cumulative adjustment level for %d non-l2 symbols",
                    len(repaired),
                )
        # Repair one-day cumulative-factor glitches in the l2-covered price
        # series (e.g. 000615.SZ on 20251229).  The backward adjustment
        # factor must be piecewise-monotone between corporate actions; a
        # transient one-day spike/dip relative to both neighbouring finite
        # ratios is a data glitch.  Clamp the ratio into the neighbour
        # interval so event-day factor steps are preserved.
        # Non-l2 symbols (e.g. historical delisted names) must keep the raw
        # daily_backward series: the official new 1300-day universe ranks
        # them with unclamped values, and clamping them flips near-tie ranks
        # in nested rolling formulas such as feat_wq_a029.
        ratio = W["close"] / rawc
        r_arr = ratio.to_numpy(dtype=np.float64)
        prev_r = ratio.shift(1).ffill().to_numpy(dtype=np.float64)
        next_r = ratio.shift(-1).bfill().to_numpy(dtype=np.float64)
        lo_r = np.minimum(prev_r, next_r)
        hi_r = np.maximum(prev_r, next_r)
        l2_col_mask = np.array([c in l2_sym_set for c in cols], dtype=bool)
        bad_ratio = (
            np.isfinite(r_arr)
            & (r_arr > 0)
            & np.isfinite(lo_r)
            & np.isfinite(hi_r)
            & ((r_arr > hi_r * (1.0 + 1e-4)) | (r_arr < lo_r * (1.0 - 1e-4)))
            & l2_col_mask[None, :]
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
                "panel repaired %d transient adjustment-factor cells (l2 universe)",
                repaired_cells,
            )
        # The peak correction is a fallback. A single scale may span multiple
        # corporate actions. Use per-session closes wherever available before
        # computing VWAP, leaving subsequent local sessions on the repaired scale.
        if repaired and technical_paths:
            history = con.execute(
                "SELECT time, symbol, close FROM read_parquet(?) "
                "WHERE symbol IN (SELECT unnest(?))",
                [technical_paths, repaired],
            ).fetchdf()
            anchors = history.pivot(index="time", columns="symbol", values="close")
            _align_adjusted_prices(W, anchors.reindex(index=idx))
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
        arrays["rank_open"] = W["open"].iloc[-1].to_numpy(dtype=np.float64)
        if repaired:
            quotes = pd.read_parquet(
                partition_path(root, PANEL_SOURCES[1], end_date),
                columns=["symbol", "open", "close"],
            ).set_index("symbol")
            arrays["rank_open"] = _rank_open(
                W["open"].iloc[-1], W["close"].iloc[-1], quotes, repaired
            )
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
        arrays["technical_key"] = np.array(technical_key)
        arrays["panel_cache_version"] = np.array(PANEL_CACHE_VERSION)
        arrays["symbols"] = np.array(list(cols))
        tmp = cache.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **arrays)
        tmp.replace(cache)
        log.info("panel cache saved %s (%.1fs)", cache, time.time() - t0)
    finally:
        con.close()
    return cache


def load_base_variables(
    panel_npz: str | Path, *, universe_days: int = HISTORY_DAYS
) -> tuple[dict[str, np.ndarray], list[str], list[str]]:
    d = np.load(panel_npz, allow_pickle=True)
    start, keep, c = _panel_selection(d, universe_days)
    dates = d["dates"][start:].astype(str).tolist()
    symbols = d["symbols"][keep].astype(str).tolist()

    def M(k: str) -> np.ndarray:
        return np.asarray(d[k][start:, keep], dtype=np.float64)

    o, h, low = M("W_open"), M("W_high"), M("W_low")
    v, amt, vwap = M("W_volume"), M("W_amount"), M("W_vwap")
    # Legacy panel caches stored vwap=0 on zero-volume days; treat as undefined.
    vwap = np.where(v > 0, vwap, np.nan).astype(np.float64)
    V = {k: M("V_" + k) for k in VALUATION_FIELDS}
    dc = obs_shift(c, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret = (c / dc - 1.0).astype(np.float64)
        # Official factor engine defines log_vol = LOG(volume); zero-volume days are missing.
        log_vol = np.where(v > 0, np.log(np.where(v > 0, v, np.nan)), np.nan).astype(np.float64)
    b_close = np.asarray(d["B_000905.SH_close"][start:], dtype=np.float64)
    b_open = np.asarray(d["B_000905.SH_open"][start:], dtype=np.float64)
    rank_open = d["rank_open"][keep] if "rank_open" in d else o[-1]
    d.close()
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
        "o": o, "h": h, "l": low, "c": c, "v": v,
        "open": o, "high": h, "low": low, "close": c, "volume": v,
        "amount": amt, "A": A, "vwap": vwap,
        "ret": ret, "returns": ret, "dc": dc, "log_vol": log_vol,
        "turn": turn, "mv": V["total_mv"], "np_ttm": V["net_profit_ttm"],
        "pb": V["pb"], "roe": roe, "pe_ttm": V["pe_ttm"],
        "bench_ret": b_ret, "bench_c": b_c, "bench_o": b_o,
        "adv20": adv20,
        "rank_open": rank_open[None, :],
    }
    return variables, dates, symbols


def _fd_columns() -> list[str]:
    return list(load_legacy_schemas()["factor_dictionary"]["columns"])


def _l2_columns() -> set[str]:
    # A partial, newer L2 partition must not change formula classification.
    path = REPO_ROOT / "config/features/ashare_l1_l2_factor_spec_v1.json"
    spec = json.loads(path.read_text(encoding="utf-8"))
    return set(spec["l1_columns"]) | {c["name"] for c in spec["l2_columns"]}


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
    # Use the dictionary MEAN kernel here. The shared adv20 approximation
    # can change a decay rank and consequently the whole cross-section.
    "Alpha101_039": (
        "-R(DELTA(c, 7) * (1 - R(DECAY(v / MEAN(A, 20), 9)))) "
        "* (1 + R(MEAN(ret, 250)))"
    ),
    "Alpha191_185": "R(-POWER(1 - rank_open / c, 2))",
    "JQ110_DAVOL_10": "Mean($volume,10)/(Mean($volume,120)+1)",
    "JQ110_DAVOL_20": "Mean($volume,20)/(Mean($volume,120)+1)",
    "JQ110_VOL_005": "Mean($volume,5)/(Mean($volume,250)+1)",
    "JQ110_VOL_020": "Mean($volume,20)/(Mean($volume,250)+1)",
    "JQ110_VOL_060": "Mean($volume,60)/(Mean($volume,250)+1)",
    "JQ110_VOL_120": "Mean($volume,120)/(Mean($volume,250)+1)",
    "a158_VSUMN5": (
        "Sum(Greater(Ref($volume, 1)-$volume, 0), "
        "5)/(Sum(Abs($volume-Ref($volume, 1)), 5)+1)"
    ),
    "a158_VSUMP10": (
        "Sum(Greater($volume-Ref($volume, 1), 0), "
        "10)/(Sum(Abs($volume-Ref($volume, 1)), 10)+1)"
    ),
    "a158_VSUMP60": (
        "Sum(Greater($volume-Ref($volume, 1), 0), "
        "60)/(Sum(Abs($volume-Ref($volume, 1)), 60)+1)"
    ),
    "f13_0340": (
        "SUM(IF(DELTA(c * v, 1) > 0, DELTA(c * v, 1), 0), 12) / "
        "(SUM(IF(DELTA(c * v, 1) < 0, -1 * DELTA(c * v, 1), 0), 12) + "
        "SUM(IF(DELTA(c * v, 1) > 0, DELTA(c * v, 1), 0), 12) + 1)"
    ),
    "f13_0359": (
        "(EMA_SPAN(SUM(SIGN(ret) * v, 60), 12) - EMA_SPAN(SUM(SIGN(ret) * v, "
        "60), 26)) / (STD(SUM(SIGN(ret) * v, 60), 60) + 1)"
    ),
    "f13_0554": (
        "EMA_SPAN((v * (c - dc) - MEAN(v * (c - dc), 20)) / (STD(v * (c - "
        "dc), 20) + 1), 20)"
    ),
    "feat_afsa_af": "R(DECAY(ret * (v / (MEAN(v, 20) + 1)), 10))",
    "feat_agf_pxconf": "CORR(ret, v / (MEAN(v, 20) + 1), 20)",
    "feat_chip_prt": "SUM(IF(c > MEAN(c, 60), v, 0), 60) / (SUM(v, 60) + 1)",
    "feat_cum_vol_std": "STD(SUM(v, 5), 20) / (MEAN(v, 20) * 5 + 1)",
    "feat_cutvol_rtn_mean": "SUM(v * ret, 60) / (SUM(v, 60) + 1)",
    "feat_cutvol_rtn_mean_std21": "STD(SUM(v * ret, 60) / (SUM(v, 60) + 1), 21)",
    "feat_cutvol_time_var_ma21": "MEAN(STD(v / (SUM(v, 20) + 1), 60), 21)",
    "feat_d1_dazzling_vol_mod_z": (
        "Z(STD(ret, 5) * (MAX(v, 20) / (MEAN(v, 20) + 1)))"
    ),
    "feat_fear_vol": (
        "Z((SUM(IF(ret < 0, v, 0), 20) / (SUM(v, 20) + 1)) * STD(ret, 20))"
    ),
    "feat_ifde_load": "Z(ret - (COV(ret, v, 20) / (COV(v, v, 20) + 1)) * v)",
    "feat_mk_amt_ac": (
        "Z(CORR(v / (MEAN(v, 20) + 1), REF(v / (MEAN(v, 20) + 1), 1), 60))"
    ),
    "feat_patv_kurt": (
        "Z(QTL(v / (MEAN(v, 20) + 1), 60, 0.95) - QTL(v / (MEAN(v, 20) + 1), "
        "60, 0.05))"
    ),
    "feat_patv_std": "Z(STD(v / (MEAN(v, 20) + 1), 20))",
    "feat_plv_valley_n": "MIN(v, 20) / (MEAN(v, 20) + 1)",
    "feat_plv_valley_n_ma21": "MEAN(MIN(v, 20) / (MEAN(v, 20) + 1), 21)",
    "feat_pnst_pn": (
        "WINSOR_Z(MEAN(ret, 20), 0.01) - WINSOR_Z(LOG(mv + 1), 0.01) - "
        "WINSOR_Z(turn, 0.01)"
    ),
    "feat_prefer_sigma_ma21": (
        "MEAN(R(STD(ret, 20) * MEAN(v, 5) / (MEAN(v, 60) + 1)), 21)"
    ),
    "feat_rev_vol_neg_ma21": (
        "MEAN(Z(-1 * MEAN(MIN2(ret, 0) * (v / (MEAN(v, 20) + 1)), 5)), 21)"
    ),
    "feat_rev_vol_pos_ma21": (
        "MEAN(Z(-1 * MEAN(MAX2(ret, 0) * (v / (MEAN(v, 20) + 1)), 5)), 21)"
    ),
    "feat_tpol_ol": "SUM(SIGN(c - o) * v, 20) / (SUM(v, 20) + 1)",
    "feat_tsnt_ts": "Z(IF(turn < MEAN(turn, 20), v / (MEAN(v, 20) + 1), 0))",
    "feat_va_mmd_ma21": "MEAN(ABS(v / (SUM(v, 20) + 1) - A / (SUM(A, 20) + 1)), 21)",
    "feat_vattn_tech": "Z(-CORR(c, log_vol, 20) * MIN2(v / (MEAN(v, 20) + 1), 5))",
    "feat_vol_inflect_ma21": "MEAN(R(DELTA(MEAN(v, 5), 5) / (MEAN(v, 20) + 1)), 21)",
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
    "f13_0123": "np_ttm / (mv + 1) - REF(np_ttm / (mv + 1), 60)",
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
        "(STD(bench_ret, 20) * STD(bench_ret, 20) + 1)) * "
        "(bench_ret - MEAN(bench_ret, 20))), 2), 20))"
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
        "1), 21)"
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


def _worker_init(panel_npz: str, cache_size: int, universe_days: int) -> None:
    global _G_EVAL, _G_VARS, _G_LAST_IDX, _G_T, _G_CACHE_SIZE, _G_SYMBOLS
    global _G_UNIVERSE_DAYS
    vars_, dates, symbols = load_base_variables(panel_npz, universe_days=universe_days)
    _G_VARS = vars_
    _G_UNIVERSE_DAYS = universe_days
    # ``load_base_variables`` has already restricted the panel to the
    # configured universe window (1,300 calendar days by default).  The new
    # official snapshots keep every such symbol in cross-sectional ranks; do
    # not apply the legacy 90-day activity mask on top of the universe.
    active = np.ones(len(symbols), dtype=bool)
    _G_EVAL = FactorEvaluatorNP(
        vars_,
        cache_size=cache_size,
        factor_dictionary=True,
        full_history=True,
        universe_mask=active[None, :],
    )
    _G_SYMBOLS = symbols
    _G_T = len(dates)
    _G_LAST_IDX = _G_T - 1
    _G_CACHE_SIZE = cache_size


def _nested_rank_evaluator(variables, active, symbols, cache_size):
    """Use the same price and volume pools for evaluation and rank diagnostics."""
    from backend.shared.stock_utils import StockCodeUtil

    # Historical volume of inactive SH/SZ listings participates in ranks.
    # Keep their prices out of the inner rank and preserve the active BJ pool.
    sh_sz = np.array([StockCodeUtil.exchange(s) in {"SH", "SZ"} for s in symbols])
    volume_mask = active | sh_sz
    inputs = variables.copy()
    for key, alias in (("h", "high"), ("l", "low"), ("v", "volume")):
        mask = volume_mask if key == "v" else active
        inputs[key] = inputs[alias] = np.where(mask, inputs[key], np.nan)
    return FactorEvaluatorNP(
        inputs,
        cache_size=cache_size,
        factor_dictionary=True,
        full_history=True,
        universe_mask=volume_mask,
    )


def _worker_eval(name: str) -> tuple[str, Any, str | None]:
    from backend.services.engine.data_platform.quantdb_factor_v5 import V5_FIELDS

    try:
        meta = V5_FIELDS.get(name)
        formula = COLUMN_FORMULA_OVERRIDES.get(name) or str(
            (meta or {}).get("formula") or ""
        )
        if not formula.strip():
            return name, None, "missing formula"
        ast = compile_formula(formula)
        lb = _formula_lookback(ast)
        ev = _G_EVAL
        if (
            name == "feat_wq_a003"
            and globals().get("_G_UNIVERSE_DAYS", ACTIVE_DAYS) != HISTORY_DAYS
        ):
            inputs = _G_VARS.copy()
            quoted = np.isfinite(inputs["c"][-_A003_VOLUME_SESSIONS:]).any(axis=0)
            inputs["v"] = inputs["volume"] = np.where(quoted, inputs["v"], np.nan)
            ev = FactorEvaluatorNP(
                inputs,
                cache_size=_G_CACHE_SIZE,
                factor_dictionary=True,
                full_history=True,
                universe_mask=_G_EVAL.universe_mask,
            )
        elif name in {"feat_surge_volatility", "feat_wq_a044"}:
            # Keep the full axis for the final Z-score, but mask inactive
            # volumes before IF. Otherwise stale variance survives even after
            # 20 zero returns. a044 uses the historical volume ranks directly.
            inputs = _G_VARS
            if name == "feat_surge_volatility":
                inputs = _G_VARS.copy()
                inputs["v"] = inputs["volume"] = np.where(
                    _G_EVAL.universe_mask, _G_VARS["v"], np.nan
                )
            ev = FactorEvaluatorNP(
                inputs, cache_size=_G_CACHE_SIZE, factor_dictionary=True,
                full_history=True,
            )
        elif name in _NESTED_VOLUME_RANKS:
            ev = _nested_rank_evaluator(
                _G_VARS, _G_EVAL.universe_mask, _G_SYMBOLS, _G_CACHE_SIZE
            )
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
                ev = FactorEvaluatorNP(
                    sliced, cache_size=_G_CACHE_SIZE, factor_dictionary=True
                )
        res = ev.evaluate(ast)
        if isinstance(res, np.ndarray):
            if res.ndim == 2:
                res = res[-1]
            if name == "Alpha191_159":
                # A window with no low below the previous close has a zero
                # denominator. V5 leaves the result missing in that case.
                res = np.where(np.isinf(res), np.nan, res)
            return name, np.asarray(res, dtype=np.float64), None
        return name, np.full(len(_G_SYMBOLS), float(res), dtype=np.float64), None
    except Exception as exc:  # noqa: BLE001
        return name, None, f"{type(exc).__name__}: {exc}"


def evaluate_extra_columns(
    panel_npz: str | Path,
    *,
    columns: list[str] | None = None,
    universe_days: int = HISTORY_DAYS,
    workers: int = 8,
    cache_size: int = 16,
) -> tuple[dict[str, np.ndarray], dict[str, str], list[str]]:
    cols = columns or extra_formula_columns()
    panel_npz = str(panel_npz)
    results: dict[str, np.ndarray] = {}
    errors: dict[str, str] = {}
    if workers <= 1:
        _worker_init(panel_npz, cache_size, universe_days)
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
        initargs=(panel_npz, cache_size, universe_days),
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
    with np.load(panel_npz, allow_pickle=True) as panel:
        _, keep, _ = _panel_selection(panel, universe_days)
        symbols = panel["symbols"][keep].astype(str).tolist()
    return results, errors, symbols


def build_factor_dictionary_snapshot(
    end_date: str,
    *,
    out_root: str | Path | None = None,
    data_root: str | Path | None = None,
    lookback: int = DEFAULT_LOOKBACK,
    universe_days: int = HISTORY_DAYS,
    workers: int = 8,
    cache_size: int = 16,
    write: bool = True,
    panel_refresh: bool = False,
) -> dict[str, Any]:
    end_date = datetime.strptime(str(end_date).replace("-", ""), "%Y%m%d").strftime(
        "%Y%m%d"
    )
    t0 = time.time()
    root = Path(data_root) if data_root else data_dir()
    target = partition_path(
        Path(out_root or DEFAULT_OUTPUT), "factor_dictionary", end_date
    )
    if (
        write
        and target.is_file()
        and target.resolve()
        in {
            partition_path(folder, SCHEMA_KEY, end_date).resolve()
            for folder in (root, DEFAULT_DATA_DIR)
        }
    ):
        if (
            pd.read_parquet(target, columns=[]).attrs.get("source")
            != "self_built_ashare_daily"
        ):
            raise FileExistsError(f"refusing to overwrite unmarked partition: {target}")
    _check_inputs(root, end_date)
    l2_path = partition_path(root, PANEL_SOURCES[-1], end_date)
    base = pd.read_parquet(l2_path, columns=base_columns())
    if base.empty or base["symbol"].isna().any() or base["symbol"].duplicated().any():
        raise ValueError(f"empty or invalid L2 symbol set: {l2_path}")
    if not pd.to_datetime(base["date"]).eq(pd.Timestamp(end_date)).all():
        raise ValueError(f"wrong L2 date: {l2_path}")
    base = base.sort_values("symbol").reset_index(drop=True)
    base["date"] = base["date"].astype("datetime64[us]")
    for col in INTEGER_COLUMNS:
        base[col] = base[col].astype("Int64")
    panel_path = load_panel(
        end_date, lookback=lookback, data_root=root, refresh=panel_refresh
    )
    with np.load(panel_path) as panel:
        for key in ("B_000905.SH_open", "B_000905.SH_close"):
            if not np.isfinite(panel[key][-1]):
                raise ValueError(f"{end_date} missing benchmark {key}")
    results, errors, symbols = evaluate_extra_columns(
        panel_path, workers=workers, cache_size=cache_size, universe_days=universe_days
    )
    missing = set(extra_formula_columns()) - results.keys()
    if errors or missing:
        raise RuntimeError(f"factor evaluation failed: {errors or sorted(missing)}")
    positions = pd.Index(symbols).get_indexer(base["symbol"])
    if (positions < 0).any():
        raise ValueError(f"{end_date} L2 symbols missing from panel")
    formulas = pd.DataFrame(
        {name: values[positions].astype(np.float32) for name, values in results.items()}
    )
    empty = formulas.columns[formulas.isna().all()].tolist()
    if empty:
        raise ValueError(f"{end_date} all-null formula columns: {empty}")
    if np.isinf(formulas.to_numpy()).any():
        raise ValueError(f"{end_date} infinite formula values")
    out = pd.concat([base, formulas], axis=1)[_fd_columns()]
    out.attrs["source"] = "self_built_ashare_daily"
    out.attrs["history_calendar_days"] = HISTORY_DAYS
    out.attrs["active_calendar_days"] = ACTIVE_DAYS
    out.attrs["universe_calendar_days"] = universe_days
    out.attrs["lookback"] = lookback
    if write:
        atomic_write_parquet(out, target)
    return {
        "dataset": "factor_dictionary",
        "end_date": end_date,
        "rows": len(out),
        "columns": len(out.columns),
        "extra_ok": len(results),
        "extra_errors": len(errors),
        "error_sample": dict(list(errors.items())[:12]),
        "universe_size": len(symbols),
        "history_calendar_days": HISTORY_DAYS,
        "output": str(target) if write else None,
        "elapsed_seconds": round(time.time() - t0, 1),
    }


def update_missing_snapshots(
    since: str,
    *,
    data_root: Path,
    out_root: Path,
    **options: Any,
) -> dict:
    """Fill ready sessions in order without overwriting any existing snapshot."""
    since = datetime.strptime(since.replace("-", ""), "%Y%m%d").strftime("%Y%m%d")
    report = {"built": [], "existing": [], "pending": {}}
    for date in list_partition_dates(data_root, "1_kline_data/daily_unadjusted"):
        if date < since:
            continue
        if partition_path(out_root, "factor_dictionary", date).is_file():
            report["existing"].append(date)
            continue
        missing = _missing_inputs(data_root, date)
        if missing:
            report["pending"][date] = missing
            continue
        report["built"].append(
            build_factor_dictionary_snapshot(
                date, data_root=data_root, out_root=out_root, **options
            )
        )
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    dates = ap.add_mutually_exclusive_group(required=True)
    dates.add_argument("--date", help="build a single trading day")
    dates.add_argument("--since", help="fill missing snapshots from YYYYMMDD inclusive")
    ap.add_argument("--data-root", default="")
    ap.add_argument("--out-root", default="")
    ap.add_argument("--lookback", type=int, default=DEFAULT_LOOKBACK)
    ap.add_argument(
        "--universe-days", type=int, default=HISTORY_DAYS,
        help="calendar days for symbol eligibility (90 for legacy snapshots)",
    )
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cache-size", type=int, default=16)
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--refresh-panel", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    build = update_missing_snapshots if args.since else build_factor_dictionary_snapshot
    rep = build(
        args.since or args.date,
        out_root=Path(args.out_root) if args.out_root else DEFAULT_OUTPUT,
        data_root=Path(args.data_root) if args.data_root else data_dir(),
        lookback=args.lookback,
        universe_days=args.universe_days,
        workers=args.workers,
        cache_size=args.cache_size,
        write=not args.no_write,
        panel_refresh=args.refresh_panel,
    )
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 2 if rep.get("pending") else 0


if __name__ == "__main__":
    raise SystemExit(main())
