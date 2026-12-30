"""Build / validate ``6_ml_datasets/etf_factors`` (288 columns) from ETF panels.

Data source: official ``4_bond_etf/etf_kline`` partitions (OHLCV base) combined
with self-built ``3_financial_data/etf_adjust_factors`` per-symbol adj_factor
(adjusted OHLC = raw OHLC * adj_factor, same convention as official snapshot),
plus benchmark indices for market/beta factors.
"""

from __future__ import annotations

import argparse
import hashlib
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
    _mp,
    _pd_rolling,
    _sliding_op,
    _win,
    obs_shift,
)
from .fin_schema import REPO_ROOT, cache_dir, load_legacy_schemas

log = logging.getLogger("ashare_daily.etf_factors")
# Zero selects every ETF bar through the requested session. Even a two-day
# correlation retains pandas' prior rolling state, which breaks ties in a045.
DEFAULT_LOOKBACK = 0
DIRECT_SESSIONS = 320
BENCHMARKS = ("000300.SH", "000905.SH")


def _dq(path: Path) -> str:
    return path.as_posix().replace("'", "''")


def etf_columns() -> list[str]:
    return list(load_legacy_schemas()["etf_factors"]["columns"])


def _panel_cache_path(
    end_date: str, lookback: int, root: Path, adj_root: Path
) -> Path:
    source = f"{root.resolve()}\n{adj_root.resolve()}"
    key = hashlib.sha256(source.encode()).hexdigest()[:16]
    return cache_dir() / "etf_panel" / key / f"etf_panel_{end_date}_{lookback}.npz"


def _default_adj_root(data_root: Path | None) -> Path:
    base = data_root if data_root else REPO_ROOT / "data" / "quantdb"
    official = base / "3_financial_data" / "etf_adjust_factors"
    if data_root is not None or (official.is_dir() and any(official.glob("*.parquet"))):
        return official
    own = REPO_ROOT / "data" / "ashare_build" / "reference" / "3_financial_data" / "etf_adjust_factors"
    if own.is_dir() and any(own.glob("*.parquet")):
        return own
    return official


def _load_adj_matrix(
    con: duckdb.DuckDBPyConnection,
    adj_root: Path,
    idx: pd.DatetimeIndex,
    cols: pd.Index,
    required_today: set[str],
) -> np.ndarray:
    if not adj_root.is_dir():
        raise FileNotFoundError(f"missing ETF adjustment factors: {adj_root}")
    adj = con.execute(
        "SELECT Symbol AS symbol, time, adj_factor FROM read_parquet(?) "
        "WHERE time <= ?",
        [str(adj_root / "*.parquet"), idx[-1].to_pydatetime()],
    ).fetchdf()
    if adj.empty or adj["time"].max() < idx[-1]:
        raise ValueError(f"ETF adjustment factors missing on {idx[-1]:%Y%m%d}")
    if not (np.isfinite(adj["adj_factor"]) & (adj["adj_factor"] > 0)).all():
        raise ValueError(f"invalid ETF adjustment factors in {adj_root}")
    adj["symbol"] = adj["symbol"].astype(str)
    # A first listing may have no adjustment record yet. An established ETF
    # cannot silently carry yesterday's factor across a missed ex-date.
    missing = required_today - set(adj.loc[adj["time"] == idx[-1], "symbol"])
    if missing:
        raise ValueError(
            f"missing {idx[-1]:%Y%m%d} adjustment for {len(missing)} ETFs: "
            f"{sorted(missing)[:5]}"
        )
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
    if lookback < 0:
        raise ValueError("lookback must be >= 0")
    root = Path(data_root) if data_root else REPO_ROOT / "data" / "quantdb"
    adj_dir = Path(adj_root) if adj_root else _default_adj_root(Path(data_root) if data_root else None)
    cache = _panel_cache_path(end_date, lookback, root, adj_dir)
    for rel in ("4_bond_etf/etf_kline", "1_kline_data/index_daily"):
        path = root / rel / f"dt={end_date}" / "data.parquet"
        if not path.is_file():
            raise FileNotFoundError(path)
    if cache.is_file() and not refresh:
        return cache
    cache.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    try:
        kdir = root / "4_bond_etf" / "etf_kline"
        all_dates = sorted(
            p.name[3:]
            for p in kdir.glob("dt=*")
            if p.name[3:].isdigit() and p.name[3:] <= end_date
        )
        dates = all_dates[-lookback:] if lookback else all_dates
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
        active = set(df.loc[df["time"] == idx[-1], "symbol"])
        prior = set(df.loc[df["time"] < idx[-1], "symbol"])
        adj = _load_adj_matrix(con, adj_dir, idx, cols, active & prior)
        arrays: dict[str, Any] = {}
        for col in ["open", "high", "low", "close", "volume", "amount"]:
            piv = df.pivot(index="time", columns="symbol", values=col).reindex(
                index=idx, columns=cols
            )
            raw_arr = piv.to_numpy(dtype=np.float64)
            arr = raw_arr
            if col in ("open", "high", "low", "close"):
                arrays[f"W_raw_{col}"] = raw_arr
                arr = raw_arr * adj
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
            if not np.isfinite(sub["close"].iloc[-1]):
                raise ValueError(f"{end_date} missing benchmark close: {bench}")
            for col in ["open", "close"]:
                arrays[f"B_{bench}_{col}"] = sub[col].to_numpy(dtype=np.float64)
        arrays["dates"] = np.array(dates)
        arrays["symbols"] = np.array(list(cols))
        target = pd.read_parquet(
            kdir / f"dt={end_date}" / "data.parquet", columns=["symbol"]
        )
        if target.empty or target["symbol"].isna().any() or target["symbol"].duplicated().any():
            raise ValueError(f"{end_date} empty or invalid ETF universe")
        if set(target["symbol"]) != set(cols[np.isfinite(arrays["W_close"][-1])]):
            raise ValueError(f"{end_date} ETF closes do not match the target universe")
        arrays["target_symbols"] = np.array(sorted(set(target["symbol"].astype(str))))
        tmp = cache.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **arrays)
        tmp.replace(cache)
        log.info("etf panel cache saved %s (%.1fs)", cache, time.time() - t0)
    finally:
        con.close()
    return cache


def _roll_mean(x: np.ndarray, w: int) -> np.ndarray:
    return _pd_rolling(x, w, "mean", min_periods=max(1, w // 2))


def _obs_ewm(x: np.ndarray, alpha: float) -> np.ndarray:
    return pd.DataFrame(x).ewm(alpha=alpha, adjust=False).mean().to_numpy()


def _roll_sum(x: np.ndarray, w: int) -> np.ndarray:
    return _cumsum_rolling(x, w, "sum", min_periods=max(1, w // 2))


def _roll_std(x: np.ndarray, w: int) -> np.ndarray:
    return _cumsum_rolling(x, w, "std", min_periods=max(2, w // 2), ddof=1)


def _roll_corr(x: np.ndarray, y: np.ndarray, w: int) -> np.ndarray:
    return pd.DataFrame(x).rolling(w, max(2, w // 2)).corr(pd.DataFrame(y)).to_numpy()


def _roll_max(x: np.ndarray, w: int, min_periods: int | None = None) -> np.ndarray:
    mp = max(1, w // 2) if min_periods is None else min_periods
    return _pd_rolling(x, w, "max", min_periods=mp)


def _roll_min(x: np.ndarray, w: int, min_periods: int | None = None) -> np.ndarray:
    mp = max(1, w // 2) if min_periods is None else min_periods
    return _pd_rolling(x, w, "min", min_periods=mp)


def _var_mean(x: np.ndarray, w: int) -> np.ndarray:
    return _cumsum_rolling(x, w, "mean", min_periods=max(1, w // 2 + 1))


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
    d = np.load(panel_npz, allow_pickle=False)
    dates = [str(x) for x in d["dates"]]
    symbols = [str(x) for x in d["symbols"]]
    targets = [str(x) for x in d["target_symbols"]]

    def M(k: str) -> np.ndarray:
        return np.asarray(d[k], dtype=np.float64)

    o, h, l, c = M("W_open"), M("W_high"), M("W_low"), M("W_close")  # noqa: E741
    v, amt = M("W_volume"), M("W_amount")
    adj = M("W_adj") if "W_adj" in d.files else np.ones_like(c)
    dc = obs_shift(c, 1)
    ret = c / dc - 1.0
    log_vol = np.where(v > 0, np.log(np.where(v > 0, v, np.nan)), np.nan)
    vwap = (amt * 10000.0 / np.where(v > 0, v, np.nan)) * adj
    A = amt.astype(np.float64)
    rank_open = o[-1].astype(np.float64)
    ma5 = _var_mean(c, 5)
    ma10 = _var_mean(c, 10)
    ma20 = _var_mean(c, 20)
    ma60 = _var_mean(c, 60)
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

    b_c = b2(M("B_000905.SH_close"))
    b_o = b2(M("B_000905.SH_open"))
    b_ret = b_c / obs_shift(b_c, 1) - 1.0
    b300_c = b2(M("B_000300.SH_close"))
    d.close()
    b300_ret = b300_c / obs_shift(b300_c, 1) - 1.0
    adv = {w: _var_mean(A, w) for w in (5, 10, 15, 20, 30, 40, 50, 60, 80, 150, 180)}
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
        "rank_open": rank_open[None, :],
    }
    return variables, dates, symbols, targets


def _make_observation_panel(
    vd: dict[str, np.ndarray], length: int = DIRECT_SESSIONS
) -> dict[str, np.ndarray]:
    """Cut the trading calendar first, then compact valid observations per ETF."""
    o, h, l, c = vd["o"], vd["h"], vd["l"], vd["c"]  # noqa: E741
    t, n = c.shape
    k = min(length, t)
    valid = (
        np.isfinite(o) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c)
    )
    obs_idx = np.full((k, n), -1, dtype=np.int64)
    for j in range(n):
        take = np.flatnonzero(valid[-k:, j]) + t - k
        obs_idx[k - len(take) :, j] = take
    flat_cols = np.broadcast_to(np.arange(n)[None, :], (k, n))

    def sample(arr: np.ndarray) -> np.ndarray:
        arr = np.asarray(arr, dtype=np.float64)
        out = np.full((k, n), np.nan, dtype=np.float64)
        ok = obs_idx >= 0
        out[ok] = arr[obs_idx[ok], flat_cols[ok]]
        return out

    O, H, L, C = sample(o), sample(h), sample(l), sample(c)  # noqa: E741
    V, AMT = sample(vd["v"]), sample(vd["amount"])
    dc = obs_shift(C, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret = (C / dc - 1.0).astype(np.float64)
        tr = np.fmax.reduce([H - L, np.abs(H - dc), np.abs(L - dc)]).astype(
            np.float64
        )
        log_hl = np.log(H / L)
        log_co = np.log(C / O)
        gk_var = (
            0.5 * log_hl**2 - (2.0 * np.log(2.0) - 1.0) * log_co**2
        ).astype(np.float64)
        log_vol = np.where(V > 0, np.log(np.where(V > 0, V, np.nan)), np.nan)
    b300_ret = sample(vd["bench300_ret"])
    b300_ret[obs_idx == t - k] = np.nan
    return {
        "o": O,
        "h": H,
        "l": L,
        "c": C,
        "v": V,
        "amount": AMT,
        "ret": ret,
        "dc": dc,
        "tr": tr,
        "gk_var": gk_var,
        "log_vol": log_vol,
        "bench300_ret": b300_ret,
        "valid": np.isfinite(C),
    }


def _formula_engine_inputs(
    vd: dict[str, np.ndarray], panel_npz: str | Path
) -> dict[str, np.ndarray]:
    """Build official float32-native formula variables from the ETF panel.

    The official feature engine computes adjusted OHLC (raw float32 * adj
    float32), VWAP, returns and log volume in float32.  Reconstructing those
    values in float64 and casting afterwards differs by 1 ULP, which changes
    rank ties and comparisons on near-equal ETF prices.
    """
    d = np.load(panel_npz, allow_pickle=False)
    all_dates = [str(x) for x in d["dates"]]
    start = len(all_dates) - len(vd["c"])
    if "W_adj" in d.files:
        adj64 = np.asarray(d["W_adj"], dtype=np.float64)[start:]
    else:
        adj64 = np.ones_like(vd["c"], dtype=np.float64)
    adj32 = adj64.astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = {}
        for key, col in (("o", "open"), ("h", "high"), ("l", "low"), ("c", "close")):
            raw_key = f"W_raw_{col}"
            if raw_key in d.files:
                raw[key] = np.asarray(d[raw_key], dtype=np.float64)[start:].astype(
                    np.float32
                )
            else:
                raw[key] = (
                    np.asarray(vd[key], dtype=np.float64) / adj64
                ).astype(np.float32)
        o32 = (raw["o"] * adj32).astype(np.float32)
        h32 = (raw["h"] * adj32).astype(np.float32)
        l32 = (raw["l"] * adj32).astype(np.float32)
        c32 = (raw["c"] * adj32).astype(np.float32)
    d.close()
    v32 = np.asarray(vd["v"], dtype=np.float32)
    amt32 = np.asarray(vd["amount"], dtype=np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        vpos = np.where(v32 > 0, v32, np.float32(np.nan))
        vwap32 = (
            (amt32 * np.float32(10000.0)) / vpos * adj32
        ).astype(np.float32)
    dc32 = np.full_like(c32, np.nan)
    dc32[1:] = c32[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        ret32 = (c32 / dc32 - np.float32(1.0)).astype(np.float32)
        log_vol32 = np.where(
            v32 > 0,
            np.log(np.where(v32 > 0, v32, np.float32(1.0))).astype(np.float32),
            np.float32(np.nan),
        ).astype(np.float32)

    def rolling_mean_f32(x: np.ndarray, w: int) -> np.ndarray:
        mp = max(1, w // 2 + 1)
        return (
            pd.DataFrame(np.asarray(x, dtype=np.float64))
            .rolling(w, min_periods=mp)
            .mean()
            .to_numpy(dtype=np.float32)
        )

    ma = {w: rolling_mean_f32(c32, w) for w in (5, 10, 20, 60)}
    # ADV is a rolling expression over float32 amounts. Keep the mean at
    # pandas precision for subsequent correlations and cross-sectional ranks.
    adv = {
        w: pd.DataFrame(amt32).rolling(w, w // 2 + 1).mean().to_numpy()
        for w in (5, 10, 15, 20, 30, 40, 50, 60, 80, 150, 180)
    }
    tr32 = np.maximum.reduce(
        [h32 - l32, np.abs(h32 - dc32), np.abs(l32 - dc32)]
    ).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_hl = np.log(h32 / l32).astype(np.float32)
        log_co = np.log(c32 / o32).astype(np.float32)
        gk_var32 = (
            np.float32(0.5) * log_hl * log_hl
            - np.float32(2.0 * np.log(2.0) - 1.0) * log_co * log_co
        ).astype(np.float32)
    amp32 = ((h32 - l32) / c32).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_amt32 = np.where(
            amt32 > 0,
            np.log(np.where(amt32 > 0, amt32, np.float32(1.0))).astype(
                np.float32
            ),
            np.float32(np.nan),
        ).astype(np.float32)
        sign_ret = np.sign(ret32).astype(np.float32)
    obv32 = np.cumsum(
        np.where(np.isfinite(ret32), sign_ret * v32, np.float32(0.0)),
        axis=0,
    ).astype(np.float32)

    shape = c32.shape

    def b2(arr: np.ndarray) -> np.ndarray:
        return np.broadcast_to(arr[:, None], shape).astype(np.float32)

    b_c = b2(np.asarray(vd["bench_c"], dtype=np.float64)[:, 0])
    b_o = b2(np.asarray(vd["bench_o"], dtype=np.float64)[:, 0])
    b300_c = b2(np.asarray(vd["bench300_c"], dtype=np.float64)[:, 0])

    def ret_of(close: np.ndarray) -> np.ndarray:
        prev = np.full_like(close, np.nan)
        prev[1:] = close[:-1]
        with np.errstate(divide="ignore", invalid="ignore"):
            return (close / prev - np.float32(1.0)).astype(np.float32)

    b_ret = ret_of(b_c)
    b300_ret = ret_of(b300_c)
    return {
        "o": o32, "h": h32, "l": l32, "c": c32,
        "open": o32, "high": h32, "low": l32, "close": c32,
        "v": v32, "volume": v32, "amount": amt32, "A": amt32, "a": amt32,
        "vwap": vwap32, "ret": ret32, "returns": ret32, "r": ret32,
        "dc": dc32, "log_vol": log_vol32,
        "ma5": ma[5], "ma10": ma[10], "ma20": ma[20], "ma60": ma[60],
        "tr": tr32, "gk_var": gk_var32, "amp": amp32,
        "log_amt": log_amt32, "obv": obv32,
        "adv5": adv[5], "adv10": adv[10], "adv15": adv[15],
        "adv20": adv[20], "adv30": adv[30], "adv40": adv[40],
        "adv50": adv[50], "adv60": adv[60], "adv80": adv[80],
        "adv150": adv[150], "adv180": adv[180],
        "bench_ret": b_ret, "bench_c": b_c, "bench_o": b_o,
        "bench300_ret": b300_ret, "bench300_c": b300_c,
        "mkt_ret": b300_ret, "rank_open": o32[-1][None, :],
    }


def _direct_columns(
    vd: dict[str, np.ndarray],
    dates: list[str],
    target_mask: np.ndarray | None = None,
    native: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Compute non-DSL / missing-from-V5 columns as last-row vectors."""
    obs = _make_observation_panel(vd)
    o, h, l, c, v = obs["o"], obs["h"], obs["l"], obs["c"], obs["v"]  # noqa: E741
    amt, ret, dc, tr = obs["amount"], obs["ret"], obs["dc"], obs["tr"]
    valid = obs["valid"]
    last = lambda arr: np.asarray(arr[-1], dtype=np.float64).copy()  # noqa: E731
    out: dict[str, np.ndarray] = {}

    # momentum (observation-based shifts, matching upstream ETF feature history)
    for n in (1, 3, 5, 10, 20, 60, 120, 250):
        out[f"mom_ret_{n}d"] = last(c / obs_shift(c, n) - 1.0)
    out["mom_12_1"] = last(obs_shift(c, 20) / obs_shift(c, 250) - 1.0)
    out["mom_ma_gap_5"] = last(c / _roll_mean(c, 5) - 1.0)
    out["mom_ma_gap_20"] = last(c / _roll_mean(c, 20) - 1.0)
    out["mom_ma_gap_60"] = last(c / _roll_mean(c, 60) - 1.0)

    # position
    mx20, mn20 = _roll_max(h, 20), _roll_min(l, 20)
    out["pos_close_20"] = last((c - mn20) / (mx20 - mn20))
    out["pos_dist_high_250"] = last(c / _roll_max(c, 250, 120) - 1.0)
    out["pos_dist_low_250"] = last(c / _roll_min(c, 250, 120) - 1.0)
    # A complete set of twenty *prior* observations is required. The high
    # indicator is false while its own moving maximum is still warming up.
    flag_hi = np.where(valid, (c >= _roll_max(c, 20)).astype(float), np.nan)
    highs = _cumsum_rolling(flag_hi, 20, "sum", min_periods=20)
    out["pos_high_days_20"] = last(obs_shift(highs, 1))
    up = np.where(
        np.isfinite(c),
        np.where(np.isfinite(dc), (c > dc).astype(float), 0.0),
        np.nan,
    )
    out["pos_up_ratio_20"] = last(
        _cumsum_rolling(up, 20, "mean", min_periods=20)
    )
    out["pos_dd_60"] = last(1.0 - c / _roll_max(c, 60))

    # volatility
    with np.errstate(divide="ignore", invalid="ignore"):
        out["vol_parkinson_20"] = last(
            np.sqrt(_roll_mean(np.log(h / l) ** 2, 20) / (4.0 * np.log(2.0)))
        )
    down = np.where(np.isfinite(c), np.where(ret < 0, ret, 0.0), np.nan)
    out["vol_downside_20"] = last(
        _cumsum_rolling(down, 20, "std", min_periods=20, ddof=1)
    )
    for n in (5, 10, 20, 60):
        out[f"vol_std_{n}"] = last(_roll_std(ret, n))
    out["vol_atr_14"] = last(_roll_mean(tr, 14))
    b300 = obs["bench300_ret"]
    cov60 = pd.DataFrame(ret).rolling(60, min_periods=30).cov(
        pd.DataFrame(b300)
    )
    var60 = pd.DataFrame(b300).rolling(60, min_periods=30).var()
    out["vol_beta_300_60"] = last((cov60 / var60).to_numpy())

    # liquidity / amount
    out["amt_ratio_1_5"] = last(amt / _roll_mean(amt, 5))
    out["vol_ratio_5_20"] = last(_roll_mean(v, 5) / _roll_mean(v, 20))
    with np.errstate(divide="ignore", invalid="ignore"):
        impact = np.abs(ret) / (amt * 10000.0)
    out["amt_amihud_20"] = last(_roll_mean(impact, 20) * 1e9)
    out["amt_skew_20"] = pd.DataFrame(amt).rolling(20, 10).skew().to_numpy()[-1]
    out["amt_corr_pv_20"] = last(_roll_corr(ret, v, 20))
    out["amt_log"] = last(np.log(np.where(amt > 0, amt, np.nan)))
    for n in (5, 20, 60):
        out[f"amt_ma_{n}"] = last(np.log(_roll_mean(amt, n)))
    lma = np.log(np.where(amt > 0, amt, np.nan))
    out["amt_z_20"] = last((lma - _roll_mean(lma, 20)) / _roll_std(lma, 20))
    out["amt_ratio_5_20"] = last(_roll_mean(amt, 5) / _roll_mean(amt, 20))
    sgn = np.where(np.isfinite(ret), np.sign(ret), 0.0)
    obv = np.cumsum(np.where(valid, sgn * v, 0.0), axis=0)
    x = np.arange(20, dtype=float)
    xc = x - x.mean()
    ok20 = valid[-20:].all(axis=0)
    slope = (obv[-20:].T @ xc) / float((xc ** 2).sum())
    vmean20 = np.nanmean(np.where(valid[-20:], v[-20:], np.nan), axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["obv_slope_20"] = np.where(ok20, slope / vmean20, np.nan)

    # non-DSL technical indicators
    out["vol_amp_1"] = last((h - l) / c)
    out["vol_amp_20"] = last(_pd_rolling((h - l) / c, 20, "mean", min_periods=20))
    out["vol_gk_20"] = last(np.sqrt(_roll_mean(np.maximum(obs["gk_var"], 0.0), 20)))
    # MFI14 on typical price money flow
    typ = (h + l + c) / 3.0
    dtyp = typ - obs_shift(typ, 1)
    mf = typ * v
    pos_mf = np.where(valid, np.where(dtyp > 0, mf, 0.0), np.nan)
    neg_mf = np.where(valid, np.where(dtyp < 0, mf, 0.0), np.nan)
    pos_s = _cumsum_rolling(pos_mf, 14, "sum", min_periods=7)
    neg_s = _cumsum_rolling(neg_mf, 14, "sum", min_periods=7)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["mfi_14"] = last(100.0 - 100.0 / (1.0 + pos_s / neg_s))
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
    # ADX14 (Wilder smoothing via pandas ewm alpha=1/14 on observation panel)
    hd, ld = pd.DataFrame(h), pd.DataFrame(l)
    up_move = hd.diff().to_numpy()
    dn_move = (-ld.diff()).to_numpy()
    plus_dm = np.where(
        valid & (up_move > dn_move) & (up_move > 0), up_move, 0.0
    )
    minus_dm = np.where(
        valid & (dn_move > up_move) & (dn_move > 0), dn_move, 0.0
    )
    plus_dm = pd.DataFrame(np.where(valid, plus_dm, np.nan))
    minus_dm = pd.DataFrame(np.where(valid, minus_dm, np.nan))
    atr = pd.DataFrame(np.where(valid, tr, np.nan)).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    pdi = 100.0 * plus_dm.ewm(alpha=1.0 / 14.0, adjust=False).mean() / atr.replace(0, np.nan)
    mdi = 100.0 * minus_dm.ewm(alpha=1.0 / 14.0, adjust=False).mean() / atr.replace(0, np.nan)
    dx = (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan) * 100.0
    out["tech_adx_14"] = dx.ewm(alpha=1.0 / 14.0, adjust=False).mean().to_numpy()[-1]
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
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = ag / np.where(al > 0, al, np.nan)
            out[f"tech_rsi_{span}"] = last(100.0 - 100.0 / (1.0 + ratio))
    # KDJ (9-day RSV, span=3 ewm)
    hh9 = pd.DataFrame(h).rolling(9, min_periods=1).max().to_numpy(dtype=np.float64)
    ll9 = pd.DataFrame(l).rolling(9, min_periods=1).min().to_numpy(dtype=np.float64)
    rsv = np.where(hh9 > ll9, (c - ll9) / (hh9 - ll9) * 100.0, np.nan)
    rsv = np.where(valid, rsv, np.nan)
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
    out["form_consec_up_5"] = last(np.minimum(consec, 5.0))
    skew20 = pd.DataFrame(ret).rolling(20, min_periods=10).skew().to_numpy(dtype=np.float64)
    kurt20 = pd.DataFrame(ret).rolling(20, min_periods=10).kurt().to_numpy(dtype=np.float64)
    out["form_ret_skew_20"] = last(skew20)
    out["form_ret_kurt_20"] = last(kurt20)

    # cross-section ranks / z over the target ETF universe
    mask = np.ones(c.shape[1], dtype=bool) if target_mask is None else target_mask
    # First listings enter the formula universe but have no direct row yet.
    direct_mask = mask & (valid.sum(axis=0) >= 2)
    def rank_last(values: np.ndarray) -> np.ndarray:
        s = pd.Series(np.where(mask, values, np.nan), dtype="float64")
        return s.rank(pct=True).to_numpy(dtype=np.float64)

    def winsor_z_last(values: np.ndarray, p: float = 0.01) -> np.ndarray:
        # Padding the reduction with inactive funds changes the summation order.
        out_z = np.full(values.shape, np.nan)
        out_z[direct_mask] = _winsor_z_last(values[direct_mask], p)
        return out_z

    log_amt20 = np.log(_roll_mean(amt, 20))
    mom20 = c / obs_shift(c, 20) - 1.0
    vol20 = _roll_std(ret, 20)
    out["cs_mom_20_rank"] = rank_last(mom20[-1])
    out["cs_vol_20_rank"] = rank_last(vol20[-1])
    out["cs_amt_20_rank"] = rank_last(log_amt20[-1])
    out["cs_mom_20_z"] = winsor_z_last(mom20[-1], 0.01)
    out["cs_amt_20_z"] = winsor_z_last(log_amt20[-1], 0.01)

    # named missing columns solvable from V5 / Alpha158 definitions
    src = native if native is not None else vd
    cal_o, cal_h, cal_l, cal_c, cal_dc = (
        np.asarray(src[k], dtype=np.float32) for k in ("o", "h", "l", "c", "dc")
    )
    cal_v = np.asarray(vd["v"], dtype=np.float64)
    out["LOW10"] = last(obs_shift(cal_l, 10).astype(np.float32) / cal_c)
    out["a158_KLOW"] = last((np.minimum(cal_o, cal_c) - cal_l) / cal_o)
    out["a158_KUP"] = last((cal_h - np.maximum(cal_o, cal_c)) / cal_o)
    cal_diff = cal_c - cal_dc
    cal_du = np.where(np.isfinite(cal_diff), np.maximum(cal_diff, 0.0), np.nan)
    cal_da = np.where(np.isfinite(cal_diff), np.abs(cal_diff), np.nan)
    up5 = pd.DataFrame(cal_du).rolling(5, min_periods=3).sum().to_numpy()[-1]
    abs5 = pd.DataFrame(cal_da).rolling(5, min_periods=3).sum().to_numpy()[-1]
    out["a158_SUMP5"] = up5 / (1.0 + abs5)
    vma5 = pd.DataFrame(cal_v).rolling(5, min_periods=3).mean().to_numpy()[-1]
    out["a158_VMA5"] = vma5 / (cal_v[-1] + 1.0)
    cal_tr = np.fmax.reduce(
        [cal_h - cal_l, np.abs(cal_h - cal_dc), np.abs(cal_l - cal_dc)]
    )
    out["TDXGS_ATR20_RATIO"] = (
        pd.DataFrame(cal_tr).rolling(20, min_periods=11).mean().to_numpy()[-1]
        / (cal_c[-1].astype(np.float64) + 1.0)
    )
    # JQ110 CCI: calendar windows with float32 typical price and float32 rolling center
    cci_src = native if native is not None else vd
    h32 = np.asarray(cci_src["h"], dtype=np.float32)
    l32 = np.asarray(cci_src["l"], dtype=np.float32)
    c32 = np.asarray(cci_src["c"], dtype=np.float32)
    typ32 = ((h32 + l32 + c32) / np.float32(3.0)).astype(np.float32)
    for w, key in ((10, "JQ110_CCI_010"), (20, "JQ110_CCI_020")):
        cen = pd.DataFrame(typ32).rolling(w, min_periods=w).mean().to_numpy()[-1]
        win = typ32[-w:]
        ok = np.isfinite(win).all(axis=0) & np.isfinite(cen)
        md = np.abs(win.astype(np.float64) - cen.astype(np.float64)[None, :]).mean(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            val = (typ32[-1].astype(np.float64) - cen.astype(np.float64)) / (0.015 * md)
        out[key] = np.where(ok, val, np.nan)
    out["Alpha191_015"] = last(cal_o / cal_dc - 1.0)
    out["feat_log_vol"] = rank_last(obs["log_vol"][-1])

    return out


def _merge_overrides() -> dict[str, str]:
    ov = dict(FD_OVERRIDES)
    return ov


# Both swing factors use the same daily expression. Keep the literal order
# for float32 differences, then apply the two separate denominator guards.
def _swing_formula() -> str:
    a, b = "ABS(h-dc)", "ABS(l-dc)"
    c, d = "ABS(h-REF(l,1))", "ABS(dc-REF(o,1))"
    width = (
        f"IF(AND({c}>={a},{c}>={b}),{c}+0.25*{d},"
        f"IF({a}>={b},{a}+0.5*{b}+0.25*{d},{b}+0.5*{a}+0.25*{d}))"
    )
    return (
        "50*(c-dc+(dc-REF(o,1))+0.5*(c-o))"
        f"/({width}+1)*MAX2({a},{b})/(MAX(h-l,20)+1)"
    )


# Columns absent from V5_FIELDS or whose official implementation differs from the
# V5 dictionary text, recovered from the public QuantDB field dictionary
# (https://quantdb.cn/docs/fields.html) and verified against dt=20261218.
ETF_EXTRA_FORMULAS: dict[str, str] = {
    "f13_0489": _swing_formula(),
    "f13_0360": f"SUM({_swing_formula()},20)",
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
    "feat_day_vol_vbr": "v / (MAX(v, 20) + 1)",
    "feat_labs_bs": "Z(MEAN(IF(ret > 0, v, 0), 20) / (MEAN(v, 20) + 1))",
    "feat_realised_skewness_20": (
        "MEAN(POWER((ret - MEAN(ret, 20)) / (STD(ret, 20) + 1), 3), 20)"
    ),
    "feat_ret_skew_b3": (
        "MEAN(POWER((MEAN(ret, 3) - MEAN(ret, 20)) / (STD(ret, 20) + 1), 3), 20)"
    ),
    "feat_qtfm_at": "(h - l) / (h + l + 1e-12) * SIGN(DELTA(c, 5))",
    "f13_0291": "MEAN((c - o) / (o + 1e-12), 20)",
    "f13_0550": "SUM(v * (c - o) / (c + 1e-12), 20) / (SUM(v, 20) + 1e-12)",
    "JQ110_CCI_020": "CCI($close, $high, $low, 20)",
    "JQ110_VOSC": "VOSC($volume, 5, 20)",
    "TDXGS_ATR20_RATIO": (
        "0.5 * MEAN(MAX2(MAX2(h - l, ABS(h - dc)), ABS(l - dc)), 20) / (c + 1e-12)"
    ),
    # QuantDB public field formulas where the published ``1e-12`` constant
    # stands for the original ``+1`` (matches official dt=20261218 exactly).
    "alpha_combo_03_20": (
        "(Z(c / (MAX(h, 20) + 1)) + Z(-MEAN(ret, 20)) + Z(-CORR(c, log_vol, 20))) / 3"
    ),
    "feat_aagt_gt": (
        "R((c / (REF(c, 5) + 1) - 1) * IF(v > MEAN(v, 20), 1, 0) / (STD(ret, 20) + 1))"
    ),
    "feat_agpt_ag": (
        "(Z(-(o / (dc + 1) - 1)) + Z(-CORR(c, log_vol, 20)) + Z(-MEAN(ret, 5))) / 3"
    ),
    "feat_bin_std_diff": (
        "Z(STD(v, 20) / (MEAN(v, 20) + 1) - STD(ABS(ret), 20) / (MEAN(ABS(ret), 20) + 1))"
    ),
    "feat_cmlw_dw": "(v / (MEAN(v, 20) + 1) - 1) / (STD(ret, 20) + 1)",
    "feat_day_pt_lar": "SUM(IF((h - l) / (dc + 1) > 0.05, 1, 0), 20) / 20",
    "feat_dstd_hl": (
        "Z(STD((h - l) / (dc + 1), 20) / (MEAN((h - l) / (dc + 1), 20) + 1))"
    ),
    "feat_mom_12_2": "REF(c, 2) / (REF(c, 12) + 1) - 1",
    "feat_regret_hcp": "R(SUM(ret, 20) - (c / (REF(c, 20) + 1) - 1))",
    "feat_srap_01": "R((MAX(h, 20) - MIN(l, 20)) / (MEAN(c, 20) + 1))",
    "feat_ushr_us": (
        "-1 * Z(c / (REF(c, 5) + 1) - 1) * R(MEAN(ABS(ret) / (A + 1), 20) * 1000000000)"
    ),
    "feat_yunyue_cai": (
        "Z(R(c / (REF(c, 20) + 1) - 1) + R(v / (MEAN(v, 20) + 1))) * SIGN(c / (REF(c, 20) + 1) - 1)"
    ),
    "f13_0280": (
        "MEAN(SUM(IF(ret > 0, ret, 0), 12) / (SUM(IF(ret < 0, -1 * ret, 0), 12) "
        "+ SUM(IF(ret > 0, ret, 0), 12) + 1), 12)"
    ),
    "f13_0305": (
        "MEAN(MAX2(h - REF(h, 1), 0), 20) / (MEAN(MAX2(h - REF(h, 1), 0), 20) "
        "+ MEAN(MAX2(REF(l, 1) - l, 0), 20) + 1)"
    ),
    "f13_0375": (
        "-1 * SUM(IF(AND(ABS(c - o) / (h - l + 1) > 0.5, c < o), v, 0), 20) / (SUM(v, 20) + 1)"
    ),
    "f13_0379": (
        "(EMA_SPAN(h - l, 10) - REF(EMA_SPAN(h - l, 10), 10)) / (REF(EMA_SPAN(h - l, 10), 10) + 1)"
    ),
    "f13_0392": (
        "100 * SUM(IF(c > o, c - o, 0), 14) / (SUM(IF(c > o, c - o, 0), 14) "
        "+ SUM(IF(c < o, o - c, 0), 14) + 1)"
    ),
    "f13_0425": (
        "(SUM(POWER(ret, 3), 20) - 3 * MEAN(ret, 20) * SUM(POWER(ret, 2), 20) "
        "+ 2 * 20 * POWER(MEAN(ret, 20), 3)) / (POWER(STD(ret, 20), 3) + 1)"
    ),
    "f13_0431": "(MEAN(c, 20) - MIN(l, 20)) / (MAX(h, 20) - MIN(l, 20) + 1)",
    "f13_0491": (
        "EMA_SPAN(MAX2(c - REF(c, 4), 0), 13) / (EMA_SPAN(ABS(c - REF(c, 1)), 13) + 1) * 100"
    ),
    "f13_0569": "CORR(ABS(o / (dc + 1) - 1), v, 20)",
    "feat_day_pt_rur": "STD(MAX2(ret, 0), 20) / (STD(ret, 20) + 1)",
    "gtja_190": (
        "LOG((COUNT((CLOSE / DELAY(CLOSE, 1) - 1 > POWER((CLOSE / DELAY(CLOSE, 19)) * 1.0, 1 / 20) - 1), 20) - 1) "
        "* SUMIF(POWER((CLOSE / DELAY(CLOSE, 1) - 1 - POWER((CLOSE / DELAY(CLOSE, 19)) * 1.0, 1 / 20) - 1), 2), 20, "
        "(CLOSE / DELAY(CLOSE, 1) - 1 < POWER((CLOSE / DELAY(CLOSE, 19)) * 1.0, 1 / 20) - 1)) "
        "/ (COUNT((CLOSE / DELAY(CLOSE, 1) - 1 < POWER((CLOSE / DELAY(CLOSE, 19)) * 1.0, 1 / 20) - 1), 20) "
        "* SUMIF(POWER((CLOSE / DELAY(CLOSE, 1) - 1 - (POWER((CLOSE / DELAY(CLOSE, 19)) * 1.0, 1 / 20) - 1)), 2), 20, "
        "(CLOSE / DELAY(CLOSE, 1) - 1 > POWER((CLOSE / DELAY(CLOSE, 19)) * 1.0, 1 / 20) - 1))))"
    ),
    "f13_0298": (
        "100 * SUM(IF((h + l + c) / 3 > REF((h + l + c) / 3, 1), (h + l + c) / 3 * v, 0), 14) "
        "/ (SUM(IF((h + l + c) / 3 > REF((h + l + c) / 3, 1), (h + l + c) / 3 * v, 0), 14) "
        "+ SUM(IF((h + l + c) / 3 < REF((h + l + c) / 3, 1), (h + l + c) / 3 * v, 0), 14) + 1)"
    ),
    "f13_0420": (
        "(SUM(IF(ret > 0, POWER(c, 2), 0), 20) - 2 * MEAN(c, 20) * SUM(IF(ret > 0, c, 0), 20) "
        "+ POWER(MEAN(c, 20), 2) * SUM(IF(ret > 0, 1, 0), 20)) "
        "/ ((SUM(IF(ret > 0, POWER(c, 2), 0), 20) - 2 * MEAN(c, 20) * SUM(IF(ret > 0, c, 0), 20) "
        "+ POWER(MEAN(c, 20), 2) * SUM(IF(ret > 0, 1, 0), 20)) "
        "+ (SUM(IF(ret < 0, POWER(c, 2), 0), 20) - 2 * MEAN(c, 20) * SUM(IF(ret < 0, c, 0), 20) "
        "+ POWER(MEAN(c, 20), 2) * SUM(IF(ret < 0, 1, 0), 20)) + 1)"
    ),
    "TDXGS_MAEMV_14_9": "MAEMV(h, l, v, 14, 9)",
    "TDXGS_PDI_14_6": "PDI(c, h, l, 14, 6)",
    "TDXGS_PDI_7_3": "PDI(c, h, l, 7, 3)",
    "TDXGS_MDI_14_6": "MDI(c, h, l, 14, 6)",
    "TDXGS_MDI_7_3": "MDI(c, h, l, 7, 3)",
}


def _weighted_add(total: np.ndarray, x: np.ndarray, weight: int) -> np.ndarray:
    """Accumulate a small integer weight with one rounding for the ETF dot tail.

    Split the multiplicand (Dekker) and recover the addition error (TwoSum).
    The weights are small exact integers, so neither half-product needs a
    second split. This keeps the rank calculation portable on Python 3.11,
    where math.fma is unavailable.
    """
    scaled = x * (2**27 + 1)
    high = scaled - (scaled - x)
    product = x * weight
    product_error = (high * weight - product) + (x - high) * weight
    result = total + product
    part = result - total
    add_error = (total - (result - part)) + (product - part)
    return result + (product_error + add_error)


def _long_linear_decay(x: np.ndarray, window: int) -> np.ndarray:
    """Preserve the reduction order before the outer time rank in a101_094.

    Summing in a different order can move two equal 19-session weighted
    ranks one ULP apart and change the following three-session percentile.
    Use four partial sums for complete 16-value blocks and a fused tail.
    """
    weights = np.arange(1, window + 1, dtype=np.float64)
    stop = window - window % 16

    def reduce_window(values, valid):
        v = np.where(valid, values, 0.0)
        lanes = np.zeros((*v.shape[:2], 4), dtype=np.float64)
        for i in range(0, stop, 4):
            lanes += v[..., i : i + 4] * weights[i : i + 4]
        pairs = lanes[..., :2] + lanes[..., 2:]
        total = pairs[..., 0] + pairs[..., 1]
        for i in range(stop, window):
            total = _weighted_add(total, v[..., i], i + 1)
        denominator = np.where(valid, weights, 0.0).sum(axis=2)
        with np.errstate(invalid="ignore", divide="ignore"):
            return total / denominator

    return _sliding_op(
        np.asarray(x, dtype=np.float64), window, reduce_window,
        full=False, min_periods=_mp(window),
    )


class _ETFFactorEvaluator(FactorEvaluatorNP):
    """ETF formula evaluator with native float32 variable semantics.

    Official ETF panel variables are float32. NumPy elementwise arithmetic
    propagates float32 while rank/rolling helpers return float64 and numeric
    literals promote to float64; REF/DELAY preserve the input dtype.
    """

    def _binop(self, a, b, fn):
        # Numeric literals are strong float64 scalars: arithmetic between a
        # float32 panel array and a constant is promoted to float64.
        if isinstance(a, np.ndarray) and isinstance(b, (int, float)):
            aa = a.astype(np.float64) if a.dtype.kind == "f" else a
            return fn(aa, b)
        if isinstance(b, np.ndarray) and isinstance(a, (int, float)):
            bb = b.astype(np.float64) if b.dtype.kind == "f" else b
            return fn(a, bb)
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            return fn(a, b)
        return fn(a, b)

    def _if(self, cond, a, b):
        if isinstance(cond, bool) or np.isscalar(cond):
            return a if cond else b
        c = (
            np.nan_to_num(cond.astype(np.float64), nan=0.0).astype(bool)
            if cond.dtype != np.bool_
            else cond
        )
        return np.where(c, a, b)

    def _call_uncached(self, fname, args):
        f = fname.lower()
        if f == "decay_linear" and _win(args[1]) >= 16:
            return _long_linear_decay(args[0], _win(args[1]))
        if f == "delta":
            x = np.asarray(args[0])
            return x - self._call_uncached("ref", args)
        if f in {"corr", "correlation"}:
            # The zero-variance mask uses each input's rolling history, not
            # just the paired observations used by pandas' Pearson kernel.
            # A missing coefficient otherwise stays missing during DECAY.
            w = _win(args[2])
            mp = max(2, w // 2 + 1)
            x, y = pd.DataFrame(args[0]), pd.DataFrame(args[1])
            roll = x.rolling(w, mp)
            corr = roll.corr(y)
            zero = (roll.std() == 0) | (y.rolling(w, mp).std() == 0)
            # Infinite ratios from zero paired variance count as zero. Keep
            # genuine NaNs (missing pairs) distinct, including before rank.
            return corr.mask(zero | np.isinf(corr), 0.0).to_numpy()
        if f in {"ar", "br"}:
            opn, close, high, low, window = args
            anchor = opn if f == "ar" else self._call_uncached("ref", [close, 1])
            up, down = high - anchor, anchor - low
            if f == "br":
                up, down = np.maximum(up, 0), np.maximum(down, 0)
            num = self._call_uncached("sum", [up, window])
            den = self._call_uncached("sum", [down, window])
            with np.errstate(divide="ignore", invalid="ignore"):
                return num / den * 100
        if f in {"ref", "delay"}:
            x = np.asarray(args[0])
            dtype = (
                x.dtype if np.issubdtype(x.dtype, np.floating) else np.float64
            )
            out = np.full(x.shape, np.nan, dtype=dtype)
            n = _win(args[1])
            if n == 0:
                return x.copy()
            if n < 0:
                k = -n
                if k < x.shape[0]:
                    out[: x.shape[0] - k] = x[k:]
                return out
            if n < x.shape[0]:
                out[n:] = x[: x.shape[0] - n]
            return out
        if f in {"log", "ln"}:
            x = np.asarray(args[0])
            with np.errstate(divide="ignore", invalid="ignore"):
                out = np.log(x)
            return np.where(x > 0, out, np.nan)
        if f == "sqrt":
            x = np.asarray(args[0])
            with np.errstate(invalid="ignore"):
                out = np.sqrt(np.maximum(x, 0))
            return np.where(x >= 0, out, np.nan)
        if f == "power":
            x = np.asarray(args[0])
            p0 = float(args[1])
            if p0 == 2:
                return np.square(x)
            if p0.is_integer():
                return np.power(x, p0)
            with np.errstate(invalid="ignore"):
                return np.where(x >= 0, np.power(np.maximum(x, 0), p0), np.nan)
        if f in {"signedpower", "signed_power"}:
            x = np.asarray(args[0])
            p0 = float(args[1])
            return np.sign(x) * np.power(np.abs(x), p0)
        if f == "sign":
            return np.sign(args[0])
        if f == "max2":
            return np.maximum(args[0], args[1])
        if f == "min2":
            return np.minimum(args[0], args[1])
        if f == "greater":
            a, b = args[0], args[1]
            return np.where(a > b, a, 0.0)
        if f == "if":
            cond = args[0]
            if isinstance(cond, np.ndarray) and cond.dtype != np.bool_:
                cond = np.nan_to_num(cond.astype(np.float64), nan=0.0).astype(bool)
            return np.where(cond, args[1], args[2])
        return super()._call_uncached(fname, args)


def compute_etf_factor_arrays(
    panel_npz: str | Path,
    *,
    cache_size: int = 32,
) -> tuple[dict[str, np.ndarray], dict[str, str], list[str], list[str], list[str]]:
    vd, dates, symbols, targets = load_etf_variables(panel_npz)
    target_mask = np.isin(np.asarray(symbols), np.asarray(targets))
    ev_inputs = _formula_engine_inputs(vd, panel_npz)
    direct = _direct_columns(vd, dates, target_mask, native=ev_inputs)
    from backend.services.engine.data_platform.quantdb_factor_v5 import V5_FIELDS

    # The official ETF formula engine operates on float32-native panel
    # variables.
    ev = _ETFFactorEvaluator(
        ev_inputs,
        cache_size=cache_size,
        factor_dictionary=True,
        full_history=True,
    )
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
            # A view of the final row would retain every full history matrix.
            results[col] = np.array(arr, dtype=np.float64, copy=True)
        except Exception as exc:  # noqa: BLE001
            errors[col] = f"{type(exc).__name__}: {exc}"
    return results, errors, vd, dates, symbols


def compute_etf_frame(
    panel_path: str | Path, *, cache_size: int = 32,
) -> tuple[pd.DataFrame, dict[str, str], int]:
    """Assemble the typed snapshot in memory for both building and auditing."""
    results, errors, vd, dates, symbols = compute_etf_factor_arrays(panel_path, cache_size=cache_size)
    end_date = dates[-1]
    with np.load(panel_path, allow_pickle=False) as d:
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
    # The first listing row exists only on the formula side of the join.
    # Keep its formula values and both timestamps, even without a prior bar.
    new = pick(np.isfinite(vd["c"][-DIRECT_SESSIONS:]).sum(axis=0)) < 2
    split = cols.index("time")
    for col in cols[cols.index("open"):split]:
        data[col][new] = np.nan
    if np.isfinite(data["volume"]).all():
        data["volume"] = pd.array(data["volume"], dtype="Int64").to_numpy(dtype=np.int64)
    for col in cols[split + 1:]:
        data[col] = data[col].astype(np.float32)
    out = pd.DataFrame(data)[cols].astype({"date": "datetime64[ns]", "time": "datetime64[ns]"})
    return out, errors, len(results)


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
    panel_path = load_etf_panel(
        end_date,
        lookback=lookback,
        data_root=data_root,
        adj_root=adj_root,
        refresh=panel_refresh,
    )
    out, errors, covered = compute_etf_frame(panel_path, cache_size=cache_size)
    out_path = None
    if write:
        expected = len(etf_columns()) - 9
        if errors or covered != expected or out.empty:
            raise ValueError(
                f"incomplete ETF snapshot {end_date}: {covered}/{expected} "
                f"features, rows={len(out)}, errors={dict(list(errors.items())[:5])}"
            )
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
    ap.add_argument(
        "--lookback", type=int, default=DEFAULT_LOOKBACK,
        help="Trading sessions to retain, 0 for all ETF history (default)",
    )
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
