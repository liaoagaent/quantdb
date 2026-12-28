"""NumPy-backed evaluator for QuantDB V5 factor formula strings.

All inputs and intermediates are wide float64 matrices with shape
``(n_dates, n_symbols)``.  Time-series operators follow the platform
convention of rolling over a symbol's valid observations (NaNs are skipped,
window length counts valid observations).  The parser is shared with
``factor_expr``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np

from .factor_expr import compile_formula

# ---------------------------------------------------------------------------
# Observation helpers
# ---------------------------------------------------------------------------


def _chunk_size(n_rows: int, window: int, target_elems: int = 3_000_000, cap: int = 512) -> int:
    if n_rows <= 0:
        return cap
    c = max(1, target_elems // max(1, n_rows * max(1, window)))
    return min(cap, c)


def _obs_counts_and_rows(valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return cumulative valid count C (T,N) and ordinal->row lookup table.

    ``ord_rows[k, j]`` is the row index of the k-th valid observation (1-based)
    in column ``j``; index 0 is reserved (filled with -1) for "before start".
    """
    t, n = valid.shape
    counts = np.cumsum(valid.astype(np.int32), axis=0)
    ord_rows = np.full((t + 1, n), -1, dtype=np.int32)
    tv, cv = np.nonzero(valid)
    if len(tv):
        ord_rows[counts[tv, cv], cv] = tv
    return counts, ord_rows


def obs_shift(x: np.ndarray, n: int) -> np.ndarray:
    """Calendar-row shift per symbol (positive ``n`` is past)."""
    if n == 0:
        return x
    out = np.full(x.shape, np.nan, dtype=np.float64)
    if n < 0:
        k = -n
        if k < x.shape[0]:
            out[: x.shape[0] - k] = x[k:]
        return out
    if n < x.shape[0]:
        out[n:] = x[: x.shape[0] - n]
    return out


def _win_slices(t: int, w: int):
    """Return (prefix_end, prefix_start, out_start) for rolling windows."""
    # prefix arrays padded with one zero row
    return slice(w, t + 1), slice(0, t + 1 - w), slice(w - 1, t)


def _shifted_pair_corr_rolling(
    x: np.ndarray,
    y: np.ndarray,
    w: int,
    *,
    min_periods: int,
) -> np.ndarray:
    """Short-window Pearson correlation with first-observation recentring.

    The official f500 engine evaluates short correlation windows by shifting
    each window by its first valid observation before accumulating the second
    moments.  Besides avoiding cancellation, keeping the exact operation order
    is required for tied windows to receive the same rank as the official
    snapshot.  Only finite pairs participate; windows with fewer than
    ``min_periods`` paired observations stay NaN and zero-variance windows map
    to 0 (matching the long-window pandas kernel).
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    t, n = x.shape
    out = np.full((t, n), np.nan, dtype=np.float64)
    if w <= 1 or t < w:
        return out
    m = t - w + 1
    chunk = max(16, min(512, int(1_000_000 / max(1, m * w))))
    for c0 in range(0, n, chunk):
        c1 = min(c0 + chunk, n)
        swx = np.lib.stride_tricks.sliding_window_view(x[:, c0:c1], w, axis=0)
        swy = np.lib.stride_tricks.sliding_window_view(y[:, c0:c1], w, axis=0)
        valid = np.isfinite(swx) & np.isfinite(swy)
        cnt = valid.sum(axis=2).astype(np.float64)
        first = np.argmax(valid, axis=2)
        ox = np.take_along_axis(swx, first[..., None], axis=2)[..., 0]
        oy = np.take_along_axis(swy, first[..., None], axis=2)[..., 0]
        xs = np.where(valid, swx - ox[..., None], 0.0)
        ys = np.where(valid, swy - oy[..., None], 0.0)
        sx = xs.sum(axis=2)
        sy = ys.sum(axis=2)
        sxx = (xs * xs).sum(axis=2)
        syy = (ys * ys).sum(axis=2)
        sxy = (xs * ys).sum(axis=2)
        with np.errstate(divide="ignore", invalid="ignore"):
            cov = sxy - sx * sy / cnt
            vx = sxx - sx * sx / cnt
            vy = syy - sy * sy / cnt
            vals = cov / (np.sqrt(vx) * np.sqrt(vy))
        # k_correlation short-circuits two-point windows to exact +/-1.
        two = cnt == 2.0
        if two.any():
            hi_x = np.where(valid, swx, -np.inf).max(axis=2)
            lo_x = np.where(valid, swx, np.inf).min(axis=2)
            hi_y = np.where(valid, swy, -np.inf).max(axis=2)
            lo_y = np.where(valid, swy, np.inf).min(axis=2)
            sign = np.sign((hi_x - lo_x) * (hi_y - lo_y))
            vals = np.where(two & (vx > 0.0) & (vy > 0.0), sign, vals)
        ok = cnt >= min_periods
        vals = np.where(np.isfinite(vals), vals, 0.0)
        out[w - 1 :, c0:c1] = np.where(ok, vals, np.nan)
    return out


def _const_input_corr_fallback(
    x: np.ndarray,
    y: np.ndarray,
    w: int,
    min_periods: int,
    out: np.ndarray,
    *,
    check_rolling_std: bool = False,
) -> np.ndarray:
    """Return 0 for correlation windows whose one side is constant.

    The official engine evaluates a correlation as 0 when one input has no
    variation across the window even if the paired observations are missing
    (for example zero-volume suspended names with constant returns).  The
    regular rolling kernels leave those windows as NaN because the valid pair
    count is below ``min_periods``; fill only that case, leaving windows with
    genuine variation as NaN.
    """
    t, n = x.shape
    if w <= 1 or t < w:
        return out
    cand = (~np.isfinite(x)).any(axis=0) | (~np.isfinite(y)).any(axis=0)
    if not cand.any():
        return out
    cols = np.where(cand)[0]
    rows = t - w + 1
    chunk = max(4, min(128, int(2_000_000 / max(1, rows * w))))
    for c0 in range(0, len(cols), chunk):
        cc = cols[c0 : c0 + chunk]
        xc = x[:, cc]
        yc = y[:, cc]
        swx = np.lib.stride_tricks.sliding_window_view(xc, w, axis=0)
        swy = np.lib.stride_tricks.sliding_window_view(yc, w, axis=0)
        vx = np.isfinite(swx)
        vy = np.isfinite(swy)
        cx = vx.sum(axis=2)
        cy = vy.sum(axis=2)
        hx = np.where(vx, swx, -np.inf).max(axis=2)
        lx = np.where(vx, swx, np.inf).min(axis=2)
        hy = np.where(vy, swy, -np.inf).max(axis=2)
        ly = np.where(vy, swy, np.inf).min(axis=2)
        constx = (cx >= min_periods) & (hx == lx)
        consty = (cy >= min_periods) & (hy == ly)
        cond = (constx & (hx == 0.0)) | (
            consty & (hy == 0.0) & ((cx > 0) | (w <= 4))
        )
        if w >= 30:
            cond |= constx & (hx != 0.0)
        sub = out[w - 1 :, cc]
        mask = np.isnan(sub) & cond
        if check_rolling_std and mask.any():
            # A suspended stock can have volume but no VWAP. V5 tests the
            # unpaired rolling std, whose accumulated variance can stay
            # nonzero even after the last four volumes have become zero.
            import pandas as pd

            selected = mask.any(axis=0)
            zero = np.zeros((rows, int(selected.sum())), dtype=bool)
            for values in (xc, yc):
                std = pd.DataFrame(values[:, selected]).rolling(w, min_periods)
                zero |= std.std().to_numpy()[w - 1 :] == 0
            mask[:, selected] &= zero
        if mask.any():
            sub[mask] = 0.0
            out[w - 1 :, cc] = sub
    return out


def _stable_pair_rolling(
    x: np.ndarray,
    y: np.ndarray,
    w: int,
    mode: str,
    *,
    min_periods: int,
    ddof: int = 1,
    use_shifted: bool = True,
) -> np.ndarray:
    """Numerically stable rolling covariance/correlation.

    The one-pass prefix-sum formula can cancel catastrophically when a short
    window has very small variance relative to its level (e.g. short-window
    correlations of cross-sectional ranks).  For short correlation windows
    (4..10 rows) the official engine uses a shifted-origin block kernel,
    reproduced by ``_shifted_pair_corr_rolling``.  Other windows and
    covariance use pandas' Cython rolling kernel; only a bounded number of
    columns is materialised at a time to limit peak memory.
    """
    import pandas as pd

    if use_shifted and mode == "corr" and 4 <= w <= 10:
        out = _shifted_pair_corr_rolling(x, y, w, min_periods=min_periods)
        return _const_input_corr_fallback(x, y, w, min_periods, out)
    t, n = x.shape
    out = np.full((t, n), np.nan, dtype=np.float64)
    if w <= 1 or t < w:
        return out
    chunk = max(32, min(512, int(2_000_000 / max(1, t))))
    for c0 in range(0, n, chunk):
        c1 = min(c0 + chunk, n)
        xp = pd.DataFrame(x[:, c0:c1])
        yp = pd.DataFrame(y[:, c0:c1])
        roll = xp.rolling(w, min_periods=min_periods)
        if mode == "corr":
            vals = roll.corr(yp, ddof=ddof).to_numpy(dtype=np.float64)
        else:
            vals = roll.cov(yp).to_numpy(dtype=np.float64)
        vals = vals[w - 1 :]
        valid = np.isfinite(x[:, c0:c1]) & np.isfinite(y[:, c0:c1])
        cnt = np.empty((t + 1, c1 - c0), dtype=np.float64)
        cnt[0] = 0.0
        np.cumsum(valid, axis=0, dtype=np.float64, out=cnt[1:])
        wc = cnt[w:] - cnt[:-w]
        ok = wc >= min_periods
        if mode == "corr":
            vals = np.where(np.isfinite(vals), vals, 0.0)
        else:
            ok &= (wc - ddof) > 0
            vals = np.where(np.isfinite(vals), vals, 0.0)
        vals = np.where(ok, vals, np.nan)
        out[w - 1 :, c0:c1] = vals
    if mode == "corr":
        out = _const_input_corr_fallback(
            x, y, w, min_periods, out, check_rolling_std=not use_shifted
        )
    return out


def _rolling_std(
    x: np.ndarray, w: int, *, min_periods: int, ddof: int = 1
) -> np.ndarray:
    """Rolling std via pandas' Cython kernel (bounded temporary columns)."""
    import pandas as pd

    x = np.asarray(x, dtype=np.float64)
    t, n = x.shape
    out = np.full((t, n), np.nan, dtype=np.float64)
    if w <= 1 or t < w:
        return out
    chunk = max(32, min(512, int(2_000_000 / max(1, t))))
    for c0 in range(0, n, chunk):
        c1 = min(c0 + chunk, n)
        out[:, c0:c1] = (
            pd.DataFrame(x[:, c0:c1])
            .rolling(w, min_periods=min_periods)
            .std(ddof=ddof)
            .to_numpy(dtype=np.float64)
        )
    return out


def _kahan_rolling_sum(
    x: np.ndarray, w: int, *, min_periods: int, mean: bool = False
) -> np.ndarray:
    """Compensated (Kahan) rolling sum/mean over calendar rows, NaNs skipped.

    Prefix-sum subtraction accumulates cancellation on long panels; a
    compensated rolling add/remove keeps only O(n_symbols) state and makes
    near-tie comparisons such as ``c > MEAN(c, 20)`` reproducible.
    """
    x = np.asarray(x, dtype=np.float64)
    t, n = x.shape
    out = np.full((t, n), np.nan, dtype=np.float64)
    if w <= 0 or t < w:
        return out
    total = np.zeros(n, dtype=np.float64)
    comp = np.zeros(n, dtype=np.float64)
    cnt = np.zeros(n, dtype=np.int64)

    def _accumulate(vals: np.ndarray, mask: np.ndarray) -> None:
        if not mask.any():
            return
        y = vals[mask] - comp[mask]
        tsum = total[mask] + y
        comp[mask] = (tsum - total[mask]) - y
        total[mask] = tsum

    for i in range(t):
        if i >= w:
            old = x[i - w]
            m = np.isfinite(old)
            if m.any():
                _accumulate(-old, m)
                cnt[m] -= 1
        cur = x[i]
        m = np.isfinite(cur)
        if m.any():
            _accumulate(cur, m)
            cnt[m] += 1
        if i >= w - 1:
            ok = cnt >= min_periods
            if ok.any():
                if mean:
                    out[i, ok] = total[ok] / cnt[ok].astype(np.float64)
                else:
                    out[i, ok] = total[ok]
    return out


def _cumsum_rolling(
    x: np.ndarray,
    w: int,
    mode: str,
    *,
    y: np.ndarray | None = None,
    min_periods: int | None = None,
    ddof: int = 1,
) -> np.ndarray:
    """Fast calendar rolling sum/mean/std/cov/corr (NaNs skipped)."""
    t, n = x.shape
    out = np.full((t, n), np.nan, dtype=np.float64)
    if w <= 0 or t < w:
        return out
    if w == 1 and mode in {"sum", "mean"}:
        return x.astype(np.float64, copy=True)
    if w == 1:
        return out
    mp = w if min_periods is None else max(1, min_periods)
    if mode in {"corr", "cov"} and y is not None:
        return _stable_pair_rolling(
            x, np.asarray(y, dtype=np.float64), w, mode, min_periods=mp, ddof=ddof
        )
    if mode == "std":
        return _rolling_std(x, w, min_periods=mp, ddof=ddof)
    if mode == "sum":
        return _pandas_rolling_sum(x, w, min_periods=mp)
    if mode == "mean":
        return _kahan_rolling_sum(x, w, min_periods=mp, mean=True)
    raise ValueError(f"unsupported rolling mode: {mode}")


def _pandas_rolling_sum(
    x: np.ndarray, w: int, *, min_periods: int
) -> np.ndarray:
    """Rolling sum via pandas' compensated Cython kernel.

    The official engine matches pandas' Kahan-compensated rolling sum values
    (and therefore their floating-point rank ordering for near-ties, e.g.
    the two-day ``SUM`` inside ``feat_wq_a045`` and ``feat_wq_a029``).
    """
    import pandas as pd

    x = np.asarray(x, dtype=np.float64)
    t, n = x.shape
    out = np.full((t, n), np.nan, dtype=np.float64)
    if w <= 0 or t < w:
        return out
    chunk = max(32, min(512, int(2_000_000 / max(1, t))))
    for c0 in range(0, n, chunk):
        c1 = min(c0 + chunk, n)
        vals = (
            pd.DataFrame(x[:, c0:c1])
            .rolling(w, min_periods=min_periods)
            .sum()
            .to_numpy(dtype=np.float64)
        )
        out[:, c0:c1] = vals
    return out


def _pd_rolling(x: np.ndarray, w: int, kind: str, *, min_periods: int, q: float | None = None) -> np.ndarray:
    """Use pandas' Cython rolling kernels for rank/quantile/min/max."""
    import pandas as pd

    df = pd.DataFrame(x)
    r = df.rolling(w, min_periods=min_periods)
    if kind == "rank":
        res = r.rank(pct=True)
    elif kind == "mean":
        res = r.mean()
    elif kind == "quantile":
        res = r.quantile(q if q is not None else 0.5)
    elif kind == "max":
        res = r.max()
    elif kind == "min":
        res = r.min()
    else:
        raise ValueError(kind)
    return res.to_numpy(dtype=np.float64)


def _sliding_op(x: np.ndarray, w: int, fn: Callable, *, full: bool = True, min_periods: int | None = None) -> np.ndarray:
    """Chunked sliding_window_view op (for REG/DECAY/CCI etc)."""
    t, n = x.shape
    out = np.full((t, n), np.nan, dtype=np.float64)
    if w <= 1 or t < w:
        return out
    mp = w if min_periods is None else max(1, min_periods)
    chunk = max(1, min(128, int(3_000_000 / max(1, t * w))))
    for c0 in range(0, n, chunk):
        c1 = min(c0 + chunk, n)
        xc = x[:, c0:c1]
        view = np.lib.stride_tricks.sliding_window_view(xc, w, axis=0)
        valid = np.isfinite(view)
        cnt = valid.sum(axis=2)
        ok = cnt >= mp if not full else valid.all(axis=2)
        res = fn(view, valid)
        out[w - 1 :, c0:c1] = np.where(ok, res, np.nan).astype(np.float64)
    return out


def _obs_shift_negative(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full(x.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(x)
    # reverse lookup via reversed cumulative counts
    counts, ord_rows = _obs_counts_and_rows(valid[::-1])
    t, cols = x.shape
    if t <= n:
        return out
    for c0 in range(0, cols, 512):
        c1 = min(c0 + 512, cols)
        counts, ord_rows = _obs_counts_and_rows(valid[::-1, c0:c1])
        tv, cv = np.nonzero(valid[:, c0:c1])
        if not len(tv):
            continue
        # rank from the end
        total = counts[-1, cv]
        rank_from_end = total - (
            np.cumsum(valid[:, c0:c1].astype(np.int32), axis=0)[tv, cv] - 1
        )
        ok = rank_from_end > n
        if not ok.any():
            continue
        tvo, cvo = tv[ok], cv[ok]
        target_ord = rank_from_end[ok] - n  # ordinal from end
        # ord_rows for reversed dates: row index in reversed array -> original
        rev_row = ord_rows[target_ord, cvo]
        good = rev_row >= 0
        out[tvo[good], c0 + cvo[good]] = x[t - 1 - rev_row[good], c0 + cvo[good]]
    return out


def _obs_rolling_prefix(
    x: np.ndarray,
    w: int,
    mode: str,
    *,
    y: np.ndarray | None = None,
    ddof: int = 1,
) -> np.ndarray:
    """Rolling sum/mean/std/cov/corr over last ``w`` valid observations."""
    out = np.full(x.shape, np.nan, dtype=np.float64)
    if w <= 0:
        return out
    t, cols = x.shape
    if t < w:
        return out
    chunk = min(256, cols)
    for c0 in range(0, cols, chunk):
        c1 = min(c0 + chunk, cols)
        xc = x[:, c0:c1].astype(np.float64, copy=False)
        valid = np.isfinite(xc)
        yc = None
        if y is not None:
            yc = y[:, c0:c1].astype(np.float64, copy=False)
            valid &= np.isfinite(yc)
        counts, ord_rows = _obs_counts_and_rows(valid)
        tv, cv = np.nonzero(valid)
        if not len(tv):
            continue
        k = counts[tv, cv]
        ok = k >= w
        if not ok.any():
            continue
        tvo, cvo, ko = tv[ok], cv[ok], k[ok]
        prev_ord = ko - w
        prev_rows = np.full(len(ko), -1, dtype=np.int32)
        nz = prev_ord > 0
        if nz.any():
            prev_rows[nz] = ord_rows[prev_ord[nz], cvo[nz]]
        end_idx = tvo + 1
        start_idx = prev_rows + 1

        def prefix(a: np.ndarray) -> np.ndarray:
            p = np.empty((t + 1, a.shape[1]), dtype=np.float64)
            p[0] = 0.0
            np.cumsum(a, axis=0, out=p[1:])
            return p

        if mode in ("sum", "mean", "std"):
            a = np.where(valid, xc, 0.0)
            px = prefix(a)
            sx = px[end_idx, cvo] - px[start_idx, cvo]
            if mode == "sum":
                vals = sx
            elif mode == "mean":
                vals = sx / w
            else:
                px2 = prefix(a * a)
                sxx = px2[end_idx, cvo] - px2[start_idx, cvo]
                denom = w - ddof
                if denom <= 0:
                    vals = np.zeros_like(sx)
                else:
                    var = (sxx - sx * sx / w) / denom
                    vals = np.sqrt(np.maximum(var, 0.0))
        else:
            xa = np.where(valid, xc, 0.0)
            ya = np.where(valid, yc, 0.0)
            px = prefix(xa)
            py = prefix(ya)
            pxy = prefix(xa * ya)
            px2 = prefix(xa * xa)
            py2 = prefix(ya * ya)
            sx = px[end_idx, cvo] - px[start_idx, cvo]
            sy = py[end_idx, cvo] - py[start_idx, cvo]
            sxy = pxy[end_idx, cvo] - pxy[start_idx, cvo]
            sxx = px2[end_idx, cvo] - px2[start_idx, cvo]
            syy = py2[end_idx, cvo] - py2[start_idx, cvo]
            denom = w - ddof
            if mode == "cov":
                vals = (sxy - sx * sy / w) / denom if denom > 0 else np.zeros_like(sxy)
            else:
                vx = (sxx - sx * sx / w) / denom
                vy = (syy - sy * sy / w) / denom
                cov = sxy - sx * sy / w
                den = np.sqrt(np.maximum(vx * vy, 0.0)) * denom
                with np.errstate(divide="ignore", invalid="ignore"):
                    vals = np.where(den > 0, cov / den, np.nan)
        out[tvo, c0 + cvo] = vals.astype(np.float64)
    return out


def _window_apply(
    x: np.ndarray,
    w: int,
    reducer: Callable[..., Any],
    *,
    y: np.ndarray | None = None,
    current: np.ndarray | None = None,
    returns_tuple: int = 0,
    center: np.ndarray | None = None,
) -> np.ndarray | tuple[np.ndarray, ...]:
    """Apply ``reducer(values(Tv,w), [yval], [ctx])`` over valid windows.

    Values are gathered from each symbol's last ``w`` valid observations ending
    at every valid cell (with at least ``w`` observations available).
    """
    if returns_tuple:
        outs = tuple(
            np.full(x.shape, np.nan, dtype=np.float64) for _ in range(returns_tuple)
        )
    else:
        outs = np.full(x.shape, np.nan, dtype=np.float64)
    if w <= 0:
        return outs
    t, cols = x.shape
    if t < w:
        return outs
    chunk = _chunk_size(t, w)
    for c0 in range(0, cols, chunk):
        c1 = min(c0 + chunk, cols)
        xc = x[:, c0:c1]
        valid = np.isfinite(xc)
        yc = None
        if y is not None:
            yc = y[:, c0:c1]
            valid &= np.isfinite(yc)
        counts, ord_rows = _obs_counts_and_rows(valid)
        tv, cv = np.nonzero(valid)
        if not len(tv):
            continue
        k = counts[tv, cv]
        ok = k >= w
        if not ok.any():
            continue
        tvo, cvo, ko = tv[ok], cv[ok], k[ok]
        start_ord = ko - w + 1
        ords = start_ord[:, None] + np.arange(w, dtype=np.int32)[None, :]
        rows = ord_rows[ords, cvo[:, None]]
        vals = xc[rows, cvo[:, None]].astype(np.float64, copy=False)
        yvals = yc[rows, cvo[:, None]].astype(np.float64, copy=False) if yc is not None else None
        cur = None
        if current is not None:
            cur = current[:, c0:c1][tvo, cvo]
        cen = None
        if center is not None:
            cen = center[:, c0:c1][tvo, cvo]
        res = reducer(vals, yvals, cur, cen)
        if returns_tuple:
            for o, rvals in zip(outs, res, strict=True):
                o[tvo, c0 + cvo] = rvals.astype(np.float64)
        else:
            outs[tvo, c0 + cvo] = res.astype(np.float64)
    return outs


# ---------------------------------------------------------------------------
# NumPy evaluator
# ---------------------------------------------------------------------------


class FactorEvaluatorNP:
    def __init__(
        self,
        variables: dict[str, np.ndarray],
        *,
        universe_mask: np.ndarray | None = None,
        cache_size: int = 64,
        factor_dictionary: bool = False,
        full_history: bool = False,
    ):
        self.vars: dict[str, np.ndarray] = {
            k.lower(): v for k, v in variables.items()
        }
        self.template = next(iter(self.vars.values()))
        self.universe_mask = universe_mask
        self.factor_dictionary = factor_dictionary
        self.full_history = full_history
        # The dictionary already selects its universe before formula slicing.
        # A first-day listing can have a price without a valid return.
        self._z_valid_cols: np.ndarray | None = None
        ret = self.vars.get("ret")
        if (
            not factor_dictionary
            and isinstance(ret, np.ndarray)
            and ret.ndim == 2
            and ret.shape[1] == self.template.shape[1]
        ):
            keep = np.isfinite(ret).any(axis=0)
            if not keep.all():
                self._z_valid_cols = keep
        self.cache_size = cache_size
        self._cache: dict[Any, Any] = {}
        self._cache_order: list[Any] = []

    # ---- cache ----
    def _cache_get(self, key: Any) -> Any:
        if key in self._cache:
            self._cache_order.remove(key)
            self._cache_order.append(key)
            return self._cache[key]
        return None

    def _cache_put(self, key: Any, val: Any) -> Any:
        if self.cache_size <= 0:
            return val
        if key in self._cache:
            return val
        self._cache[key] = val
        self._cache_order.append(key)
        if len(self._cache_order) > self.cache_size:
            old = self._cache_order.pop(0)
            self._cache.pop(old, None)
        return val

    # ---- eval ----
    def evaluate(self, expr_or_ast: Any) -> Any:
        ast = compile_formula(expr_or_ast) if isinstance(expr_or_ast, str) else expr_or_ast
        return self._eval(ast)

    def _eval(self, node: Any) -> Any:
        kind = node[0]
        if kind == "num":
            return float(node[1])
        if kind == "var":
            key = node[1].lower()
            if key not in self.vars:
                raise KeyError(f"unknown variable {node[1]!r}")
            return self.vars[key]
        if kind == "unary":
            op, a = node[1], self._eval(node[2])
            if op == "-":
                return -a
            if op == "+":
                return a
            if op == "!":
                return ~np.asarray(a, dtype=bool)
            raise ValueError(op)
        if kind == "bin":
            op, a, b = node[1], self._eval(node[2]), self._eval(node[3])
            if op == "+":
                return self._binop(a, b, np.add)
            if op == "-":
                return self._binop(a, b, np.subtract)
            if op == "*":
                return self._binop(a, b, np.multiply)
            if op == "/":
                with np.errstate(divide="ignore", invalid="ignore"):
                    return self._binop(a, b, np.divide)
            if op in {">", "<", ">=", "<=", "==", "!="}:
                return self._compare(op, a, b)
            if op == "&&":
                return np.asarray(a, dtype=bool) & np.asarray(b, dtype=bool)
            if op == "||":
                return np.asarray(a, dtype=bool) | np.asarray(b, dtype=bool)
            raise ValueError(op)
        if kind == "cond":
            cond = self._eval(node[1])
            a = self._eval(node[2])
            b = self._eval(node[3])
            return self._if(cond, a, b)
        if kind == "attr":
            base = self._eval(node[1])
            return getattr(base, node[2])
        if kind == "call":
            fname = node[1]
            args = [self._eval(a) for a in node[2]]
            if fname in _CACHEABLE:
                hit = self._cache_get(node)
                if hit is not None:
                    return hit
                res = self._call_uncached(fname, args)
                self._cache_put(node, res)
                return res
            return self._call_uncached(fname, args)
        raise ValueError(kind)

    def _binop(self, a: Any, b: Any, fn: Callable) -> Any:
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            res = fn(a, b)
            if res.ndim == 2:
                return res.astype(np.float64, copy=False) if res.dtype != np.bool_ else res
            return res
        return fn(a, b)

    def _compare(self, op: str, a: Any, b: Any) -> Any:
        if op == ">":
            return a > b
        if op == "<":
            return a < b
        if op == ">=":
            return a >= b
        if op == "<=":
            return a <= b
        if op == "==":
            return a == b
        if op == "!=":
            return a != b
        raise ValueError(op)

    def _if(self, cond: Any, a: Any, b: Any) -> Any:
        if isinstance(cond, bool) or np.isscalar(cond):
            return a if cond else b
        c = (
            np.nan_to_num(cond.astype(np.float64), nan=0.0).astype(bool)
            if cond.dtype != np.bool_
            else cond
        )
        out = np.where(c, a, b)
        if isinstance(out, np.ndarray) and out.dtype.kind == "f":
            out = out.astype(np.float64, copy=False)
        return out

    def _call(self, fname: str, args: list[Any]) -> Any:
        return self._call_uncached(fname, args)

    def _if(self, cond: Any, a: Any, b: Any) -> Any:
        if isinstance(cond, bool) or np.isscalar(cond):
            return a if cond else b
        c = np.nan_to_num(cond.astype(np.float64), nan=0.0).astype(bool) if cond.dtype != np.bool_ else cond
        out = np.where(c, a, b)
        if isinstance(out, np.ndarray) and out.dtype.kind == "f":
            out = out.astype(np.float64, copy=False)
        return out

    def _call_uncached(self, fname: str, args: list[Any]) -> Any:
        aliases = {
            "ts_argmax": "tsargmax",
            "ts_argmin": "tsargmin",
            "ts_rank": "tsrank",
            "decay_linear": "decay",
            "decaylinear": "decay",
            "signed_power": "signedpower",
            "signedpower": "signedpower",
            "coviance": "cov",
            "covariance": "cov",
            "ts_min": "tsmin",
            "ts_max": "tsmax",
            "ts_sum": "tssum",
            "winsor_z": "winsor_z",
        }
        f = aliases.get(fname, fname)
        if f == "abs":
            return np.abs(args[0])
        if f in {"log", "ln"}:
            x = np.asarray(args[0], dtype=np.float64)
            with np.errstate(divide="ignore", invalid="ignore"):
                out = np.log(x).astype(np.float64)
            return np.where(x > 0, out, np.nan)
        if f == "sqrt":
            x = np.asarray(args[0], dtype=np.float64)
            with np.errstate(invalid="ignore"):
                out = np.sqrt(np.maximum(x, 0)).astype(np.float64)
            return np.where(x >= 0, out, np.nan)
        if f == "power":
            x = np.asarray(args[0], dtype=np.float64)
            p = float(args[1])
            if p.is_integer():
                return np.power(x, p, dtype=np.float64)
            with np.errstate(invalid="ignore"):
                return np.where(x >= 0, np.power(np.maximum(x, 0), p), np.nan).astype(np.float64)
        if f == "signedpower":
            x = np.asarray(args[0], dtype=np.float64)
            p = float(args[1])
            return (np.sign(x) * np.power(np.abs(x), p)).astype(np.float64)
        if f == "sign":
            return np.sign(args[0]).astype(np.float64)
        if f == "max2":
            return np.maximum(args[0], args[1]).astype(np.float64)
        if f == "min2":
            return np.minimum(args[0], args[1]).astype(np.float64)
        if f == "greater":
            a, b = args[0], args[1]
            res = np.where(a > b, a, 0.0)
            return res.astype(np.float64, copy=False) if isinstance(res, np.ndarray) else res
        if f == "and":
            out = np.asarray(args[0], dtype=bool)
            for a in args[1:]:
                out = out & np.asarray(a, dtype=bool)
            return out
        if f == "if":
            cond = args[0]
            if isinstance(cond, np.ndarray) and cond.dtype != np.bool_:
                cond = np.nan_to_num(cond.astype(np.float64), nan=0.0).astype(bool)
            return np.where(cond, args[1], args[2]).astype(np.float64)
        if f in {"ref", "delay"}:
            return obs_shift(np.asarray(args[0], dtype=np.float64), _win(args[1]))
        if f == "delta":
            x = np.asarray(args[0], dtype=np.float64)
            n = _win(args[1])
            return (x - obs_shift(x, n)).astype(np.float64)
        if f == "sum":
            x = np.asarray(args[0], dtype=np.float64)
            w = _win(args[1])
            return _cumsum_rolling(x, w, "sum", min_periods=_mp(w))
        if f == "mean":
            x = np.asarray(args[0], dtype=np.float64)
            w = _win(args[1])
            if self.factor_dictionary:
                # pandas keeps separate compensation for additions/removals.
                # This matters for comparisons at the moving average.
                return _pd_rolling(x, w, "mean", min_periods=_mp(w))
            return _cumsum_rolling(x, w, "mean", min_periods=_mp(w))
        if f in {"std", "stddev"}:
            x = np.asarray(args[0], dtype=np.float64)
            w = _win(args[1])
            return _cumsum_rolling(x, w, "std", min_periods=_mp2(w), ddof=1)
        if f in {"corr", "correlation"}:
            x = np.asarray(args[0], dtype=np.float64)
            y = np.asarray(args[1], dtype=np.float64)
            w = _win(args[2])
            return _stable_pair_rolling(
                x, y, w, "corr", min_periods=_mp2(w),
                ddof=1 if self.factor_dictionary else 0,
                use_shifted=not self.full_history,
            )
        if f == "cov":
            x = np.asarray(args[0], dtype=np.float64)
            y = np.asarray(args[1], dtype=np.float64)
            w = _win(args[2])
            return _cumsum_rolling(x, w, "cov", y=y, min_periods=_mp2(w), ddof=1)
        if f == "max":
            x = np.asarray(args[0], dtype=np.float64)
            if isinstance(args[1], np.ndarray):
                return np.maximum(x, np.asarray(args[1], dtype=np.float64))
            w = _win(args[1])
            return _pd_rolling(x, w, "max", min_periods=_mp(w))
        if f == "min":
            x = np.asarray(args[0], dtype=np.float64)
            if isinstance(args[1], np.ndarray):
                return np.minimum(x, np.asarray(args[1], dtype=np.float64))
            w = _win(args[1])
            return _pd_rolling(x, w, "min", min_periods=_mp(w))
        if f in {"decay", "decaylinear"}:
            x = np.asarray(args[0], dtype=np.float64)
            w = _win(args[1])
            wt = np.arange(1, w + 1, dtype=np.float64)
            mp = _mp(w)
            def decay_fn(v, valid):
                vv = np.where(valid, v, 0.0)
                cnt = valid.sum(axis=2)
                wsum = np.where(valid, wt, 0.0).sum(axis=2)
                with np.errstate(divide="ignore", invalid="ignore"):
                    out = (vv @ wt) / wsum
                return np.where((cnt >= mp) & (wsum > 0), out, np.nan).astype(np.float64)
            return _sliding_op(x, w, decay_fn, full=False, min_periods=mp)
        if f in {"tsrank", "pricerank"}:
            x = np.asarray(args[0], dtype=np.float64)
            w = _win(args[1])
            return _pd_rolling(x, w, "rank", min_periods=_mp(w))
        if f in {"tsargmax", "idxmax"}:
            x = np.asarray(args[0], dtype=np.float64)
            w = _win(args[1])
            return _sliding_op(x, w, lambda v, valid: np.nanargmax(np.where(valid, v, -np.inf), axis=2).astype(np.float64), full=True)
        if f in {"tsargmin", "idxmin"}:
            x = np.asarray(args[0], dtype=np.float64)
            w = _win(args[1])
            return _sliding_op(x, w, lambda v, valid: np.nanargmin(np.where(valid, v, np.inf), axis=2).astype(np.float64), full=True)
        if f == "highday":
            x = np.asarray(args[0], dtype=np.float64)
            w = _win(args[1])
            return _sliding_op(x, w, lambda v, valid: (w - 1 - np.nanargmax(np.where(valid, v, -np.inf), axis=2)).astype(np.float64), full=True)
        if f == "lowday":
            x = np.asarray(args[0], dtype=np.float64)
            w = _win(args[1])
            return _sliding_op(x, w, lambda v, valid: (w - 1 - np.nanargmin(np.where(valid, v, np.inf), axis=2)).astype(np.float64), full=True)
        if f in {"qtl", "quantile"}:
            x = np.asarray(args[0], dtype=np.float64)
            w = _win(args[1])
            q = float(args[2])
            # Official QTL uses the same floor(w/2)+1 minimum observations as
            # the other rolling operators (not a full-window requirement).
            return _pd_rolling(x, w, "quantile", min_periods=_mp(w), q=q)
        if f == "reg":
            return self._reg(np.asarray(args[0], dtype=np.float64), _win(args[1]))
        if f == "resi":
            return self._reg(np.asarray(args[0], dtype=np.float64), _win(args[1])).resid
        if f in {"ema_span", "ema"}:
            x = np.asarray(args[0], dtype=np.float64)
            span = float(args[1])
            alpha = 2.0 / (span + 1.0)
            return _obs_ewm(x, alpha)
        if f == "sma":
            x = np.asarray(args[0], dtype=np.float64)
            n = float(args[1])
            m = float(args[2])
            return _obs_ewm(x, m / n)
        if f in {"r", "rank"}:
            if f == "rank" and len(args) >= 2:
                x = np.asarray(args[0], dtype=np.float64)
                return _pd_rolling(x, _win(args[1]), "rank", min_periods=_mp(_win(args[1])))
            return self._rank_pct(args[0])
        if f == "z":
            return self._zscore(args[0])
        if f == "winsor_z":
            x = np.asarray(args[0], dtype=np.float64)
            p = float(args[1]) if len(args) > 1 else 0.01
            return self._winsor_z(x, p)
        if f == "scale":
            x = np.asarray(args[0], dtype=np.float64)
            k = float(args[1]) if len(args) > 1 else 1.0
            values = x
            if self.universe_mask is not None:
                # Removing inactive columns before the reduction preserves
                # the summation order of a compact panel. NaN padding changes
                # floating-point ties in the following cross-sectional rank.
                x = np.where(self.universe_mask, x, np.nan)
                active = np.broadcast_to(self.universe_mask, x.shape).any(axis=0)
                values = np.ascontiguousarray(x[:, active])
            s = np.nansum(np.abs(values), axis=1, keepdims=True)
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.where(s > 0, x / s * k, np.nan).astype(np.float64)
        if f in {"tsmin", "tsmax", "tssum"}:
            x = np.asarray(args[0], dtype=np.float64)
            w = _win(args[1])
            if f == "tsmin":
                return _pd_rolling(x, w, "min", min_periods=_mp(w))
            if f == "tsmax":
                return _pd_rolling(x, w, "max", min_periods=_mp(w))
            return _cumsum_rolling(x, w, "sum", min_periods=_mp(w))
        if f == "count":
            cond = np.asarray(args[0])
            w = _win(args[1])
            arr = np.nan_to_num(cond.astype(np.float64), nan=0.0)
            return _cumsum_rolling(arr, w, "sum", min_periods=_mp(w))
        if f == "sumif":
            x = np.asarray(args[0], dtype=np.float64)
            w = _win(args[1])
            cond = np.asarray(args[2], dtype=bool)
            arr = np.where(cond & np.isfinite(x), x, 0.0)
            return _cumsum_rolling(arr, w, "sum", min_periods=_mp(w))
        if f == "vosc":
            vol = np.asarray(args[0], dtype=np.float64)
            short = _win(args[1])
            long = _win(args[2])
            ms = _cumsum_rolling(vol, short, "mean", min_periods=_mp(short))
            ml = _cumsum_rolling(vol, long, "mean", min_periods=_mp(long))
            return ((ms - ml) / (ml + 1e-12) * 100.0).astype(np.float64)
        if f == "ar":
            if len(args) < 5:
                raise ValueError("AR needs 5 args")
            opn, cls, high, low, n = (
                np.asarray(args[0], dtype=np.float64),
                np.asarray(args[1], dtype=np.float64),
                np.asarray(args[2], dtype=np.float64),
                np.asarray(args[3], dtype=np.float64),
                _win(args[4]),
            )
            num = _cumsum_rolling((high - opn).astype(np.float64), n, "sum", min_periods=_mp(n))
            den = _cumsum_rolling((opn - low).astype(np.float64), n, "sum", min_periods=_mp(n))
            return (num / (den + 1e-12) * 100).astype(np.float64)
        if f == "br":
            opn, cls, high, low, n = (
                np.asarray(args[0], dtype=np.float64),
                np.asarray(args[1], dtype=np.float64),
                np.asarray(args[2], dtype=np.float64),
                np.asarray(args[3], dtype=np.float64),
                _win(args[4]),
            )
            prev = obs_shift(cls, 1)
            num = _cumsum_rolling(np.maximum(high - prev, 0).astype(np.float64), n, "sum", min_periods=_mp(n))
            den = _cumsum_rolling(np.maximum(prev - low, 0).astype(np.float64), n, "sum", min_periods=_mp(n))
            return (num / (den + 1e-12) * 100).astype(np.float64)
        if f == "psy":
            x = np.asarray(args[0], dtype=np.float64)
            n = _win(args[1])
            prev = obs_shift(x, 1)
            # NaN comparisons are false and count as zero in the rolling sum.
            up = (x > prev).astype(np.float64)
            return (_cumsum_rolling(up, n, "sum", min_periods=n) / n * 100).astype(np.float64)
        if f == "psyma":
            x = np.asarray(args[0], dtype=np.float64)
            n, m = _win(args[1]), _win(args[2])
            prev = obs_shift(x, 1)
            up = (x > prev).astype(np.float64)
            psy = _cumsum_rolling(up, n, "sum", min_periods=n) / n * 100
            span = 2.0 / (m + 1.0)
            return _obs_ewm(psy.astype(np.float64), span)
        if f == "cci":
            cls, high, low, n = (
                np.asarray(args[0], dtype=np.float64),
                np.asarray(args[1], dtype=np.float64),
                np.asarray(args[2], dtype=np.float64),
                _win(args[3]),
            )
            typ = ((high + low + cls) / 3.0).astype(np.float64)
            # A tiny difference in the rolling center survives the subtraction
            # when today's typical price is almost exactly the mean.
            ma = (
                _pd_rolling(typ, n, "mean", min_periods=n)
                if self.factor_dictionary and self.full_history
                else _cumsum_rolling(typ, n, "mean", min_periods=n)
            )
            t, cols = typ.shape
            out = np.full((t, cols), np.nan, dtype=np.float64)
            chunk = max(1, min(128, int(2_000_000 / max(1, t * n))))
            for c0 in range(0, cols, chunk):
                c1 = min(c0 + chunk, cols)
                v = np.lib.stride_tricks.sliding_window_view(typ[:, c0:c1], n, axis=0)
                valid = np.isfinite(v)
                ok = valid.all(axis=2)
                cur = typ[n - 1 :, c0:c1]
                cen = ma[n - 1 :, c0:c1]
                md = np.abs(v - cen[:, :, None]).mean(axis=2)
                with np.errstate(divide="ignore", invalid="ignore"):
                    res = (cur - cen) / (0.015 * md)
                out[n - 1 :, c0:c1] = np.where(ok & np.isfinite(cen), res, np.nan).astype(np.float64)
            return out
        if f == "mass":
            high, low, n1, n2 = (
                np.asarray(args[0], dtype=np.float64),
                np.asarray(args[1], dtype=np.float64),
                _win(args[2]),
                _win(args[3]),
            )
            hl = (high - low).astype(np.float64)
            # Nested EWM on the filled series, then discard rows where the raw
            # high/low observation is missing.
            alpha = 2.0 / (n1 + 1.0)
            e1 = _obs_ewm(hl, alpha)
            e2 = _obs_ewm(e1, alpha)
            # MASS uses the unshifted second EMA. Adding epsilon can change
            # the final float32 value even on a nonzero trading range.
            denominator = (
                np.where(e2 != 0, e2, np.nan) if self.factor_dictionary
                else e2 + 1e-12
            )
            ratio = np.where(np.isfinite(hl), e1 / denominator, np.nan)
            return _cumsum_rolling(ratio, n2, "sum", min_periods=_mp(n2))
        if f == "maemv":
            # QuantDB's MAEMV(high, low, volume, n, m) resolves to
            # MA(EMA_SPAN(high - low, n), m) on the ETF panel.
            high = np.asarray(args[0], dtype=np.float64)
            low = np.asarray(args[1], dtype=np.float64)
            n = _win(args[3])
            m = _win(args[4])
            hl = (high - low).astype(np.float64)
            inner = _obs_ewm(hl, 2.0 / (n + 1.0))
            return _pd_rolling(inner, m, "mean", min_periods=_mp(m))
        if f in {"pdi", "mdi"}:
            # TDXGS PDI/MDI: SMA(X, n, m) uses alpha = m / n (Chinese SMA),
            # and MAX over true-range components ignores missing values
            # (np.fmax), matching the official ETF engine.
            cls = np.asarray(args[0], dtype=np.float64)
            high = np.asarray(args[1], dtype=np.float64)
            low = np.asarray(args[2], dtype=np.float64)
            n = _win(args[3])
            m = _win(args[4])
            prev_c = np.full_like(cls, np.nan)
            prev_c[1:] = cls[:-1]
            prev_h = np.full_like(high, np.nan)
            prev_h[1:] = high[:-1]
            prev_l = np.full_like(low, np.nan)
            prev_l[1:] = low[:-1]
            tr = np.fmax.reduce(
                [high - low, np.abs(high - prev_c), np.abs(low - prev_c)]
            ).astype(np.float64)
            hd = high - prev_h
            ld = prev_l - low
            if f == "pdi":
                raw = np.where(
                    np.isfinite(hd) & np.isfinite(ld) & (hd > 0) & (hd > ld),
                    hd,
                    0.0,
                )
            else:
                raw = np.where(
                    np.isfinite(hd) & np.isfinite(ld) & (ld > 0) & (ld > hd),
                    ld,
                    0.0,
                )
            alpha = float(m) / float(n)
            num = _obs_ewm(raw.astype(np.float64), alpha)
            den = _obs_ewm(tr, alpha)
            with np.errstate(divide="ignore", invalid="ignore"):
                return (100.0 * num / den).astype(np.float64)
        if f == "aroonup":
            x = np.asarray(args[0], dtype=np.float64)
            n = _win(args[1])
            hd = _sliding_op(
                x,
                n,
                lambda v, valid: (n - 1 - np.nanargmax(np.where(valid, v, -np.inf), axis=2)).astype(np.float64),
                full=True,
            )
            return ((n - hd) / n * 100).astype(np.float64)
        if f == "boll_dn":
            x = np.asarray(args[0], dtype=np.float64)
            n, p = _win(args[1]), float(args[2])
            ma = _cumsum_rolling(x, n, "mean", min_periods=_mp(n))
            sd = _cumsum_rolling(x, n, "std", min_periods=max(2, _mp(n)), ddof=1)
            return (ma - p * sd).astype(np.float64)
        if f == "pricerank":
            x = np.asarray(args[0], dtype=np.float64)
            n = _win(args[1])
            return _pd_rolling(x, n, "rank", min_periods=_mp(n))
        if f == "ols_slope":
            x = np.asarray(args[0], dtype=np.float64)
            w = _win(args[1])
            return self._reg(x, w).slope
        if f == "skew":
            x = np.asarray(args[0], dtype=np.float64)
            w = _win(args[1])
            import pandas as pd

            return (
                pd.DataFrame(x)
                .rolling(w, min_periods=w)
                .skew()
                .to_numpy(dtype=np.float64)
            )
        if f in {"ma", "moving_average"}:
            x = np.asarray(args[0], dtype=np.float64)
            w = _win(args[1])
            return _cumsum_rolling(x, w, "mean", min_periods=w)
        raise KeyError(f"unknown formula function {fname!r}")

    # ---- cross-section ----
    def _rank_pct(self, x: Any) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x[:, None]
        t, n = x.shape
        out = np.full((t, n), np.nan, dtype=np.float64)
        if self.universe_mask is not None:
            x = np.where(self.universe_mask, x, np.nan)
        # Process all rows in a vectorized sort; adjust tie groups to average ranks.
        valid = np.isfinite(x)
        nvalid = valid.sum(axis=1)
        xf = np.where(valid, x, np.inf)
        order = np.argsort(xf, axis=1, kind="stable")
        sv = np.take_along_axis(xf, order, axis=1)
        idx = np.arange(n, dtype=np.float64)[None, :]
        new_group = np.ones((t, n), dtype=bool)
        if n > 1:
            new_group[:, 1:] = sv[:, 1:] != sv[:, :-1]
        start = np.maximum.accumulate(np.where(new_group, idx, 0.0), axis=1)
        next_new = np.ones((t, n), dtype=bool)
        if n > 1:
            next_new[:, :-1] = new_group[:, 1:]
        end_init = np.where(next_new, idx, float(n - 1))
        end = np.minimum.accumulate(end_init[:, ::-1], axis=1)[:, ::-1]
        avg_rank = (start + end) * 0.5 + 1.0
        with np.errstate(divide="ignore", invalid="ignore"):
            pct = avg_rank / np.maximum(nvalid[:, None], 1).astype(np.float64)
        # invalid entries (within each row beyond nvalid) get NaN
        pos_rank = np.empty_like(pct)
        np.put_along_axis(pos_rank, order, pct, axis=1)
        out = np.where(valid, pos_rank, np.nan).astype(np.float64)
        return out

    def _zscore(self, x: Any) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x[:, None]
        if self.universe_mask is not None:
            x = np.where(self.universe_mask, x, np.nan)
        if self._z_valid_cols is not None:
            x = np.where(self._z_valid_cols[None, :], x, np.nan)
        with np.errstate(invalid="ignore"):
            mu = np.nanmean(x, axis=1, keepdims=True)
            sd = np.nanstd(x, axis=1, ddof=1, keepdims=True)
            return np.where(sd > 0, (x - mu) / sd, np.nan).astype(np.float64)

    def _winsor_z(self, x: np.ndarray, p: float) -> np.ndarray:
        x = x.astype(np.float64, copy=True)
        if self.universe_mask is not None:
            x = np.where(self.universe_mask, x, np.nan)
        t, n = x.shape
        lo = np.nanquantile(x, p, axis=1, keepdims=True)
        hi = np.nanquantile(x, 1 - p, axis=1, keepdims=True)
        clipped = np.clip(x, lo, hi)
        return self._zscore(clipped)

    # ---- misc rolling helpers ----
    def _window_tsrank(self, x: np.ndarray, w: int) -> np.ndarray:
        return _pd_rolling(x, w, "rank", min_periods=_mp(w))

    def _reg(self, x: np.ndarray, w: int) -> _RegNP:
        if w <= 1 or x.shape[0] < w:
            nan = np.full(x.shape, np.nan, dtype=np.float64)
            return _RegNP(nan, nan.copy(), nan.copy())
        Xv = np.arange(1, w + 1, dtype=np.float64)
        sx, sxx = Xv.sum(), (Xv * Xv).sum()
        denom = w * sxx - sx * sx
        t, n = x.shape
        outs = [np.full(x.shape, np.nan, dtype=np.float64) for _ in range(3)]
        chunk = max(1, min(128, int(2_000_000 / max(1, t * w))))
        for c0 in range(0, n, chunk):
            c1 = min(c0 + chunk, n)
            view = np.lib.stride_tricks.sliding_window_view(x[:, c0:c1], w, axis=0)
            ok = np.isfinite(view).all(axis=2)
            v = view.astype(np.float64, copy=False)
            sy = v.sum(axis=2)
            syy = (v * v).sum(axis=2)
            sxy = v @ Xv
            slope = (w * sxy - sx * sy) / denom
            intercept = (sy - slope * sx) / w
            with np.errstate(divide="ignore", invalid="ignore"):
                rsqr = (w * sxy - sx * sy) ** 2 / (denom * (w * syy - sy * sy))
            resid = v[:, :, -1] - (intercept + slope * w)
            for o, arr in zip(outs, (slope, rsqr, resid), strict=True):
                o[w - 1 :, c0:c1] = np.where(ok, arr, np.nan).astype(np.float64)
        return _RegNP(outs[0], outs[1], outs[2])


class _RegNP:
    __slots__ = ("slope", "rsqr", "resid")

    def __init__(self, slope: np.ndarray, rsqr: np.ndarray, resid: np.ndarray):
        self.slope = slope
        self.rsqr = rsqr
        self.resid = resid


def _obs_ewm(x: np.ndarray, alpha: float) -> np.ndarray:
    """Pandas-compatible EWM (adjust=False, ignore_na=False) in pure NumPy.

    Missing rows still advance the recursive state; when a new valid value
    arrives after a gap the stored weight is discounted by ``(1-alpha)**gap``
    before the update, matching ``pandas.Series.ewm(ignore_na=False)``.
    """
    x = np.asarray(x, dtype=np.float64)
    t, cols = x.shape
    out = np.full((t, cols), np.nan, dtype=np.float64)
    if t == 0:
        return out
    avg = np.full(cols, np.nan, dtype=np.float64)
    wt = np.ones(cols, dtype=np.float64)
    started = np.zeros(cols, dtype=bool)
    a = float(alpha)
    decay = 1.0 - a
    cur = x[0]
    valid = ~np.isnan(cur)
    if valid.any():
        avg[valid] = cur[valid]
        started[valid] = True
    out[0] = np.where(started, avg, np.nan)
    for i in range(1, t):
        cur = x[i]
        valid = ~np.isnan(cur)
        if started.any():
            wt[started] *= decay
            upd = started & valid
            if upd.any():
                idx = np.flatnonzero(upd)
                neq_idx = idx[avg[idx] != cur[idx]]
                if len(neq_idx):
                    avg[neq_idx] = (
                        wt[neq_idx] * avg[neq_idx] + a * cur[neq_idx]
                    ) / (wt[neq_idx] + a)
                wt[idx] = 1.0
        first = ~started & valid
        if first.any():
            avg[first] = cur[first]
            wt[first] = 1.0
            started[first] = True
        out[i] = np.where(started, avg, np.nan)
    return out


_CACHEABLE = {
    "sum", "mean", "std", "stddev", "corr", "correlation", "cov", "max", "min",
    "decay", "decaylinear", "tsrank", "tsargmax", "tsargmin", "idxmax", "idxmin",
    "highday", "lowday", "qtl", "quantile", "reg", "resi", "ema_span", "ema",
    "sma", "ar", "br", "psy", "psyma", "cci", "mass", "aroonup", "boll_dn",
    "pricerank", "ref", "delay", "delta", "z", "winsor_z",
    "ols_slope", "skew", "ma", "tsmin", "tsmax", "vosc", "atr", "maemv",
    "pdi", "mdi", "count",
}


def _win(v: Any) -> int:
    """QuantDB rounds decimal window parameters to the nearest integer."""
    return int(round(float(v)))


def _mp(w: int) -> int:
    """Official QuantDB formula engine requires floor(w/2)+1 valid obs."""
    return max(1, w // 2 + 1)


def _mp2(w: int) -> int:
    return max(2, w // 2 + 1)
