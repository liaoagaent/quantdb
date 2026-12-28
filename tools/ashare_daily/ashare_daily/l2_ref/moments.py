"""Reference reduction order for the daily L2 correlation factors."""

import ctypes
import math
import sys
import warnings
from pathlib import Path

import numpy as np


def _load_fma():
    if hasattr(math, "fma"):
        return math.fma
    # Python < 3.13. Use the platform math library without an extra package.
    try:
        if sys.platform == "win32":
            lib = ctypes.CDLL("ucrtbase.dll", winmode=0x800)  # System32
        else:
            lib = ctypes.CDLL(None)
        op = lib.fma
        op.argtypes = [ctypes.c_double] * 3
        op.restype = ctypes.c_double
        return op
    except (AttributeError, OSError):
        from decimal import Decimal, localcontext

        def exact(a, b, c):
            with localcontext() as ctx:
                ctx.prec = 2200
                return float(Decimal(a).fma(Decimal(b), Decimal(c)))

        return exact


_fma = _load_fma()


def _load_native():
    """Optional local build of moments.rs for long tick series."""
    suffix = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    path = Path(__file__).resolve().with_name("_moments" + suffix)
    if not path.is_file():
        return None
    try:
        op = ctypes.CDLL(str(path)).l2_products_v1
    except (AttributeError, OSError) as exc:
        warnings.warn(
            f"Using Python L2 reductions, cannot load {path}: {exc}", stacklevel=2
        )
        return None
    op.argtypes = [
        np.ctypeslib.ndpointer(np.float64, ndim=2, flags="C_CONTIGUOUS"),
        ctypes.c_size_t,
        np.ctypeslib.ndpointer(np.float64, shape=(3,)),
    ]
    op.restype = None
    return op


_native = _load_native()


def _products(x, y):
    """Reproduce the three dot products of the centered 2xN input."""
    data = np.array([x, y], dtype=np.float64, order="C")
    n = data.shape[1]
    if n < 2 or not np.isfinite(data).all():
        return np.nan, np.nan, np.nan
    data -= data.mean(axis=1, keepdims=True)
    if _native is not None:
        products = np.empty(3)
        _native(data, n, products)
        return products.tolist()
    xs, ys = data.tolist()
    xx = xy = yy = 0.0
    i = 0
    # For a remainder between one and two blocks the reference reduction
    # balances the last two blocks, giving the first the odd element.
    while i < n:
        left = n - i
        size = 512 if left >= 1024 else (left + 1) // 2 if left > 512 else left
        sx = sxy = sy = 0.0
        for j in range(i, i + size):
            a, b = xs[j], ys[j]
            sx = _fma(a, a, sx)
            sxy = _fma(a, b, sxy)
            sy = _fma(b, b, sy)
        xx += sx
        xy += sxy
        yy += sy
        i += size
    return xx, xy, yy


def covariance(x, y):
    if len(x) < 2:
        return np.nan
    return _products(x, y)[1] * (1.0 / (len(x) - 1))


def correlation(x, y):
    """Two-series Pearson correlation with sequential fused products."""
    n = len(x)
    xx, xy, yy = _products(x, y)
    if not (xx > 0 and yy > 0):
        return np.nan
    # Match cov(ddof=1), then normalize by each standard deviation in turn.
    scale = 1.0 / (n - 1)
    r = xy * scale / math.sqrt(xx * scale) / math.sqrt(yy * scale)
    return min(1.0, max(-1.0, r))


def _dot(row, weighted):
    value = 0.0
    for a, b in zip(row, weighted, strict=True):
        value = _fma(a, b, value)
    return value


def depth_slope(prices, volumes):
    """Weighted sample covariance divided by unweighted level variance."""
    mask = (volumes > 0) & (prices > 0)
    counts = mask.sum(axis=1)
    levels = np.arange(1.0, prices.shape[1] + 1)
    slopes = np.full(len(prices), np.nan)
    # Compact each row before taking averages. Padding with zero weights
    # changes the reduction order for rows with missing price levels.
    for k in np.unique(counts[counts >= 2]):
        rows = counts == k
        valid = mask[rows]
        x = np.broadcast_to(levels, valid.shape)[valid].reshape(-1, k)
        y = prices[rows][valid].astype(float).reshape(-1, k)
        w = volumes[rows][valid].astype(float).reshape(-1, k)
        total = w.sum(axis=1)
        fact = total - (w * w).sum(axis=1) / total
        variance = x.var(axis=1)
        x -= ((x * w).sum(axis=1) / total)[:, None]
        y -= ((y * w).sum(axis=1) / total)[:, None]
        # np.cov(x, y, aweights=w)[0, 1] weights the second operand.
        dots = np.fromiter(map(_dot, x.tolist(), (y * w).tolist()), dtype=float)
        slopes[rows] = dots * (1.0 / fact) / variance
    values = slopes[np.isfinite(slopes)]
    if not len(values):
        return np.nan
    return float(np.clip(values, *np.percentile(values, [1, 99])).mean())
