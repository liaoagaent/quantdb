"""Reference arithmetic for daily L2 moments and two-column regressions."""

import ctypes
import hashlib
import math
import os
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


_SDK_SHA256 = "ff995ea3af81fa04506421831e303d3db776bdb7bbe9e6087af8859975fcbfe0"


def _sdk_power(path: Path):
    """Use only the calibrated x64 SDK build, without changing global FP flags."""
    try:
        if not path.is_absolute() or not path.is_file():
            return None
        if hashlib.sha256(path.read_bytes()).hexdigest() != _SDK_SHA256:
            return None
        lib = ctypes.CDLL(str(path), winmode=0x800)  # System32 dependencies only
        if lib._get_FMA3_enable():
            return lib.pow
    except (OSError, AttributeError):
        pass
    return None


def _load_power():
    """Keep the existing fallbacks on machines without the calibrated SDK."""
    if sys.platform == "win32":
        base = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
        op = _sdk_power(
            base / "Windows Kits/10/Redist/10.0.22621.0/ucrt/DLLs/x64/ucrtbase.dll"
        )
        runtime = "ucrtbase-10.0.22621.5040-x64-fma3"
        if op is None:
            try:
                op = ctypes.CDLL("msvcr120.dll", winmode=0x800).pow  # System32
                runtime = "msvcr120"
            except (AttributeError, OSError):
                pass
        if op is not None:
            op.argtypes = [ctypes.c_double, ctypes.c_double]
            op.restype = ctypes.c_double
            return op, runtime
    return math.pow, "math.pow"


_power, POWER_RUNTIME = _load_power()


def realized_moments(returns, rv):
    """Use scalar powers before summing the five-minute returns."""
    if not rv > 0:
        return np.nan, np.nan
    r = np.asarray(returns, dtype=np.float64)
    n = len(r)
    if _power is math.pow:
        s3, s4 = (r**3).sum(), (r**4).sum()
    else:
        s3 = np.fromiter((_power(x, 3) for x in r), float, count=n).sum()
        s4 = np.fromiter((_power(x, 4) for x in r), float, count=n).sum()
    return float(math.sqrt(n) * s3 / _power(rv, 1.5)), float(n * s4 / _power(rv, 2))


def volume_moments(values, *, kurtosis=True):
    """Adjusted sample skewness and excess kurtosis of share counts.

    Keep the array products separate from scalar powers. Squaring the sum
    by multiplication changes the last bit on some inputs.
    """
    v = np.asarray(values, dtype=np.float64)
    missing = np.isnan(v)
    n = len(v) - int(missing.sum())
    if n < 3:
        return np.nan, np.nan
    if missing.any():
        v = np.where(missing, 0.0, v)
    d = v - v.sum() / n
    d[missing] = 0.0
    d2 = d * d
    m2 = d2.sum()
    eps = np.finfo(float).eps * np.abs(v).max()
    if m2 <= eps**2 * n:
        return 0.0, 0.0 if kurtosis and n >= 4 else np.nan
    m3 = (d2 * d).sum()
    if abs(m3) < eps**3 * n:
        m3 = 0.0
    skew = n * _power(n - 1, 0.5) / (n - 2) * (m3 / _power(m2, 1.5))
    if not kurtosis or n < 4:
        return float(skew), np.nan
    m4 = (d2 * d2).sum()
    if m4 < eps**4 * n:
        m4 = 0.0
    num = n * (n + 1) * (n - 1) * m4
    den = (n - 2) * (n - 3) * _power(m2, 2)
    adj = 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))
    return float(skew), float(num / den - adj)


def _load_native():
    """Optional local build of moments.rs for long tick series."""
    suffix = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    path = Path(__file__).resolve().with_name("_moments" + suffix)
    if not path.is_file():
        return None, None
    try:
        lib = ctypes.CDLL(str(path))
        op = lib.l2_products_v1
    except (AttributeError, OSError) as exc:
        warnings.warn(
            f"Using Python L2 reductions, cannot load {path}: {exc}", stacklevel=2
        )
        return None, None
    op.argtypes = [
        np.ctypeslib.ndpointer(np.float64, ndim=2, flags="C_CONTIGUOUS"),
        ctypes.c_size_t,
        np.ctypeslib.ndpointer(np.float64, shape=(3,)),
    ]
    op.restype = None
    axpy = getattr(lib, "l2_axpy_v1", None)
    if axpy is not None:
        vector = np.ctypeslib.ndpointer(np.float64, ndim=1, flags="C_CONTIGUOUS")
        axpy.argtypes = [ctypes.c_size_t, ctypes.c_double, vector, vector]
        axpy.restype = None
    return op, axpy


_native, _axpy = _load_native()


def _update_tail(x, scale, y):
    """Apply a Householder update with one rounding per element."""
    if x.shape != y.shape:
        raise ValueError("Householder vector and target must have the same shape")
    out = y.copy()
    if _axpy is not None:
        _axpy(len(out), scale, x, out)
    else:
        for i, a in enumerate(x):
            out[i] = _fma(a, scale, out[i])
    return out


def linear_slope(x, y):
    """Scaled least squares for an intercept and one predictor.

    Apply the two Householder reflectors explicitly. A generic least-squares
    driver may round the product before subtracting it in a reflector, even
    when the rest of the matrix update uses fused multiply-add.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError("Expected paired one-dimensional observations")
    if len(x) < 3 or np.ptp(x) == 0:
        return np.nan
    # With no price change the unique slope is +0. The signs of the two
    # SVD rotations can otherwise leave -0 in the serialized factor.
    if not y.any() and np.isfinite(x).all():
        return 0.0
    try:
        from scipy.linalg import blas, lapack, svd
    except ImportError:
        return float(np.polyfit(x, y, 1)[0])

    def project(vector, tau, target):
        dot = blas.dgemv(1.0, vector[:, None], target[1:], trans=1)[0]
        weight = dot + target[0]
        return _fma(-tau, weight, target[0]), -tau * weight

    # Keep this row-major for the column sums, as in a linear Vandermonde fit.
    design = np.vander(x, 2)
    scale = np.sqrt((design * design).sum(axis=0))
    a, b = np.asfortranarray(design / scale).T
    r00, first, tau = lapack.dlarfg(len(x), a[0], a[1:])
    r01, alpha = project(first, tau, b)
    tail = _update_tail(first, alpha, b[1:])
    r11, second, tau2 = lapack.dlarfg(len(tail), tail[0], tail[1:])
    y0, alpha = project(first, tau, y)
    y1, _ = project(second, tau2, _update_tail(first, alpha, y[1:]))

    # The triangular 2x2 remainder is already bidiagonal. Normalize before
    # its SVD and undo each scale separately, retaining the rotation order.
    inv = 1.0 / max(abs(r00), abs(r01), abs(r11))
    upper = np.array([[r00, r01], [0.0, r11]]) * inv
    u, s, vt = svd(upper, lapack_driver="gesvd")
    if s[1] <= len(x) * np.finfo(float).eps * s[0]:
        return float(np.polyfit(x, y, 1)[0])
    left = _fma(u[0, 0], y0, u[1, 0] * y1) * (1.0 / s[0])
    right = _fma(u[1, 1], y1, u[0, 1] * y0) * (1.0 / s[1])
    return float(_fma(vt[0, 0], left, vt[1, 0] * right) * inv / scale[0])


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
