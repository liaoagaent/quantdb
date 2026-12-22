"""Evaluate QuantDB V5 factor formula strings on wide (date x symbol) matrices.

The formula DSL comes from ``quantdb_factor_v5.V5_FIELDS`` (``formula`` column)
and uses a mixture of WorldQuant Alpha101/191, GTJA and Chinese technical
indicator syntax.  This module implements a small recursive-descent evaluator
that works on pandas DataFrames with dates as index and symbols as columns.
All time-series operators are strictly causal (no negative shifts).
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Tokenizer / parser
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(
    r"""
      (?P<WS>\s+)
    | (?P<NUM>\d+(?:\.\d*)?(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)
    | (?P<ID>\$?[A-Za-z_][A-Za-z0-9_]*)
    | (?P<OP><=|>=|==|!=|&&|\|\||[+\-*/(),?:.<>!])
    """,
    re.VERBOSE,
)

FORMULA_OVERRIDES: dict[str, str] = {
    # The upstream dictionary lost the ':' of the first ternary branch.
    "gtja_023": (
        "SMA(IF(CLOSE>DELAY(CLOSE,1), STD(CLOSE,20), 0),20,1) / ("
        "SMA(IF(CLOSE>DELAY(CLOSE,1), STD(CLOSE,20), 0),20,1) + "
        "SMA(IF(CLOSE<=DELAY(CLOSE,1), STD(CLOSE,20), 0),20,1))*100"
    ),
}


def _preprocess(expr: str) -> str:
    expr = expr.replace("−", "-").replace("×", "*").replace("（", "(").replace("）", ")")
    expr = expr.replace("STD(CLOSE:20)", "STD(CLOSE,20)")
    return expr.strip()


def tokenize(expr: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pos = 0
    while pos < len(expr):
        m = _TOKEN_RE.match(expr, pos)
        if not m:
            raise ValueError(f"cannot tokenize formula at {pos}: {expr[pos:pos+30]!r}")
        pos = m.end()
        kind = m.lastgroup
        if kind == "WS":
            continue
        val = m.group()
        if kind == "ID" and val.startswith("$"):
            val = val[1:]
        tokens.append((kind, val))
    tokens.append(("EOF", ""))
    return tokens


class _Parser:
    def __init__(self, tokens: list[tuple[str, str]]):
        self.tokens = tokens
        self.pos = 0

    def peek(self, offset: int = 0) -> tuple[str, str]:
        i = min(self.pos + offset, len(self.tokens) - 1)
        return self.tokens[i]

    def take(self, expected: str | None = None) -> tuple[str, str]:
        tok = self.tokens[self.pos]
        if expected is not None and tok[1] != expected and tok[0] != expected:
            raise ValueError(f"expected {expected!r}, got {tok!r}")
        self.pos += 1
        return tok

    def parse(self) -> Any:
        node = self.parse_expr()
        if self.peek()[0] != "EOF":
            raise ValueError(f"unexpected trailing token {self.peek()!r}")
        return node

    def parse_expr(self) -> Any:
        node = self.parse_or()
        if self.peek()[1] == "?":
            self.take("?")
            a = self.parse_expr()
            self.take(":")
            b = self.parse_expr()
            return ("cond", node, a, b)
        return node

    def parse_or(self) -> Any:
        node = self.parse_and()
        while True:
            kind, val = self.peek()
            if (kind == "OP" and val == "||") or (
                kind == "ID" and val.upper() == "OR"
            ):
                self.take()
                node = ("bin", "||", node, self.parse_and())
            else:
                return node

    def parse_and(self) -> Any:
        node = self.parse_cmp()
        while True:
            kind, val = self.peek()
            if (kind == "OP" and val == "&&") or (
                kind == "ID" and val.upper() == "AND"
            ):
                self.take()
                node = ("bin", "&&", node, self.parse_cmp())
            else:
                return node

    def parse_cmp(self) -> Any:
        node = self.parse_add()
        while self.peek()[0] == "OP" and self.peek()[1] in {
            ">",
            "<",
            ">=",
            "<=",
            "==",
            "!=",
        }:
            op = self.take()[1]
            node = ("bin", op, node, self.parse_add())
        return node

    def parse_add(self) -> Any:
        node = self.parse_mul()
        while self.peek()[0] == "OP" and self.peek()[1] in {"+", "-"}:
            op = self.take()[1]
            node = ("bin", op, node, self.parse_mul())
        return node

    def parse_mul(self) -> Any:
        node = self.parse_unary()
        while self.peek()[0] == "OP" and self.peek()[1] in {"*", "/"}:
            op = self.take()[1]
            node = ("bin", op, node, self.parse_unary())
        return node

    def parse_unary(self) -> Any:
        if self.peek()[0] == "OP" and self.peek()[1] in {"+", "-", "!"}:
            op = self.take()[1]
            return ("unary", op, self.parse_unary())
        return self.parse_postfix()

    def parse_postfix(self) -> Any:
        node = self.parse_primary()
        while self.peek()[1] == ".":
            self.take(".")
            attr_kind, attr = self.take()
            if attr_kind != "ID":
                raise ValueError(f"expected attribute name, got {attr!r}")
            node = ("attr", node, attr.lower())
        return node

    def parse_primary(self) -> Any:
        kind, val = self.peek()
        if kind == "NUM":
            self.take()
            if "." in val or "e" in val.lower():
                return ("num", float(val))
            return ("num", float(int(val)))
        if kind == "ID":
            self.take()
            if self.peek()[1] == "(":
                self.take("(")
                args: list[Any] = []
                if self.peek()[1] != ")":
                    while True:
                        args.append(self.parse_expr())
                        if self.peek()[1] == ",":
                            self.take(",")
                            continue
                        break
                self.take(")")
                return ("call", val.lower(), tuple(args))
            return ("var", val)
        if kind == "OP" and val == "(":
            self.take("(")
            node = self.parse_expr()
            self.take(")")
            return node
        raise ValueError(f"unexpected token {self.peek()!r}")


@lru_cache(maxsize=2048)
def compile_formula(expr: str) -> Any:
    patched = FORMULA_OVERRIDES.get(expr, expr)
    return _Parser(tokenize(_preprocess(patched))).parse()


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------


class RegResult:
    __slots__ = ("slope", "rsqr", "resid")

    def __init__(self, slope: pd.DataFrame, rsqr: pd.DataFrame, resid: pd.DataFrame):
        self.slope = slope
        self.rsqr = rsqr
        self.resid = resid


def _fill_frame(like: pd.DataFrame, value: Any) -> pd.DataFrame:
    if isinstance(value, pd.DataFrame):
        if value.index.equals(like.index) and value.columns.equals(like.columns):
            return value
        return value.reindex(index=like.index, columns=like.columns)
    return pd.DataFrame(value, index=like.index, columns=like.columns)


def _sliding(mat: np.ndarray, w: int, fn) -> np.ndarray:
    n, c = mat.shape
    out = np.full((n, c), np.nan, dtype=float)
    if n < w or w <= 0:
        return out
    for i in range(0, c, 128):
        j = min(i + 128, c)
        view = np.lib.stride_tricks.sliding_window_view(mat[:, i:j], w, axis=0)
        vals = fn(view)
        valid = ~np.isnan(view).any(axis=2)
        out[w - 1 :, i:j] = np.where(valid, vals, np.nan)
    return out


def _to_frame(obj: Any, template: pd.DataFrame) -> pd.DataFrame:
    if isinstance(obj, pd.DataFrame):
        return obj
    if isinstance(obj, RegResult):
        raise TypeError("RegResult cannot be used directly")
    return _fill_frame(template, obj)


class FactorEvaluator:
    """Evaluate formulas against a context of wide DataFrames."""

    def __init__(
        self,
        variables: dict[str, pd.DataFrame],
        *,
        cross_sectional_universe: list[str] | None = None,
        cache_size: int = 48,
    ):
        self.template = next(iter(variables.values()))
        self.index = self.template.index
        self.columns = self.template.columns
        self.vars: dict[str, pd.DataFrame] = {
            k.lower(): _to_frame(v, self.template) for k, v in variables.items()
        }
        self.cache_size = cache_size
        self._cache: dict[Any, Any] = {}
        self._cache_order: list[Any] = []
        self.universe = cross_sectional_universe

    # ---- cross-section helpers ----

    def _rank(self, x: pd.DataFrame) -> pd.DataFrame:
        x = self._ensure_frame(x)
        if self.universe is not None:
            cols = [c for c in self.universe if c in x.columns]
            r = x[cols].rank(axis=1, pct=True)
            out = pd.DataFrame(np.nan, index=x.index, columns=x.columns)
            out[cols] = r
            return out
        return x.rank(axis=1, pct=True)

    def _zscore(self, x: pd.DataFrame, ddof: int = 0) -> pd.DataFrame:
        x = self._ensure_frame(x)
        if self.universe is not None:
            cols = [c for c in self.universe if c in x.columns]
            sub = x[cols]
            mu = sub.mean(axis=1)
            sd = sub.std(axis=1, ddof=ddof)
            r = sub.sub(mu, axis=0).div(sd.replace(0, np.nan), axis=0)
            out = pd.DataFrame(np.nan, index=x.index, columns=x.columns)
            out[cols] = r
            return out
        mu = x.mean(axis=1)
        sd = x.std(axis=1, ddof=ddof)
        return x.sub(mu, axis=0).div(sd.replace(0, np.nan), axis=0)

    # ---- frame utilities ----

    def _ensure_frame(self, x: Any) -> pd.DataFrame:
        return _to_frame(x, self.template)

    # ---- cache ----

    def _cache_get(self, key: Any) -> Any:
        if key in self._cache:
            self._cache_order.remove(key)
            self._cache_order.append(key)
            return self._cache[key]
        return None

    def _cache_put(self, key: Any, value: Any) -> Any:
        if self.cache_size <= 0:
            return value
        if key in self._cache:
            return value
        self._cache[key] = value
        self._cache_order.append(key)
        if len(self._cache_order) > self.cache_size:
            old = self._cache_order.pop(0)
            self._cache.pop(old, None)
        return value

    # ---- public API ----

    def evaluate(self, expr_or_ast: str | Any) -> Any:
        ast = compile_formula(expr_or_ast) if isinstance(expr_or_ast, str) else expr_or_ast
        return self._eval(ast)

    def evaluate_frame(self, expr_or_ast: str | Any) -> pd.DataFrame:
        return self._ensure_frame(self.evaluate(expr_or_ast))

    def _eval(self, node: Any) -> Any:
        kind = node[0]
        if kind == "num":
            return node[1]
        if kind == "var":
            key = node[1].lower()
            if key in self.vars:
                return self.vars[key]
            raise KeyError(f"unknown variable {node[1]!r}")
        if kind == "unary":
            op, a = node[1], self._eval(node[2])
            if op == "-":
                return -a
            if op == "+":
                return a
            if op == "!":
                return ~self._ensure_frame(a).astype(bool)
            raise ValueError(op)
        if kind == "bin":
            op = node[1]
            a = self._eval(node[2])
            b = self._eval(node[3])
            if isinstance(a, RegResult) or isinstance(b, RegResult):
                raise TypeError("RegResult used in arithmetic")
            if op == "+":
                return a + b
            if op == "-":
                return a - b
            if op == "*":
                return a * b
            if op == "/":
                with np.errstate(divide="ignore", invalid="ignore"):
                    return a / b
            if op in {">", "<", ">=", "<=", "==", "!="}:
                return self._compare(op, a, b)
            if op == "&&":
                return self._ensure_frame(a).astype(bool) & self._ensure_frame(b).astype(bool)
            if op == "||":
                return self._ensure_frame(a).astype(bool) | self._ensure_frame(b).astype(bool)
            raise ValueError(f"unknown operator {op!r}")
        if kind == "cond":
            cond = self._ensure_frame(self._eval(node[1]))
            a = self._eval(node[2])
            b = self._eval(node[3])
            return self._if(cond, a, b)
        if kind == "attr":
            base = self._eval(node[1])
            attr = node[2]
            if isinstance(base, RegResult):
                return getattr(base, attr)
            raise TypeError(f"attribute {attr} on {type(base)}")
        if kind == "call":
            fname = node[1]
            args = [self._eval(arg) for arg in node[2]]
            return self._call(fname, args)
        raise ValueError(kind)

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

    def _if(self, cond: pd.DataFrame, a: Any, b: Any) -> pd.DataFrame:
        c = cond.fillna(False).astype(bool).to_numpy()
        if isinstance(a, pd.DataFrame):
            av = a.reindex_like(cond).to_numpy(dtype=float)
        else:
            av = a
        if isinstance(b, pd.DataFrame):
            bv = b.reindex_like(cond).to_numpy(dtype=float)
        else:
            bv = b
        out = np.where(c, av, bv)
        return pd.DataFrame(out, index=cond.index, columns=cond.columns)

    def _call(self, fname: str, args: list[Any]) -> Any:
        # Formulas are immutable; cache by function + arg identity/canonical values.
        # Only cache expensive time-series outputs.
        cache_key = None
        if fname in _CACHEABLE_FUNCS:
            cache_key = (fname,) + tuple(
                _arg_key(a) for a in args
            )
            hit = self._cache_get(cache_key)
            if hit is not None:
                return hit
        result = self._call_uncached(fname, args)
        if cache_key is not None and isinstance(result, (pd.DataFrame, RegResult)):
            self._cache_put(cache_key, result)
        return result

    def _call_uncached(self, fname: str, args: list[Any]) -> Any:
        f = fname
        # aliases
        if f in {"abs"}:
            return abs(args[0])
        if f in {"log", "ln"}:
            x = args[0]
            with np.errstate(divide="ignore", invalid="ignore"):
                out = np.log(x)
            if isinstance(out, pd.DataFrame):
                out = out.where(x > 0)
            elif isinstance(out, (float, np.floating)) and args[0] <= 0:
                return np.nan
            return out
        if f in {"sqrt"}:
            x = args[0]
            out = np.sqrt(x)
            if isinstance(out, pd.DataFrame):
                out = out.where(x >= 0)
            return out
        if f in {"power"}:
            x, p = args[0], float(args[1])
            if isinstance(x, pd.DataFrame):
                arr = x.to_numpy(dtype=float)
                if p.is_integer():
                    with np.errstate(invalid="ignore", over="ignore"):
                        res = np.power(arr, p)
                else:
                    res = np.where(arr >= 0, np.power(np.abs(arr), p), np.nan)
                return pd.DataFrame(res, index=x.index, columns=x.columns)
            return np.power(x, p) if p.is_integer() or x >= 0 else np.nan
        if f in {"signedpower"}:
            x, p = args[0], float(args[1])
            xf = self._ensure_frame(x)
            return np.sign(xf) * np.power(np.abs(xf), p)
        if f in {"sign"}:
            return np.sign(args[0])
        if f in {"max2"}:
            a, b = args
            return np.maximum(a, b)
        if f in {"min2"}:
            a, b = args
            return np.minimum(a, b)
        if f in {"greater"}:
            return args[0] > args[1]
        if f in {"and"}:
            out = self._ensure_frame(args[0]).astype(bool)
            for a in args[1:]:
                out = out & self._ensure_frame(a).astype(bool)
            return out
        if f in {"if"}:
            cond = self._ensure_frame(args[0])
            return self._if(cond, args[1], args[2])
        if f in {"ref", "delay"}:
            x, n = self._ensure_frame(args[0]), int(args[1])
            return x.shift(n)
        if f in {"delta"}:
            x, n = self._ensure_frame(args[0]), int(args[1])
            return x - x.shift(n)
        if f in {"sum"}:
            x, n = self._ensure_frame(args[0]), int(args[1])
            return x.rolling(n, min_periods=n).sum()
        if f in {"mean"}:
            x, n = self._ensure_frame(args[0]), int(args[1])
            return x.rolling(n, min_periods=n).mean()
        if f in {"std", "stddev"}:
            x, n = self._ensure_frame(args[0]), int(args[1])
            return x.rolling(n, min_periods=n).std(ddof=1)
        if f in {"max"}:
            x, n = self._ensure_frame(args[0]), int(args[1])
            return x.rolling(n, min_periods=n).max()
        if f in {"min"}:
            x, n = self._ensure_frame(args[0]), int(args[1])
            return x.rolling(n, min_periods=n).min()
        if f in {"corr", "correlation"}:
            x, y, n = self._ensure_frame(args[0]), self._ensure_frame(args[1]), int(args[2])
            return x.rolling(n, min_periods=n).corr(y)
        if f in {"cov"}:
            x, y, n = self._ensure_frame(args[0]), self._ensure_frame(args[1]), int(args[2])
            return x.rolling(n, min_periods=n).cov(y)
        if f == "decay" or f == "decaylinear":
            x, n = self._ensure_frame(args[0]), int(args[1])
            wt = np.arange(1, n + 1, dtype=float)
            wt /= wt.sum()
            vals = _sliding(x.to_numpy(dtype=float), n, lambda v: v @ wt)
            return pd.DataFrame(vals, index=x.index, columns=x.columns)
        if f == "tsrank":
            x, n = self._ensure_frame(args[0]), int(args[1])
            arr = x.to_numpy(dtype=float)

            def fn(v):
                last = v[:, :, -1][:, :, None]
                less = (v < last).sum(axis=2)
                equal = (v == last).sum(axis=2)
                return (less + (equal + 1.0) / 2.0) / n

            return pd.DataFrame(_sliding(arr, n, fn), index=x.index, columns=x.columns)
        if f == "tsargmax":
            x, n = self._ensure_frame(args[0]), int(args[1])
            vals = _sliding(x.to_numpy(dtype=float), n, lambda v: v.argmax(axis=2).astype(float))
            return pd.DataFrame(vals, index=x.index, columns=x.columns)
        if f == "tsargmin":
            x, n = self._ensure_frame(args[0]), int(args[1])
            vals = _sliding(x.to_numpy(dtype=float), n, lambda v: v.argmin(axis=2).astype(float))
            return pd.DataFrame(vals, index=x.index, columns=x.columns)
        if f == "idxmax":
            x, n = self._ensure_frame(args[0]), int(args[1])
            vals = _sliding(x.to_numpy(dtype=float), n, lambda v: v.argmax(axis=2).astype(float))
            return pd.DataFrame(vals, index=x.index, columns=x.columns)
        if f == "idxmin":
            x, n = self._ensure_frame(args[0]), int(args[1])
            vals = _sliding(x.to_numpy(dtype=float), n, lambda v: v.argmin(axis=2).astype(float))
            return pd.DataFrame(vals, index=x.index, columns=x.columns)
        if f == "highday":
            x, n = self._ensure_frame(args[0]), int(args[1])
            vals = _sliding(
                x.to_numpy(dtype=float),
                n,
                lambda v: (n - 1 - v.argmax(axis=2)).astype(float),
            )
            return pd.DataFrame(vals, index=x.index, columns=x.columns)
        if f == "lowday":
            x, n = self._ensure_frame(args[0]), int(args[1])
            vals = _sliding(
                x.to_numpy(dtype=float),
                n,
                lambda v: (n - 1 - v.argmin(axis=2)).astype(float),
            )
            return pd.DataFrame(vals, index=x.index, columns=x.columns)
        if f in {"qtl", "quantile"}:
            x, n, q = self._ensure_frame(args[0]), int(args[1]), float(args[2])
            vals = _sliding(
                x.to_numpy(dtype=float), n, lambda v: np.quantile(v, q, axis=2)
            )
            return pd.DataFrame(vals, index=x.index, columns=x.columns)
        if f == "reg":
            x, n = self._ensure_frame(args[0]), int(args[1])
            return self._rolling_reg(x, n)
        if f == "resi":
            x, n = self._ensure_frame(args[0]), int(args[1])
            return self._rolling_reg(x, n).resid
        if f in {"ema_span", "ema"}:
            x, span = self._ensure_frame(args[0]), float(args[1])
            return x.ewm(span=span, adjust=False).mean()
        if f == "sma":
            x, n, m = self._ensure_frame(args[0]), float(args[1]), float(args[2])
            return x.ewm(alpha=m / n, adjust=False).mean()
        if f in {"r", "rank"}:
            return self._rank(args[0])
        if f == "z":
            return self._zscore(args[0], ddof=0)
        if f == "winsor_z":
            x = self._ensure_frame(args[0])
            p = float(args[1]) if len(args) > 1 else 0.01
            # Cross-sectional winsorization at p and 1-p, then z-score.
            if self.universe is not None:
                cols = [c for c in self.universe if c in x.columns]
                sub = x[cols]
            else:
                sub = x
            lo = sub.quantile(p, axis=1)
            hi = sub.quantile(1 - p, axis=1)
            clipped = sub.clip(lower=lo, upper=hi, axis=0)
            out = self._zscore(self._ensure_frame(clipped), ddof=0)
            return out
        if f == "scale":
            x = self._ensure_frame(args[0])
            k = float(args[1]) if len(args) > 1 else 1.0
            s = x.abs().sum(axis=1).replace(0, np.nan)
            return x.div(s, axis=0) * k
        # Chinese technical indicators
        if f == "ar":
            # AR(open, close, high, low, n) = SUM(H-O,n)/SUM(O-L,n)*100
            if len(args) >= 5:
                opn, cls, high, low, n = args[0], args[1], args[2], args[3], int(args[4])
            else:
                raise ValueError("AR needs 5 args")
            high, low, opn = self._ensure_frame(high), self._ensure_frame(low), self._ensure_frame(opn)
            num = (high - opn).rolling(n, min_periods=n).sum()
            den = (opn - low).rolling(n, min_periods=n).sum()
            return num / (den + 1e-12) * 100
        if f == "br":
            opn, cls, high, low, n = args[0], args[1], args[2], args[3], int(args[4])
            high, low, cls = self._ensure_frame(high), self._ensure_frame(low), self._ensure_frame(cls)
            prev = cls.shift(1)
            num = np.maximum(high - prev, 0).rolling(n, min_periods=n).sum()
            den = np.maximum(prev - low, 0).rolling(n, min_periods=n).sum()
            return num / (den + 1e-12) * 100
        if f == "psy":
            x, n = self._ensure_frame(args[0]), int(args[1])
            up = (x > x.shift(1)).astype(float)
            return up.rolling(n, min_periods=n).sum() / n * 100
        if f == "psyma":
            x, n, m = self._ensure_frame(args[0]), int(args[1]), int(args[2])
            up = (x > x.shift(1)).astype(float)
            psy = up.rolling(n, min_periods=n).sum() / n * 100
            return psy.rolling(m, min_periods=m).mean()
        if f == "cci":
            cls, high, low, n = (
                self._ensure_frame(args[0]),
                self._ensure_frame(args[1]),
                self._ensure_frame(args[2]),
                int(args[3]),
            )
            typ = (high + low + cls) / 3.0
            ma = typ.rolling(n, min_periods=n).mean()
            md = (typ - ma).abs().rolling(n, min_periods=n).mean()
            return (typ - ma) / (0.015 * md + 1e-12)
        if f == "mass":
            high, low, n1, n2 = (
                self._ensure_frame(args[0]),
                self._ensure_frame(args[1]),
                int(args[2]),
                int(args[3]),
            )
            hl = high - low
            e1 = hl.ewm(span=n1, adjust=False).mean()
            e2 = e1.ewm(span=n1, adjust=False).mean()
            ratio = e1 / (e2 + 1e-12)
            return ratio.rolling(n2, min_periods=n2).sum()
        if f == "aroonup":
            x, n = self._ensure_frame(args[0]), int(args[1])
            highday = _sliding(
                x.to_numpy(dtype=float),
                n,
                lambda v: (n - 1 - v.argmax(axis=2)).astype(float),
            )
            return (n - highday) / n * 100
        if f == "boll_dn":
            x, n, p = self._ensure_frame(args[0]), int(args[1]), float(args[2])
            ma = x.rolling(n, min_periods=n).mean()
            sd = x.rolling(n, min_periods=n).std(ddof=1)
            return ma - p * sd
        if f == "pricerank":
            x, n = self._ensure_frame(args[0]), int(args[1])
            lo = x.rolling(n, min_periods=n).min()
            hi = x.rolling(n, min_periods=n).max()
            return (x - lo) / (hi - lo + 1e-12) * 100
        raise KeyError(f"unknown formula function {fname!r}")

    def _rolling_reg(self, x: pd.DataFrame, n: int) -> RegResult:
        arr = x.to_numpy(dtype=float)
        X = np.arange(1, n + 1, dtype=float)
        sx, sxx = X.sum(), (X * X).sum()
        denom = n * sxx - sx * sx

        def fn(v):
            sy = v.sum(axis=2)
            syy = (v * v).sum(axis=2)
            sxy = v @ X
            slope = (n * sxy - sx * sy) / denom
            intercept = (sy - slope * sx) / n
            rsqr_den = denom * (n * syy - sy * sy)
            with np.errstate(divide="ignore", invalid="ignore"):
                rsqr = (n * sxy - sx * sy) ** 2 / rsqr_den
            resid = v[:, :, -1] - (intercept + slope * n)
            return slope, rsqr, resid

        m = arr.shape[1]
        outs = [np.full(arr.shape, np.nan) for _ in range(3)]
        if arr.shape[0] >= n:
            for i in range(0, m, 128):
                j = min(i + 128, m)
                v = np.lib.stride_tricks.sliding_window_view(arr[:, i:j], n, axis=0)
                s, r2, rs = fn(v)
                valid = ~np.isnan(v).any(axis=2)
                for o, val in zip(outs, (s, r2, rs)):
                    o[n - 1 :, i:j] = np.where(valid, val, np.nan)
        return RegResult(
            pd.DataFrame(outs[0], index=x.index, columns=x.columns),
            pd.DataFrame(outs[1], index=x.index, columns=x.columns),
            pd.DataFrame(outs[2], index=x.index, columns=x.columns),
        )


def _arg_key(a: Any) -> Any:
    if isinstance(a, pd.DataFrame):
        return ("df", id(a))
    if isinstance(a, (int, float, np.integer, np.floating)):
        return ("num", float(a))
    return ("obj", id(a))


_CACHEABLE_FUNCS = {
    "sum",
    "mean",
    "std",
    "stddev",
    "max",
    "min",
    "corr",
    "correlation",
    "cov",
    "decay",
    "decaylinear",
    "tsrank",
    "tsargmax",
    "tsargmin",
    "idxmax",
    "idxmin",
    "highday",
    "lowday",
    "qtl",
    "quantile",
    "reg",
    "resi",
    "ema_span",
    "ema",
    "sma",
    "ar",
    "br",
    "psy",
    "psyma",
    "cci",
    "mass",
    "aroonup",
    "boll_dn",
    "pricerank",
    "ref",
    "delay",
    "delta",
    "decay",
    "z",
    "winsor_z",
}
