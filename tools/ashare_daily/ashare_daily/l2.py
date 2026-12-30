"""L2 factor engine (211 columns) for A-share daily updates.

The formulas are implemented by the legacy 12-module L2 pipeline found in
``scripts/l2_alpha300_factors.zip`` (``factor_2_*.py``), ported into
``ashare_daily.l2_ref``.  This module adapts the Rust-collected raw ``.tck``
(trades / orders / cancels) and ``.img`` (3-second 10-level snapshots) into the
Wind-like ``snap`` / ``deal`` / ``order`` frames those modules expect, runs them
against each symbol and returns the complete 211-column L2 schema.
"""

from __future__ import annotations

import importlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .book_replay import recover_shares
from .snapshot_clock import prepare_snapshot_frame
from .l2_ref import hf_common as _hf
from backend.shared.stock_utils import StockCodeUtil

SPEC_PATH = Path(__file__).resolve().parents[3] / "config" / "features" / "ashare_l1_l2_factor_spec_v1.json"
try:
    _spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    L2_COLUMNS = [c["name"] for c in _spec.get("l2_columns", [])]
except Exception:  # pragma: no cover
    L2_COLUMNS = []

_MODULE_NAMES = (
    "factor_2_1_spread", "factor_2_2_rv", "factor_2_3_flow", "factor_2_4_vpin",
    "factor_2_5_depth", "factor_2_6_order_flow", "factor_2_7_segment", "factor_2_8_jump",
    "factor_2_9_sequence", "factor_2_10_liquidity", "factor_2_11_toxicity", "factor_2_12_volume",
)
_MODULES = None


def _modules():
    global _MODULES
    if _MODULES is None:
        _MODULES = [
            importlib.import_module(f".l2_ref.{name}", package=__package__)
            for name in _MODULE_NAMES
        ]
    return _MODULES


def _time_sec(t_ms: np.ndarray) -> np.ndarray:
    t = np.asarray(t_ms, dtype=np.float64)
    t = np.nan_to_num(t, nan=0.0)
    h = np.floor(t / 10_000_000.0)
    m = np.floor((t % 10_000_000.0) / 100_000.0)
    s = np.floor((t % 100_000.0) / 1000.0)
    ms = t % 1000.0
    return h * 3600.0 + m * 60.0 + s + ms / 1000.0


def _safe_float(v) -> float:
    try:
        x = float(v)
    except Exception:
        return np.nan
    return x if math.isfinite(x) else np.nan


def _build_frames(
    tck: pd.DataFrame, img: pd.DataFrame, symbol: str | None = None, *,
    overlay=None, auction_gap_ms: tuple[int, int] | None = None, trace=False,
):
    rec = tck["rec_type"].to_numpy()
    ex = tck["exec_type_or_side"].to_numpy()
    ot = tck["order_type_or_side"].to_numpy()
    price = tck["price"].to_numpy(dtype=float)
    vol = tck["volume_shares"].to_numpy(dtype=float)
    bid = tck["buy_order_id"].to_numpy()
    sid = tck["sell_order_id"].to_numpy()
    ts = _time_sec(tck["time_ms"].to_numpy())

    # Never sort raw increments or allow an ambiguous clock into the factor view.
    header = img.attrs.get("header", {})
    issues = header.get("source", {}).get("issues", ())
    if any(r["time_status"] not in {"explicit", "inherited", "regression"}
           or r.get("non_contiguous") for r in issues):
        raise ValueError("Invalid .img time sequence, inspect header.source.issues")
    if any(r.get("invalid_fields") for r in issues):
        raise ValueError("Invalid .img numeric fields, inspect header.source.issues")

    # ---------------- 3-second snapshot frame ----------------
    snap = pd.DataFrame({
        "seconds": _time_sec(img["time_ms"].to_numpy()),
        "price": img["last"].to_numpy(dtype=float),
        "pre_close": img["pre_close"].to_numpy(dtype=float),
        "open": img["open"].to_numpy(dtype=float),
        "high": img["high"].to_numpy(dtype=float),
        "low": img["low"].to_numpy(dtype=float),
        "cum_volume": img["total_volume_shares"].to_numpy(dtype=float),
    })
    for i in range(1, 11):
        snap[f"ask_price{i}"] = img[f"ask_px_{i}"].to_numpy(dtype=float)
        snap[f"bid_price{i}"] = img[f"bid_px_{i}"].to_numpy(dtype=float)
        for side in ("bid", "ask"):
            col = f"{side}_vol{i}"
            shares = f"{side}_shares_{i}"
            if shares in img:
                exact = img[f"{side}_shares_valid_{i}"].to_numpy(dtype=bool)
                if (img[shares].to_numpy()[exact] > 2**53 - 1).any():
                    raise ValueError(f"{shares} exceeds exact float64 share range")
                volumes = img[shares].to_numpy(dtype=float, copy=True)
                volumes[~exact] = img[f"{side}_vol_{i}"].to_numpy()[~exact] * 100.0
                snap[col] = volumes
            else:
                snap[col] = img[f"{side}_vol_{i}"].to_numpy(dtype=float) * 100.0
    updates = [] if StockCodeUtil.exchange(symbol or "") == "SZ" else None
    offset = recover_shares(snap, tck, img, ts, sz_updates=updates)
    # Keep intermediate states during replay. Only real, final updates may be overlaid.
    snap = snap.drop_duplicates("seconds", keep="last")
    if overlay is not None:
        snap = overlay(snap.copy(), img.iloc[snap.index])
    if trace:
        snap["_row_source"] = "reported"
        for update in updates or ():
            update["_row_source"] = "replayed"
    if updates:
        snap = pd.concat([snap, pd.DataFrame(updates)], ignore_index=True).sort_values("seconds")
    snap = prepare_snapshot_frame(
        snap, symbol, offset_ms=offset, auction_gap_ms=auction_gap_ms
    )
    if len(snap):
        cum = snap["cum_volume"].to_numpy(dtype=float)
        inc = np.diff(cum, prepend=0.0)
        snap["volume"] = np.clip(inc, 0.0, None)
    else:
        snap["volume"] = np.array([], dtype=float)

    if trace:
        snap.attrs["tdx_offset_ms"] = int(offset) if offset is not None else None

    # ---------------- trade/deal frame ----------------
    is_trade = (rec == 1) & (~np.isin(ex, [67, 80]))
    trade_buy = np.where(bid == sid, ex == 66, bid > sid)
    deal = pd.DataFrame({
        "seconds": ts[is_trade],
        "price": price[is_trade],
        "volume": vol[is_trade],
        "side": np.where(trade_buy[is_trade], 0, 1),
    })
    deal["amount"] = deal["price"] * deal["volume"]

    # ---------------- order / cancel frame ----------------
    # SH: new orders rec=0 ex=B/S; cancels rec=1 ex=C(67), side in order_type_or_side
    # SZ: new orders rec=0 ot != 49; cancels rec=0 ot == 49 (side in ex B/S)
    if symbol:
        is_sz = StockCodeUtil.exchange(symbol) == "SZ"
    else:
        is_sz = bool(np.any((rec == 0) & (ot != 48)))
    if is_sz:
        # SZ .tck order_type codes mirror Wind: 50('2')=new, 49('1')=cancel,
        # 85('U')=other order type (kept as U, excluded from A/D masks but
        # counted in total/diversity just like official flow_order_type_diversity).
        new_mask = (rec == 0) & (ot == 50)
        cancel_mask = (rec == 0) & (ot == 49)
        u_mask = (rec == 0) & (ot == 85)
    else:
        new_mask = (rec == 0) & np.isin(ex, [66, 83])
        cancel_mask = (rec == 1) & (ex == 67)
        u_mask = np.zeros(len(rec), dtype=bool)
    om = new_mask | cancel_mask | u_mask
    side_code = np.where(cancel_mask & (~is_sz), ot, ex)
    # Keep the feed sequence intact for book replay. Order-flow reductions
    # use the exchange identifier to break ties at the same millisecond.
    exchange_ids = (
        tck["seq"].to_numpy()[om]
        if is_sz and "seq" in tck
        else np.maximum(bid[om], sid[om])
    )
    order = pd.DataFrame({
        "seconds": ts[om],
        "exch_order_id": exchange_ids,
        "price": price[om],
        "volume": vol[om],
        "order_type": np.where(new_mask[om], "A", np.where(cancel_mask[om], "D", "U")),
        "order_code": np.where(side_code[om] == 66, "B", "S"),
    })
    return snap, deal, order


def compute_l2_factors(
    tck: pd.DataFrame, img: pd.DataFrame, symbol: str | None = None, *,
    auction_gap_ms: tuple[int, int] | None = None,
) -> dict[str, float]:
    """Compute all 211 L2 factor values for one symbol/date."""
    if tck is None or img is None or len(tck) == 0 or len(img) == 0:
        return dict.fromkeys(L2_COLUMNS, np.nan)
    snap, deal, order = _build_frames(tck, img, symbol, auction_gap_ms=auction_gap_ms)
    return compute_frames(snap, deal, order, symbol)


def compute_frames(snap, deal, order, symbol: str | None = None) -> dict[str, float]:
    """Evaluate one symbol. A module failure must be visible to the worker."""
    f = {}
    _hf.set_context(snap=snap, deal=deal, order=order)
    # Avoid the default 8192-element reduction boundary on long trade arrays.
    # Keep this setting local to the L2 evaluation, even on module failures.
    previous_buffer = np.getbufsize()
    try:
        np.setbufsize(1 << 20)
        for mod in _modules():
            try:
                result = mod.compute(symbol or "UNKNOWN")
            except Exception as exc:
                raise RuntimeError(f"{symbol} {mod.__name__}: {exc}") from exc
            if result:
                f.update(result)
    finally:
        np.setbufsize(previous_buffer)
        _hf.set_context()
    # Official QuantDB stores flow amount columns in 万元 (scripts compute in 元)
    for col in (
        "flow_net_amount", "flow_buy_amount", "flow_sell_amount",
        "flow_super_net", "flow_large_net", "flow_medium_net", "flow_small_net",
    ):
        f[col] = _safe_float(f.get(col)) / 1e4
    return {col: _safe_float(f.get(col)) for col in L2_COLUMNS}


INTEGER_COLUMNS = (
    "micro_liquidity_extreme", "micro_vpin_surge", "flow_cancel_spoof",
    "micro_jump_count_1pct", "micro_jump_count_05pct", "micro_jump_flag",
    "micro_trade_run_length",
)


def align_count_types(frame: pd.DataFrame) -> None:
    """Keep integer columns integral without rounding or filling missing counts."""
    for col in INTEGER_COLUMNS:
        counts = frame[col].astype("Int64")
        frame[col] = counts if counts.isna().any() else counts.astype("int64")


def build_l1_l2_row(l1_row: pd.Series, tck: pd.DataFrame, img: pd.DataFrame, l1_l2_columns: list[str],
                    symbol: str | None = None) -> dict:
    out = {c: l1_row.get(c, np.nan) for c in l1_l2_columns if c not in L2_COLUMNS}
    out.update(compute_l2_factors(tck, img, symbol=symbol))
    return out


def load_raw_for_symbol(raw_root: Path, date_str: str, symbol: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    from .l2_io import read_img, read_tck

    dt_dir = Path(raw_root) / f"dt={date_str}"
    ht, tck = read_tck(dt_dir / "tck" / f"{symbol}.bin.gz")
    hi, img = read_img(dt_dir / "img" / f"{symbol}.bin.gz")
    if any(str(h["date"]) != date_str or h["symbol"] != symbol for h in (ht, hi)):
        raise ValueError(f"{date_str} {symbol}: raw input mismatch")
    tck.attrs["header"] = ht
    return tck, img


__all__ = ["compute_l2_factors", "build_l1_l2_row", "load_raw_for_symbol", "L2_COLUMNS"]
