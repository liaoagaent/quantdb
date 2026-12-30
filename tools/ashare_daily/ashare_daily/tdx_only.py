"""Shared checks for the TDX-only L2 pipeline and offline verification."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import l2, l2_io


def check_universe(day, frame, active, inactive):
    """A full day needs the same stock list in L1 and the native IMG feed."""
    if (
        frame.empty
        or frame.symbol.isna().any()
        or not frame.symbol.is_unique
        or not frame.date.eq(pd.Timestamp(day)).fillna(False).all()
    ):
        raise ValueError(f"{day}: invalid L1 date or stock universe")
    symbols = set(frame.symbol)
    raw = set(active) | set(inactive)
    if symbols != raw:
        raise ValueError(
            f"{day}: incomplete L1/TDX universe, missing TDX={sorted(symbols - raw)[:8]}"
            f", missing L1={sorted(raw - symbols)[:8]}"
        )
    if not frame.loc[frame.symbol.isin(inactive), "volume"].eq(0).fillna(False).all():
        raise ValueError("Missing TDX trades for a stock with L1 activity")


def _check_version(header, symbol, require_v2):
    if require_v2 and header["version"] != 2:
        raise ValueError(f"{symbol}: expected v2 TDX snapshot")


def inventory(
    raw_root: Path, day: str, symbols=None, *, require_v2=False, exclude_bj=False
):
    """Select the universe before evaluation. Never derive it from reference factors."""
    folder = raw_root / f"dt={day}"
    files = {
        k: {
            p.name.removesuffix(".bin.gz")
            for p in (folder / k).glob("*.bin.gz")
            if p.is_file()
        }
        for k in ("img", "tck")
    }
    if symbols is None:
        names = files["img"] | files["tck"]
        if exclude_bj:
            # Shared full-market staging can also contain Beijing stocks.
            # Retain every SH/SZ file, including unexpected names, for the
            # exact L1 comparison in check_universe.
            from .fin_schema import is_a_share

            names = {s for s in names if not (s.endswith(".BJ") and is_a_share(s))}
        selected = sorted(names)
    else:
        selected = list(symbols)
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("Expected a nonempty unique stock universe")
    missing = []
    no_trades = []
    for symbol in selected:
        if symbol not in files["img"]:
            missing.append(symbol)
        elif symbol not in files["tck"]:
            if _inactive_snapshot(
                folder / "img" / f"{symbol}.bin.gz", require_v2=require_v2
            ):
                no_trades.append(symbol)
            else:
                missing.append(symbol)
    if missing:
        raise ValueError(f"Incomplete TDX inputs ({len(missing)}): {missing[:10]}")
    inactive = set(no_trades)
    active = [s for s in selected if s not in inactive]
    if not active:
        raise ValueError("No active TDX instruments")
    return active, no_trades


def _empty_close_regressions(header, data, issues):
    """A zero-activity closing status packet can follow a fractional timestamp."""
    if header["version"] != 2 or not isinstance(issues, list):
        return False
    times = data["time_ms"].astype(np.int64)
    if len(times) != header["record_count"] or not data["totals_valid"].all():
        return False
    # Check the actual packet order. Only an explicit reset to the start of
    # the same post-close second is admissible, with a later confirming quote.
    reversed_at = (np.flatnonzero(np.diff(times) < 0) + 1).tolist()
    if not reversed_at or len(issues) != len(reversed_at):
        return False
    for i, issue in zip(reversed_at, issues, strict=True):
        t = times[i]
        if (
            not isinstance(issue, dict)
            or issue.get("record_index") != i
            or issue.get("time_status") != "regression"
            or issue.get("raw_time") != str(t // 1000)
            or issue.get("invalid_fields") != []
            or issue.get("non_contiguous") is not False
            or t < 150000000
            or t % 1000
            or times[i - 1] - t >= 1000
            or times[-1] <= times[i - 1]
        ):
            return False
    empty = (
        "open",
        "high",
        "low",
        "bid_shares",
        "ask_shares",
        "total_bid_volume_shares",
        "total_ask_volume_shares",
    )
    valid = ("bid_shares_valid", "ask_shares_valid")
    return all(k in data and not data[k].any() for k in empty) and all(
        k in data and data[k].all() for k in valid
    )


def _inactive_snapshot(path, *, require_v2=False):
    """A missing tick file alone never proves inactivity."""
    header, data = l2_io.read_img_arrays(path)
    _check_version(header, path.name, require_v2)
    if not header["record_count"]:
        return False
    # Require observations across the session. A partial pre-open file is insufficient.
    times = data["time_ms"]
    if times.min() > 93000000 or times.max() < 150000000:
        return False
    totals = ("total_volume_shares", "total_trades", "total_amount")
    if not all(k in data and not np.any(data[k]) for k in totals):
        return False
    if header["version"] == 2 and not data["totals_valid"][-1, :2].all():
        return False
    issues = header.get("source", {}).get("issues")
    if issues:
        return _empty_close_regressions(header, data, issues)
    return True


def check_collection_failure(folder: Path, previous_mtime):
    """A failed collection can proceed only for confirmed inactive instruments."""
    manifest = folder / "manifest.jsonl"
    if not manifest.is_file() or manifest.stat().st_mtime_ns == previous_mtime:
        raise RuntimeError("TDX collection failed without a fresh manifest")
    failed = [
        r for r in l2_io.read_manifest(folder) if r["status"] not in ("ok", "skipped")
    ]
    if not failed:
        raise RuntimeError("TDX collection failed without a recorded reason")
    for item in failed:
        kinds = item["kinds"]
        symbol = item["symbol"]
        if (
            kinds.get("tck", {}).get("status") != "missing"
            or kinds.get("img", {}).get("status") not in ("ok", "skipped")
            or (folder / "tck" / f"{symbol}.bin.gz").exists()
            or not _inactive_snapshot(folder / "img" / f"{symbol}.bin.gz")
        ):
            raise RuntimeError(f"Unresolved TDX collection error for {symbol}")


def load_active(raw_root, day, symbol, *, require_v2=False):
    tck, img = l2.load_raw_for_symbol(raw_root, day, symbol)
    if tck.empty or img.empty:
        raise ValueError(f"{symbol} empty TDX input")
    if require_v2:
        _check_version(img.attrs["header"], symbol, require_v2)
    trades = (tck.rec_type == 1) & ~tck.exec_type_or_side.isin([67, 80])
    if not trades.any():
        raise ValueError(f"{symbol} TDX events contain no eligible trades")
    return tck, img
