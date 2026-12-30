"""Inspect dated files, independently of whether the weekly vendor has published.

These checks establish delivery and structural integrity. Formula parity requires
an independent overlap run. No output in the data lake is modified here.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .common import list_partition_dates, partition_path
from .fin_schema import FIN_REL_DIRS, is_a_share, load_legacy_schemas
from .index_weights import INDEX_CODES, WEIGHT_COLUMNS

L1 = "6_ml_datasets/l1_factors"
L2 = "6_ml_datasets/l1_l2_factors"
DICTIONARY = "6_ml_datasets/factor_dictionary"
ETF_KLINE = "4_bond_etf/etf_kline"
# Minimum rows, columns, maximum overall missing rate. Forward labels on the
# latest trading day are intentionally empty in the two training tables.
DAILY = {
    "1_kline_data/daily_unadjusted": (5000, 8, 0.01),
    "1_kline_data/daily_forward": (5000, 8, 0.01),
    "1_kline_data/daily_backward": (5000, 8, 0.01),
    "1_kline_data/index_daily": (25, 9, 0.01),
    "2_base_sector/margin_trading": (3000, 9, 0.1),
    "5_technical_derived/valuation": (5000, 16, 0.15),
    "5_technical_derived/technical_indicators": (5000, 35, 0.35),
    "5_technical_derived/market_sentiment": (5000, 17, 0.10),
    "6_ml_datasets/features_daily": (5000, 78, 0.25),
    "6_ml_datasets/l1_factors": (5000, 119, 0.25),
    L2: (4500, 329, 0.25),
    "6_ml_datasets/factor_dictionary": (4500, 571, 0.25),
    "6_ml_datasets/etf_factors": (1000, 288, 0.25),
}
SNAPSHOTS = {
    "2_base_sector/trading_calendar": "trading_days.parquet",
    "2_base_sector/instrument_detail": "instrument_list.parquet",
    "2_base_sector/sector_concept": "sector_members.parquet",
}
WEIGHTS = "2_base_sector/index_weights"


def _shared_values(parent, child, columns):
    """Match symbols, numeric values and missing positions, ignoring storage dtype."""
    source = parent.set_index("symbol").loc[child.symbol, columns]
    target = child.set_index("symbol")[columns]
    a = source.to_numpy(dtype="float64", na_value=np.nan)
    b = target.to_numpy(dtype="float64", na_value=np.nan)
    bad = ((a != b) & ~(np.isnan(a) & np.isnan(b))).any(axis=0)
    if bad.any():
        names = list(target.columns[bad][:5])
        raise ValueError(f"shared values differ in {int(bad.sum())} columns: {names}")
    return len(columns)


def _link_factors(root, rel, day, df, row):
    from .l1 import L1_COLUMNS, changed_inputs

    if rel == L1:
        if (
            list(df) != L1_COLUMNS
            or not pd.to_datetime(df.time).eq(pd.Timestamp(day)).all()
        ):
            raise ValueError("invalid L1 schema or time")
        for field in ("concept_input", "industry_input"):
            if field in df.attrs:
                row[field] = df.attrs[field]
        changed = changed_inputs(root, day, df.attrs)
        if changed:
            raise ValueError(f"rebuild L1, L1/L2 and dictionary for changed {changed}")
        return
    if rel == L2:
        from .l2 import L2_COLUMNS

        columns = [c for c in L1_COLUMNS if c != "time"]
        if list(df) != [*columns, *L2_COLUMNS] or len(L2_COLUMNS) != 211:
            raise ValueError("invalid L1/L2 schema")
        if (
            df[L2_COLUMNS].isna().all().any()
            or np.isinf(df[L2_COLUMNS].to_numpy(dtype=float, na_value=np.nan)).any()
        ):
            raise ValueError("all-null or infinite L2 factors")
        parent = pd.read_parquet(partition_path(root, L1, day))
        if not set(df.symbol).issubset(parent.symbol):
            raise ValueError("unexpected symbol outside L1")
        missing = parent.loc[~parent.symbol.isin(df.symbol)]
        if not missing.volume.eq(0).fillna(False).all():
            raise ValueError("L2 missing active L1 symbols")
        row["inactive"] = len(missing)
        row["l2_columns"] = len(L2_COLUMNS)
        row["l2_source"] = df.attrs.get("l2_source", "unspecified")
        if df.attrs.get("source") == "self_built_ashare_daily":
            if (
                row["l2_source"] != "tdx"
                or df.attrs.get("tdx_static_clock", {}).get("mode") != "weighted"
                or not df.attrs.get("shared_tdx_clock")
            ):
                raise ValueError("expected the weighted TDX daily build")
            path = partition_path(root, L2, day)
            sidecar = path.with_name("provenance.json")
            if sidecar.exists():
                meta = json.loads(sidecar.read_text(encoding="utf-8"))
                if meta.get("sha256") != hashlib.sha256(path.read_bytes()).hexdigest():
                    raise ValueError("L2 provenance digest mismatch")
        values = [c for c in columns if c not in ("symbol", "date")]
        row["l1_values_checked"] = _shared_values(parent, df, values)
    if rel == DICTIONARY:
        from .factor_dictionary import base_columns

        columns = [c for c in base_columns() if c not in ("symbol", "date")]
        if len(columns) != 229:
            raise ValueError("incomplete dictionary base schema")
        parent = pd.read_parquet(
            partition_path(root, L2, day), columns=["symbol", *columns]
        )
        row["core_values_checked"] = _shared_values(parent, df, columns)


def _inspect_day(root, rel, day, row):
    path = partition_path(root, rel, day)
    row["exists"] = path.is_file()
    if not row["exists"]:
        raise FileNotFoundError(f"missing partition dt={day}")
    df = pd.read_parquet(path)
    minimum, width, limit = DAILY[rel]
    ratio = float(df.isna().to_numpy().mean()) if len(df) else 1.0
    row.update(rows=len(df), columns=len(df.columns), nan_ratio=round(ratio, 5))
    if len(df) < minimum or len(df.columns) != width or ratio > limit:
        raise ValueError(f"expected >= {minimum} rows, {width} columns, NaN <= {limit}")
    if df.symbol.isna().any() or df.symbol.duplicated().any():
        raise ValueError("invalid symbol key")
    date_col = "date" if "date" in df else "time"
    if not pd.to_datetime(df[date_col]).eq(pd.Timestamp(day)).all():
        raise ValueError(f"wrong {date_col}")
    name = rel.split("/")[-1]
    if rel in (L1, L2, DICTIONARY):
        _link_factors(root, rel, day, df, row)
    if name in ("factor_dictionary", "etf_factors"):
        if list(df) != load_legacy_schemas()[name]["columns"]:
            raise ValueError("factor schema mismatch")
        if df.isna().all().any() or np.isinf(df.select_dtypes("number")).any().any():
            raise ValueError("all-null or infinite factor values")
    if name == "daily_unadjusted":
        bad = df.symbol[~df.symbol.map(is_a_share)]
        if len(bad):
            raise ValueError(f"{len(bad)} non-stock rows, e.g. {bad.iloc[0]}")
    for prev in reversed(list_partition_dates(root, rel)):
        file = partition_path(root, rel, prev)
        if prev < day and file.is_file():
            count = pq.ParquetFile(file).metadata.num_rows
            if len(df) < count * 0.9:
                raise ValueError(f"row count dropped from {count} on {prev}")
            if name == "index_daily":
                if set(pd.read_parquet(file, columns=["symbol"]).symbol) != set(
                    df.symbol
                ):
                    raise ValueError("index universe changed")
            break
    return set(df.symbol)


def _snapshot(root, rel, day, row):
    folder = root / rel
    archive = folder / "history" / f"dt={day}.parquet"
    file = folder / SNAPSHOTS[rel]
    if rel.endswith("/instrument_detail") and archive.is_file():
        file = archive
    data = pd.read_parquet(file)
    row.update(rows=len(data), columns=len(data.columns))
    if data.empty or list(data) != load_legacy_schemas()[rel]["columns"]:
        raise ValueError("empty snapshot or wrong schema")
    if rel.endswith("/trading_calendar"):
        opened = data[data.IsTradingDay.astype(int).eq(1)]
        if day not in set(opened.TradingDate.astype(str)):
            raise ValueError("target is not in the open sessions")
    if rel.endswith("/instrument_detail"):
        if not data.HqDate.astype(str).eq(day).all() or data.Symbol.duplicated().any():
            raise ValueError("instrument date/key mismatch")
    if rel.endswith("/sector_concept"):
        if not archive.is_file():
            row.update(status="unverified", reason="no dated concept archive")
        else:
            current = pd.read_parquet(archive)
            if (
                current.empty
                or list(current) != list(data)
                or current.duplicated(["SectorCode", "Symbol"]).any()
            ):
                raise ValueError("empty or malformed concept archive")
            row["archive_rows"] = len(current)


def _weights(root, day, row):
    row.update(indices=0, rows=0)
    for code in INDEX_CODES:
        file = root / WEIGHTS / f"{code}.parquet"
        if pq.ParquetFile(file).schema_arrow.names != WEIGHT_COLUMNS:
            raise ValueError(f"{code} missing six-column weight history")
        part = pd.read_parquet(file, filters=[("Enddt", "=", day)])
        if (
            part.empty
            or part.Symbol.duplicated().any()
            or not part.IndexCode.eq(code).all()
            or not part.Weight.sum() > 0
        ):
            raise ValueError(f"{code} invalid or missing weight rows")
        row["indices"] += 1
        row["rows"] += len(part)


def _panels(root, rel, day, row, evidence):
    folder = root / rel
    files = list(folder.glob("*.parquet"))
    row["files"] = len(files)
    if not files:
        raise FileNotFoundError("no per-symbol history")
    name = folder.name
    if name == "etf_adjust_factors":
        kl = partition_path(root, ETF_KLINE, day)
        symbols = set(pd.read_parquet(kl, columns=["symbol"]).symbol)
        with duckdb.connect() as con:
            adj = con.execute(
                "SELECT Symbol, adj_factor FROM read_parquet(?) WHERE time = ?",
                [(folder / "*.parquet").as_posix(), pd.Timestamp(day)],
            ).fetchdf()
        matched = adj[adj.Symbol.isin(symbols)]
        row.update(rows=len(matched), expected=len(symbols))
        if (
            not symbols
            or matched.Symbol.duplicated().any()
            or set(matched.Symbol) != symbols
            or not np.isfinite(matched.adj_factor).all()
            or not matched.adj_factor.gt(0).all()
        ):
            raise ValueError("incomplete target ETF adjustments")
        return
    # The date of an old filing cannot prove today's refresh ran.
    meta = evidence.get(name, {})
    if meta.get("error") or meta.get("source_errors") or meta.get("skipped"):
        raise ValueError(
            str(meta.get("error") or meta.get("source_errors") or meta["skipped"])
        )
    if "rows_added" not in meta or meta.get("dry_run") or not meta.get("source"):
        row.update(status="unverified", reason="no dated source check")
    else:
        row.update(
            source=meta["source"],
            rows_added=meta["rows_added"],
            latest_before=meta.get("latest_official"),
        )


def inspect_sources(root: Path, day: str, *, skip_l2=False, report=None) -> dict:
    if report and (
        report.get("date") != day or Path(report["root"]).resolve() != root.resolve()
    ):
        raise ValueError("run report does not match date or data root")
    pre = (report or {}).get("steps", {}).get("reference_pre", {}).get("datasets", {})
    evidence = dict(pre.get("financial_panels", {}))
    evidence["dividend_factors"] = pre.get("dividend_factors", {})
    results, symbols = {}, {}
    has_l2 = partition_path(root, L2, day).is_file()
    for rel in [*DAILY, *SNAPSHOTS, WEIGHTS, *FIN_REL_DIRS.values()]:
        row = results[rel] = {"status": "checked"}
        if rel == L2 and skip_l2:
            row["status"] = "deferred"
            continue
        try:
            if rel in DAILY:
                symbols[rel] = _inspect_day(root, rel, day, row)
                if rel.endswith("/l1_factors") and not has_l2:
                    row.update(status="proxy", reason="no same-day L2 net flow")
            elif rel in SNAPSHOTS:
                _snapshot(root, rel, day, row)
            elif rel == WEIGHTS:
                _weights(root, day, row)
            else:
                _panels(root, rel, day, row, evidence)
        except Exception as exc:  # one broken source must not hide the remaining 25
            row.update(status="failed", reason=str(exc))
            if isinstance(exc, FileNotFoundError):
                if rel.endswith("/factor_dictionary") and not has_l2:
                    row.update(
                        status="waiting_l2", reason="missing same-day L1/L2 core"
                    )
                elif rel.endswith("/margin_trading"):
                    row.update(status="pending", reason="missing target margin data")
    for rel, parent in (
        ("1_kline_data/daily_forward", "1_kline_data/daily_unadjusted"),
        ("1_kline_data/daily_backward", "1_kline_data/daily_unadjusted"),
        ("5_technical_derived/valuation", "1_kline_data/daily_forward"),
        ("5_technical_derived/technical_indicators", "1_kline_data/daily_forward"),
        ("5_technical_derived/market_sentiment", "1_kline_data/daily_forward"),
        ("6_ml_datasets/l1_factors", "6_ml_datasets/features_daily"),
        ("6_ml_datasets/factor_dictionary", L2),
        ("6_ml_datasets/etf_factors", ETF_KLINE),
    ):
        if rel not in symbols:
            continue
        if parent not in symbols:
            try:
                frame = pd.read_parquet(
                    partition_path(root, parent, day), columns=["symbol"]
                )
                symbols[parent] = set(frame.symbol)
            except Exception:
                symbols[parent] = set()
        if symbols[rel] != symbols[parent]:
            results[rel].update(
                status="failed", reason=f"symbol set differs from {parent}"
            )
    pipeline_issues = []
    for name, reason in (report or {}).get("issues", {}).items():
        rel = next((k for k in results if k.endswith("/" + name)), None)
        if rel is None:
            pipeline_issues.append(f"{name}: {reason}")
            continue
        row = results[rel]
        if row["status"] == "checked" or (
            row["status"] == "pending" and reason != "awaiting publication"
        ):
            row.update(status="failed", reason=str(reason))
    if has_l2 and not skip_l2 and results[L2]["status"] != "checked":
        for name in (L1, DICTIONARY):
            if results[name]["status"] == "checked":
                results[name].update(status="failed", reason="invalid L1/L2 input")
    features = "6_ml_datasets/features_daily"
    raw = "1_kline_data/daily_unadjusted"
    if features in symbols and raw in symbols:
        expected = {sym for sym in symbols[raw] if not sym.endswith(".BJ")}
        if symbols[features] != expected:
            results[features].update(
                status="failed", reason="features do not cover the SH/SZ stock universe"
            )
    return {
        "datasets": results,
        "counts": dict(Counter(r["status"] for r in results.values())),
        "issues": pipeline_issues
        + [
            f"{rel}: {row['reason']}"
            for rel, row in results.items()
            if row["status"] not in {"checked", "deferred"}
        ],
    }
