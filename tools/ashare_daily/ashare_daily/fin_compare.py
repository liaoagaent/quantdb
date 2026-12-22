"""Cross-source comparison against QuantDB official financial history."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .fin_schema import DATE_COLUMNS, FIN_REL_DIRS, dataset_columns

log = logging.getLogger(__name__)

DEFAULT_ABS_TOL = 0.011
DEFAULT_REL_TOL = 2e-5


def _key_columns(dataset: str) -> list[str]:
    if dataset in {"dividend_factors", "etf_adjust_factors"}:
        return ["Symbol", "time"]
    return ["Symbol", "m_timetag"]


def _normalize_keys(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    out = df.copy()
    if "Symbol" in out.columns:
        out["Symbol"] = out["Symbol"].astype(str).str.upper()
    if dataset in {"dividend_factors", "etf_adjust_factors"}:
        out["time"] = pd.to_datetime(out["time"]).dt.strftime("%Y-%m-%d")
    else:
        if "m_timetag" in out.columns:
            out["m_timetag"] = (
                out["m_timetag"].astype(str).str.replace(r"\D", "", regex=True).str[:8]
            )
        if "m_anntime" in out.columns:
            out["m_anntime"] = (
                out["m_anntime"].astype(str).str.replace(r"\D", "", regex=True).str[:8]
            )
    return out


class _ColumnStats:
    def __init__(self) -> None:
        self.ref_nonnull = 0
        self.src_nonnull = 0
        self.both_nonnull = 0
        self.mismatch = 0
        self.missing_src = 0
        self.extra_src = 0
        self.max_abs_diff = 0.0
        self.diff_sum = 0.0
        self.examples: list[dict[str, Any]] = []

    def update_numeric(
        self,
        keys: pd.DataFrame,
        ref: np.ndarray,
        src: np.ndarray,
        *,
        abs_tol: float,
        rel_tol: float,
        col: str,
        max_examples: int = 3,
    ) -> None:
        ref_num = pd.to_numeric(pd.Series(ref), errors="coerce").to_numpy(float)
        src_num = pd.to_numeric(pd.Series(src), errors="coerce").to_numpy(float)
        ref_nn = np.isfinite(ref_num)
        src_nn = np.isfinite(src_num)
        both = ref_nn & src_nn
        self.ref_nonnull += int(ref_nn.sum())
        self.src_nonnull += int(src_nn.sum())
        self.both_nonnull += int(both.sum())
        self.missing_src += int((ref_nn & ~src_nn).sum())
        self.extra_src += int((~ref_nn & src_nn).sum())
        if both.any():
            diff = np.abs(ref_num[both] - src_num[both])
            tol = np.maximum(abs_tol, np.abs(ref_num[both]) * rel_tol)
            bad = diff > tol
            self.mismatch += int(bad.sum())
            if len(diff):
                local_max = float(np.nanmax(diff))
                self.max_abs_diff = max(self.max_abs_diff, local_max)
                self.diff_sum += float(np.nansum(diff))
            if bad.any() and len(self.examples) < max_examples:
                bad_idx = np.where(both)[0][bad]
                for i in bad_idx[: max_examples - len(self.examples)]:
                    self.examples.append(
                        {
                            "key": {
                                k: str(keys.iloc[i][k]) for k in keys.columns
                            },
                            "col": col,
                            "ref": float(ref_num[i]),
                            "src": float(src_num[i]),
                            "abs_diff": float(abs(ref_num[i] - src_num[i])),
                        }
                    )

    def update_exact(
        self,
        keys: pd.DataFrame,
        ref: Iterable[Any],
        src: Iterable[Any],
        *,
        col: str,
        max_examples: int = 3,
    ) -> None:
        ref_arr = pd.Series(ref).fillna("").astype(str).to_numpy()
        src_arr = pd.Series(src).fillna("").astype(str).to_numpy()
        ref_nn = ref_arr != ""
        src_nn = src_arr != ""
        both = ref_nn & src_nn
        self.ref_nonnull += int(ref_nn.sum())
        self.src_nonnull += int(src_nn.sum())
        self.both_nonnull += int(both.sum())
        self.missing_src += int((ref_nn & ~src_nn).sum())
        self.extra_src += int((~ref_nn & src_nn).sum())
        eq = ref_arr == src_arr
        bad = both & ~eq
        self.mismatch += int(bad.sum())
        if bad.any() and len(self.examples) < max_examples:
            for i in np.where(bad)[0][: max_examples - len(self.examples)]:
                self.examples.append(
                    {
                        "key": {k: str(keys.iloc[i][k]) for k in keys.columns},
                        "col": col,
                        "ref": str(ref_arr[i]),
                        "src": str(src_arr[i]),
                    }
                )

    def to_dict(self) -> dict[str, Any]:
        compared = self.both_nonnull
        matches = max(compared - self.mismatch, 0)
        return {
            "ref_nonnull": self.ref_nonnull,
            "src_nonnull": self.src_nonnull,
            "both_nonnull": self.both_nonnull,
            "mismatch": self.mismatch,
            "missing_src": self.missing_src,
            "extra_src": self.extra_src,
            "match_ratio": round(matches / compared, 6) if compared else None,
            "recall": round(matches / self.ref_nonnull, 6)
            if self.ref_nonnull
            else None,
            "match_ratio_compared": round(matches / compared, 6)
            if compared
            else None,
            "coverage": round(self.src_nonnull / self.ref_nonnull, 6)
            if self.ref_nonnull
            else None,
            "max_abs_diff": round(self.max_abs_diff, 6),
            "mean_abs_diff": round(self.diff_sum / compared, 6)
            if compared
            else 0.0,
            "examples": self.examples,
        }


def compare_frames(
    src_df: pd.DataFrame,
    ref_df: pd.DataFrame,
    dataset: str,
    *,
    columns: list[str] | None = None,
    abs_tol: float = DEFAULT_ABS_TOL,
    rel_tol: float = DEFAULT_REL_TOL,
) -> dict[str, Any]:
    """Compare source versus reference frame keyed by symbol + date."""
    keys = _key_columns(dataset)
    expected = dataset_columns(dataset)
    cols = columns or [
        c for c in expected if c not in keys
    ]
    src = _normalize_keys(src_df, dataset)
    ref = _normalize_keys(ref_df, dataset)
    for key in keys:
        if key not in src.columns:
            src[key] = ""
        if key not in ref.columns:
            ref[key] = ""
    ref = ref.drop_duplicates(keys, keep="last")
    src = src.drop_duplicates(keys, keep="last")
    ref_cols = set(ref.columns)
    src_rename = {
        c: f"{c}__src" for c in src.columns if c not in keys and c in ref_cols
    }
    src_renamed = src.rename(columns=src_rename)
    merged = ref.merge(
        src_renamed, on=keys, how="outer", suffixes=("", "__src"), indicator=True
    )
    key_frame = merged[keys].reset_index(drop=True)
    col_stats: dict[str, Any] = {}
    for col in cols:
        if col in merged.columns and col in ref_cols:
            ref_vals = merged[col].to_numpy()
        else:
            ref_vals = np.full(len(merged), np.nan)
        src_col = f"{col}__src" if f"{col}__src" in merged.columns else None
        if src_col is not None:
            src_vals = merged[src_col].to_numpy()
        elif col in src.columns and col not in ref_cols:
            src_vals = merged[col].to_numpy()
        else:
            src_vals = np.full(len(merged), np.nan)
        stats = _ColumnStats()
        if col in DATE_COLUMNS or col == "type" or col == "time":
            stats.update_exact(key_frame, ref_vals, src_vals, col=col)
        elif col == "adj_factor":
            stats.update_numeric(
                key_frame,
                ref_vals,
                src_vals,
                abs_tol=1.5e-4,
                rel_tol=1e-4,
                col=col,
            )
        else:
            stats.update_numeric(
                key_frame,
                ref_vals,
                src_vals,
                abs_tol=abs_tol,
                rel_tol=rel_tol,
                col=col,
            )
        col_stats[col] = stats.to_dict()
    missing_in_src = int((merged["_merge"] == "left_only").sum())
    extra_in_src = int((merged["_merge"] == "right_only").sum())
    ref_rows = int(len(ref))
    matched_rows = int((merged["_merge"] == "both").sum())
    return {
        "dataset": dataset,
        "ref_rows": ref_rows,
        "src_rows": int(len(src)),
        "matched_rows": matched_rows,
        "missing_in_src": missing_in_src,
        "extra_in_src": extra_in_src,
        "row_coverage": round(matched_rows / ref_rows, 6) if ref_rows else None,
        "columns": col_stats,
    }


def _read_parquet_columns(path: Path, columns: list[str] | None) -> pd.DataFrame:
    try:
        return pd.read_parquet(path, columns=columns)
    except Exception:
        return pd.read_parquet(path)


def compare_directories(
    src_root: str | Path,
    ref_root: str | Path,
    dataset: str,
    *,
    rel_dir: str | None = None,
    columns: list[str] | None = None,
    symbols: Iterable[str] | None = None,
    abs_tol: float = DEFAULT_ABS_TOL,
    rel_tol: float = DEFAULT_REL_TOL,
) -> dict[str, Any]:
    """Compare two per-symbol parquet directories without loading all rows."""
    rel = rel_dir or FIN_REL_DIRS[dataset]
    src_dir = Path(src_root) / rel
    ref_dir = Path(ref_root) / rel
    keys = _key_columns(dataset)
    expected = dataset_columns(dataset)
    cols = columns or [c for c in expected if c not in keys]
    ref_files = sorted(ref_dir.glob("*.parquet"))
    if symbols is not None:
        wanted = {str(s).upper() for s in symbols}
        ref_files = [f for f in ref_files if f.stem.upper() in wanted]
    accum = {c: _ColumnStats() for c in cols}
    ref_rows = src_rows = matched_rows = missing_rows = extra_rows = 0
    src_symbols = {p.stem.upper() for p in src_dir.glob("*.parquet")} if src_dir.is_dir() else set()
    ref_symbols = {f.stem.upper() for f in ref_files}
    for path in ref_files:
        symbol = path.stem.upper()
        ref_df = _read_parquet_columns(path, None)
        ref_rows += len(ref_df)
        src_path = src_dir / f"{symbol}.parquet"
        if not src_path.is_file():
            missing_rows += len(ref_df)
            for c in cols:
                if c not in ref_df.columns:
                    continue
                ref_vals = ref_df[c].to_numpy()
                if c in DATE_COLUMNS or c in {"type", "time"}:
                    accum[c].update_exact(
                        _normalize_keys(ref_df, dataset)[keys], ref_vals, [""] * len(ref_df), col=c, max_examples=0
                    )
                elif c == "adj_factor":
                    accum[c].update_numeric(
                        _normalize_keys(ref_df, dataset)[keys], ref_vals, [np.nan] * len(ref_df), abs_tol=1.5e-4, rel_tol=1e-4, col=c, max_examples=0
                    )
                else:
                    accum[c].update_numeric(
                        _normalize_keys(ref_df, dataset)[keys], ref_vals, [np.nan] * len(ref_df), abs_tol=abs_tol, rel_tol=rel_tol, col=c, max_examples=0
                    )
            continue
        src_df = _read_parquet_columns(src_path, None)
        src_rows += len(src_df)
        ref_n = _normalize_keys(ref_df, dataset)
        src_n = _normalize_keys(src_df, dataset)
        ref_n = ref_n.drop_duplicates(keys, keep="last")
        src_n = src_n.drop_duplicates(keys, keep="last")
        joined = ref_n.merge(
            src_n, on=keys, how="outer", suffixes=("", "__src"), indicator=True
        )
        matched_rows += int((joined["_merge"] == "both").sum())
        missing_here = int((joined["_merge"] == "left_only").sum())
        extra_here = int((joined["_merge"] == "right_only").sum())
        missing_rows += missing_here
        extra_rows += extra_here
        all_keys = joined[keys].reset_index(drop=True)
        for c in cols:
            ref_vals = (
                joined[c].to_numpy()
                if c in joined.columns
                else np.full(len(joined), np.nan)
            )
            if f"{c}__src" in joined.columns:
                src_vals = joined[f"{c}__src"].to_numpy()
            elif c in src_n.columns and c not in ref_n.columns:
                src_vals = joined[c].to_numpy()
            else:
                src_vals = np.full(len(joined), np.nan)
            if c in DATE_COLUMNS or c in {"type", "time"}:
                accum[c].update_exact(all_keys, ref_vals, src_vals, col=c)
            elif c == "adj_factor":
                accum[c].update_numeric(
                    all_keys, ref_vals, src_vals, abs_tol=1.5e-4, rel_tol=1e-4, col=c
                )
            else:
                accum[c].update_numeric(
                    all_keys,
                    ref_vals,
                    src_vals,
                    abs_tol=abs_tol,
                    rel_tol=rel_tol,
                    col=c,
                )
    extra_symbols = sorted(src_symbols - ref_symbols)
    return {
        "dataset": dataset,
        "ref_rows": ref_rows,
        "src_rows": src_rows,
        "matched_rows": matched_rows,
        "missing_in_src": missing_rows,
        "extra_in_src": extra_rows,
        "extra_symbols": extra_symbols[:20],
        "row_coverage": round(matched_rows / ref_rows, 6) if ref_rows else None,
        "columns": {c: a.to_dict() for c, a in accum.items()},
    }


def compare_against_quantdb(
    src_root: str | Path,
    quantdb_root: str | Path,
    dataset: str,
    *,
    columns: list[str] | None = None,
    symbols: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Compare source directory against official directory under ``quantdb_root``."""
    src_dir = Path(src_root) / FIN_REL_DIRS[dataset]
    ref_dir = Path(quantdb_root) / FIN_REL_DIRS[dataset]
    if not src_dir.is_dir():
        raise FileNotFoundError(f"source dataset directory not found: {src_dir}")
    try:
        import duckdb

        return compare_directories_duckdb(
            src_root,
            quantdb_root,
            dataset,
            columns=columns,
            symbols=symbols,
            duckdb_module=duckdb,
        )
    except ImportError:  # pragma: no cover - fallback when duckdb unavailable
        return compare_directories(
            src_root,
            quantdb_root,
            dataset,
            columns=columns,
            symbols=symbols,
        )


def compare_directories_duckdb(
    src_root: str | Path,
    ref_root: str | Path,
    dataset: str,
    *,
    columns: list[str] | None = None,
    symbols: Iterable[str] | None = None,
    abs_tol: float = DEFAULT_ABS_TOL,
    rel_tol: float = DEFAULT_REL_TOL,
    duckdb_module: Any = None,
) -> dict[str, Any]:
    """Fast directory comparison via a DuckDB full outer join."""
    import duckdb

    con = (duckdb_module or duckdb).connect()
    con.execute("PRAGMA threads=8")
    con.execute("PRAGMA memory_limit='1500MB'")
    rel = FIN_REL_DIRS[dataset]
    src_dir = Path(src_root) / rel
    ref_dir = Path(ref_root) / rel
    keys = _key_columns(dataset)
    expected = dataset_columns(dataset)
    cols = columns or [c for c in expected if c not in keys]

    ref_glob = str(ref_dir / "*.parquet").replace("\\", "/").replace("'", "''")
    src_glob = str(src_dir / "*.parquet").replace("\\", "/").replace("'", "''")
    con.execute(
        f"CREATE OR REPLACE TEMP VIEW ref_raw AS "
        f"SELECT * FROM read_parquet('{ref_glob}', union_by_name=true)"
    )
    con.execute(
        f"CREATE OR REPLACE TEMP VIEW src_raw AS "
        f"SELECT * FROM read_parquet('{src_glob}')"
    )
    ref_info = con.execute("DESCRIBE SELECT * FROM ref_raw").fetchall()
    src_info = con.execute("DESCRIBE SELECT * FROM src_raw").fetchall()
    ref_cols = {row[0] for row in ref_info}
    src_cols = {row[0] for row in src_info}
    if symbols is not None:
        wanted = [str(s).upper() for s in symbols]
        placeholders = ", ".join("?" for _ in wanted)
        con.execute(
            f"CREATE OR REPLACE TEMP VIEW ref AS SELECT * FROM ref_raw "
            f"WHERE upper(CAST(\"Symbol\" AS VARCHAR)) IN ({placeholders})",
            wanted,
        )
        con.execute(
            f"CREATE OR REPLACE TEMP VIEW src AS SELECT * FROM src_raw "
            f"WHERE upper(CAST(\"Symbol\" AS VARCHAR)) IN ({placeholders})",
            wanted,
        )
    else:
        con.execute("CREATE OR REPLACE TEMP VIEW ref AS SELECT * FROM ref_raw")
        con.execute("CREATE OR REPLACE TEMP VIEW src AS SELECT * FROM src_raw")

    date_expr = "'%Y-%m-%d'"
    if dataset in {"dividend_factors", "etf_adjust_factors"}:
        date_expr = (
            "strftime(CAST(\"time\" AS TIMESTAMP), '%Y-%m-%d')"
        )
    else:
        date_expr = 'CAST("m_timetag" AS VARCHAR)'
    exact_cols = set(DATE_COLUMNS) | {"type", "time"}
    join_cols = []
    for idx, col in enumerate(cols):
        is_numeric = col not in exact_cols
        ref_expr = _column_expr("r", col, col in ref_cols, dataset, is_numeric)
        src_expr = _column_expr("s", col, col in src_cols, dataset, is_numeric)
        join_cols.append(f"{ref_expr} AS ref__{idx}")
        join_cols.append(f"{src_expr} AS src__{idx}")
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE fin_join AS SELECT "
        f"COALESCE(r.__sym, s.__sym) AS __sym, "
        f"COALESCE(r.__date, s.__date) AS __date, "
        + ", ".join(
            join_cols
            + ["(r.__sym IS NOT NULL) AS __in_ref", "(s.__sym IS NOT NULL) AS __in_src"]
        )
        + " FROM (SELECT *, upper(CAST(\"Symbol\" AS VARCHAR)) AS __sym, "
        f"{date_expr} AS __date FROM ref) r "
        "FULL OUTER JOIN (SELECT *, upper(CAST(\"Symbol\" AS VARCHAR)) AS __sym, "
        f"{date_expr} AS __date FROM src) s "
        "ON r.__sym = s.__sym AND r.__date = s.__date"
    )
    row = con.execute(
        "SELECT COUNT(*) AS n, "
        "SUM(CASE WHEN __in_ref AND __in_src THEN 1 ELSE 0 END) AS matched, "
        "SUM(CASE WHEN __in_ref AND NOT __in_src THEN 1 ELSE 0 END) AS missing, "
        "SUM(CASE WHEN __in_src AND NOT __in_ref THEN 1 ELSE 0 END) AS extra "
        "FROM fin_join"
    ).fetchone()
    _, matched_rows, missing_rows, extra_rows = row
    ref_rows = con.execute("SELECT COUNT(*) FROM ref").fetchone()[0]
    src_rows = con.execute("SELECT COUNT(*) FROM src").fetchone()[0]
    ref_rows = int(ref_rows or 0)
    src_rows = int(src_rows or 0)
    matched_rows = int(matched_rows or 0)
    agg_exprs = []
    for idx, col in enumerate(cols):
        rj, sj = f"ref__{idx}", f"src__{idx}"
        if col in exact_cols:
            agg_exprs.extend(
                [
                    f"COUNT({rj}) AS ref_nn__{idx}",
                    f"COUNT({sj}) AS src_nn__{idx}",
                    f"COUNT(*) FILTER (WHERE {rj} IS NOT NULL AND {sj} IS NOT NULL) "
                    f"AS both__{idx}",
                    f"COUNT(*) FILTER (WHERE {rj} IS NOT NULL AND {sj} IS NOT NULL "
                    f"AND {rj} <> {sj}) AS mismatch__{idx}",
                    f"COUNT(*) FILTER (WHERE {rj} IS NOT NULL AND {sj} IS NULL) "
                    f"AS missing__{idx}",
                    f"COUNT(*) FILTER (WHERE {rj} IS NULL AND {sj} IS NOT NULL) "
                    f"AS extra__{idx}",
                ]
            )
        else:
            atol, rtol = (
                (1.5e-4, 1e-4) if col == "adj_factor" else (abs_tol, rel_tol)
            )
            rnum, snum = f"TRY_CAST({rj} AS DOUBLE)", f"TRY_CAST({sj} AS DOUBLE)"
            agg_exprs.extend(
                [
                    f"COUNT({rj}) AS ref_nn__{idx}",
                    f"COUNT({sj}) AS src_nn__{idx}",
                    f"COUNT(*) FILTER (WHERE {rnum} IS NOT NULL AND "
                    f"{snum} IS NOT NULL) AS both__{idx}",
                    f"COUNT(*) FILTER (WHERE {rnum} IS NOT NULL AND "
                    f"{snum} IS NOT NULL AND ABS({rnum} - {snum}) > "
                    f"GREATEST({atol}, ABS({rnum}) * {rtol})) AS mismatch__{idx}",
                    f"COALESCE(MAX(ABS({rnum} - {snum})) FILTER (WHERE "
                    f"{rnum} IS NOT NULL AND {snum} IS NOT NULL), 0) "
                    f"AS maxdiff__{idx}",
                    f"COALESCE(SUM(ABS({rnum} - {snum})) FILTER (WHERE "
                    f"{rnum} IS NOT NULL AND {snum} IS NOT NULL), 0) "
                    f"AS sumdiff__{idx}",
                ]
            )
    agg_row = con.execute("SELECT " + ", ".join(agg_exprs) + " FROM fin_join").fetchone()
    agg = {
        agg_exprs[i].split(" AS ")[-1]: agg_row[i]
        for i in range(len(agg_exprs))
    }
    col_stats: dict[str, Any] = {}
    need_examples: list[tuple[int, str]] = []
    for idx, col in enumerate(cols):
        ref_nn = int(agg.get(f"ref_nn__{idx}") or 0)
        src_nn = int(agg.get(f"src_nn__{idx}") or 0)
        both = int(agg.get(f"both__{idx}") or 0)
        mismatch = int(agg.get(f"mismatch__{idx}") or 0)
        if col in exact_cols:
            missing_src = int(agg.get(f"missing__{idx}") or 0)
            extra_src = int(agg.get(f"extra__{idx}") or 0)
            max_diff = 0.0
            mean_diff = 0.0
        else:
            missing_src = max(ref_nn - both, 0)
            extra_src = max(src_nn - both, 0)
            max_diff = float(agg.get(f"maxdiff__{idx}") or 0.0)
            mean_diff = (
                float(agg.get(f"sumdiff__{idx}") or 0.0) / both if both else 0.0
            )
        matches = max(both - mismatch, 0)
        extra: list[dict[str, Any]] = []
        if mismatch > 0:
            need_examples.append((idx, col))
        col_stats[col] = {
            "ref_nonnull": ref_nn,
            "src_nonnull": src_nn,
            "both_nonnull": both,
            "mismatch": mismatch,
            "missing_src": missing_src,
            "extra_src": extra_src,
            "match_ratio": round(matches / both, 6) if both else None,
            "recall": round(matches / ref_nn, 6) if ref_nn else None,
            "match_ratio_compared": round(matches / both, 6) if both else None,
            "coverage": round(src_nn / ref_nn, 6) if ref_nn else None,
            "max_abs_diff": round(max_diff, 6),
            "mean_abs_diff": round(mean_diff, 6),
            "examples": extra,
        }
    for idx, col in need_examples[:40]:
        rj, sj = f"ref__{idx}", f"src__{idx}"
        if col in exact_cols:
            cond = f"{rj} IS NOT NULL AND {sj} IS NOT NULL AND {rj} <> {sj}"
            q = [
                f"\"__sym\", \"__date\", {rj} AS ref_v, {sj} AS src_v, NULL AS diff_v "
                f"FROM fin_join WHERE {cond} LIMIT 3"
            ]
        else:
            atol, rtol = (
                (1.5e-4, 1e-4) if col == "adj_factor" else (abs_tol, rel_tol)
            )
            rnum, snum = f"TRY_CAST({rj} AS DOUBLE)", f"TRY_CAST({sj} AS DOUBLE)"
            cond = (
                f"{rnum} IS NOT NULL AND {snum} IS NOT NULL AND "
                f"ABS({rnum} - {snum}) > GREATEST({atol}, ABS({rnum}) * {rtol})"
            )
            q = [
                f"\"__sym\", \"__date\", {rnum} AS ref_v, {snum} AS src_v, "
                f"ABS({rnum} - {snum}) AS diff_v FROM fin_join WHERE {cond} LIMIT 3"
            ]
        for sym, date_key, ref_v, src_v, diff_v in con.execute(
            "SELECT " + ", ".join(q)
        ).fetchall():
            example: dict[str, Any] = {
                "key": {
                    "Symbol": str(sym),
                    "time" if dataset in {"dividend_factors", "etf_adjust_factors"} else "m_timetag": str(date_key),
                },
                "col": col,
                "ref": float(ref_v) if col not in exact_cols and ref_v is not None else ref_v,
                "src": float(src_v) if col not in exact_cols and src_v is not None else src_v,
            }
            if diff_v is not None:
                example["abs_diff"] = float(diff_v)
            col_stats[col]["examples"].append(example)
    con.close()
    return {
        "dataset": dataset,
        "ref_rows": ref_rows,
        "src_rows": src_rows,
        "matched_rows": matched_rows,
        "missing_in_src": int(missing_rows or 0),
        "extra_in_src": int(extra_rows or 0),
        "row_coverage": round(matched_rows / ref_rows, 6) if ref_rows else None,
        "columns": col_stats,
    }


def _column_expr(
    alias: str,
    col: str,
    in_table: bool,
    dataset: str,
    is_numeric: bool,
) -> str:
    """Return SQL expression for one column normalized for comparison."""
    if not in_table:
        return "CAST(NULL AS DOUBLE)" if is_numeric else "CAST(NULL AS VARCHAR)"
    q = f'"{col}"'
    if col == "time" and dataset in {"dividend_factors", "etf_adjust_factors"}:
        return f"strftime(CAST({alias}.{q} AS TIMESTAMP), '%Y-%m-%d')"
    if is_numeric:
        return f"TRY_CAST({alias}.{q} AS DOUBLE)"
    return f"NULLIF(TRIM(CAST({alias}.{q} AS VARCHAR)), '')"


def summarize_result(result: dict[str, Any]) -> dict[str, Any]:
    cols = result["columns"]
    fully_matched = 0
    checked_cols = 0
    uncovered_cols = 0
    low_cols: list[dict[str, Any]] = []
    for col, stats in cols.items():
        if stats["ref_nonnull"] == 0 and stats["src_nonnull"] == 0:
            continue
        if stats["src_nonnull"] == 0 and stats["ref_nonnull"] > 0:
            uncovered_cols += 1
            continue
        checked_cols += 1
        ratio = stats["match_ratio"]
        if ratio is not None and ratio >= 0.999:
            fully_matched += 1
        else:
            low_cols.append(
                {
                    "col": col,
                    "match_ratio": ratio,
                    "recall": stats["recall"],
                    "coverage": stats["coverage"],
                    "mismatch": stats["mismatch"],
                    "missing_src": stats["missing_src"],
                    "max_abs_diff": stats["max_abs_diff"],
                }
            )
    low_cols.sort(key=lambda x: (x["match_ratio"] if x["match_ratio"] is not None else 2))
    return {
        "dataset": result["dataset"],
        "ref_rows": result["ref_rows"],
        "matched_rows": result["matched_rows"],
        "missing_in_src": result["missing_in_src"],
        "extra_in_src": result["extra_in_src"],
        "row_coverage": result["row_coverage"],
        "covered_columns": checked_cols,
        "uncovered_columns": uncovered_cols,
        "columns_match_ge_99_9": fully_matched,
        "lowest_columns": low_cols[:15],
    }


def render_markdown(
    results: dict[str, dict[str, Any]],
    *,
    title: str,
    metadata: dict[str, Any] | None = None,
) -> str:
    lines = [f"# {title}", ""]
    if metadata:
        for k, v in metadata.items():
            lines.append(f"- {k}: {v}")
        lines.append("")
    lines.append(
        "| 数据集 | 基准行数 | 匹配行数 | 缺失行 | 额外行 | 行覆盖率 | "
        "覆盖列 | 未覆盖列 | 列匹配>=99.9% |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    summaries = {}
    for ds, res in results.items():
        s = summarize_result(res)
        summaries[ds] = s
        lines.append(
            f"| {ds} | {s['ref_rows']} | {s['matched_rows']} | "
            f"{s['missing_in_src']} | {s['extra_in_src']} | "
            f"{s['row_coverage']} | {s['covered_columns']} | "
            f"{s['uncovered_columns']} | {s['columns_match_ge_99_9']} |"
        )
    lines.append("")
    for ds, s in summaries.items():
        lines.append(f"## {ds}")
        lines.append("")
        if not s["lowest_columns"]:
            lines.append("所有有值列 match_ratio >= 99.9%。")
            lines.append("")
            continue
        lines.append("| 列 | match_ratio | recall | coverage | mismatch | missing_src | max_abs_diff |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for item in s["lowest_columns"]:
            lines.append(
                f"| {item['col']} | {item['match_ratio']} | {item.get('recall')} | "
                f"{item['coverage']} | {item['mismatch']} | "
                f"{item['missing_src']} | {item['max_abs_diff']} |"
            )
        lines.append("")
    return "\n".join(lines)


def load_source_dataset(
    dataset: str,
    source: str,
    *,
    root: str | Path | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Convenience loader for Tushare local source."""
    if source == "tushare":
        from .tushare_fin import load_tushare_dataset

        kwargs = {}
        if root is not None:
            kwargs["root"] = root
        return load_tushare_dataset(
            dataset, start_date=start_date, end_date=end_date, **kwargs
        )
    raise ValueError(f"unsupported source: {source}")
