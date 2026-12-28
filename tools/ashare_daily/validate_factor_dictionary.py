#!/usr/bin/env python3
"""Validate self-built ``factor_dictionary`` snapshot against official QuantDB."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]

FAMILY_PREFIXES = (
    "Alpha101_",
    "Alpha191_",
    "JQ110_",
    "TDXGS_",
    "a158_",
    "a101_",
    "gtja_",
    "f13_",
    "feat_",
    "LOW",
    "VOLUME",
    "VWAP",
)


def _family(col: str) -> str:
    for p in FAMILY_PREFIXES:
        if col.startswith(p):
            return p
    return "other"


def _load(path: str | Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if df.empty or df["symbol"].isna().any() or df["symbol"].duplicated().any():
        raise ValueError(f"empty or invalid symbol set: {path}")
    df["symbol"] = df["symbol"].astype(str)
    return df.set_index("symbol").sort_index()


def validate(
    src_path: Path,
    ref_path: Path,
    l2_path: Path,
    *,
    out_json: Path | None = None,
    out_md: Path | None = None,
) -> dict:
    src = _load(src_path)
    ref = _load(ref_path)
    if ref.attrs.get("source") == "self_built_ashare_daily" or src_path.samefile(
        ref_path
    ):
        raise ValueError(f"expected an independent official reference: {ref_path}")
    if not src.index.equals(ref.index):
        raise ValueError("symbol sets differ")
    if not src.columns.equals(ref.columns):
        raise ValueError("column names or order differ")
    if ref.date.nunique(dropna=False) != 1 or not src.date.eq(ref.date).all():
        raise ValueError("snapshot dates differ or are invalid")
    l2_cols = set(pq.read_schema(l2_path).names)
    fd_cols = list(ref.columns)
    base = [c for c in fd_cols if c in l2_cols]
    extra = [c for c in fd_cols if c not in l2_cols]
    common = src.index.intersection(ref.index)
    stats: dict[str, dict] = {}
    for col in fd_cols:
        x = pd.to_numeric(src.loc[common, col], errors="coerce").to_numpy(float)
        y = pd.to_numeric(ref.loc[common, col], errors="coerce").to_numpy(float)
        both = np.isfinite(x) & np.isfinite(y)
        nan_mismatch = int((np.isfinite(x) != np.isfinite(y)).sum())
        if both.sum() == 0:
            stats[col] = {
                "n": 0,
                "exact": None,
                "close5e3": None,
                "rel": None,
                "maxdiff": None,
                "meddiff": None,
                "nan_mismatch": nan_mismatch,
            }
            continue
        diff = np.abs(x[both] - y[both])
        rel = diff / (np.abs(y[both]) + 1e-9)
        stats[col] = {
            "n": int(both.sum()),
            "exact": round(float((diff < 1e-5).mean()), 4),
            "close5e3": round(float((diff < 5e-3).mean()), 4),
            "rel": round(float((rel < 1e-4).mean()), 4),
            "maxdiff": float(diff.max()),
            "meddiff": float(np.median(diff)),
            "nan_mismatch": nan_mismatch,
        }
    families: dict[str, dict] = {}
    for col in extra:
        f = _family(col)
        families.setdefault(f, {"columns": []})["columns"].append(col)
    for info in families.values():
        cols = info["columns"]
        valid = [
            stats[c] for c in cols if stats.get(c) and stats[c].get("exact") is not None
        ]
        exact = [s["exact"] for s in valid]
        close = [s["close5e3"] for s in valid]
        rel = [s["rel"] for s in valid]
        info.update(
            {
                "n_columns": len(cols),
                "evaluated": len(valid),
                "exact_mean": round(float(np.mean(exact)), 4) if exact else None,
                "close5e3_mean": round(float(np.mean(close)), 4) if close else None,
                "rel_mean": round(float(np.mean(rel)), 4) if rel else None,
                "columns_exact_99": int(sum(e >= 0.99 for e in exact)),
                "columns_close_99": int(sum(e >= 0.99 for e in close)),
                "columns_low": [
                    c
                    for c in cols
                    if stats.get(c)
                    and stats[c].get("exact") is not None
                    and stats[c]["exact"] < 0.5
                ],
            }
        )
    base_stats = [
        stats[c] for c in base if stats.get(c) and stats[c].get("exact") is not None
    ]
    extra_valid = [
        stats[c] for c in extra if stats.get(c) and stats[c].get("exact") is not None
    ]
    result = {
        "rows_src": int(len(src)),
        "rows_ref": int(len(ref)),
        "rows_overlap": int(len(common)),
        "columns": len(fd_cols) + 1,  # symbol is the index during comparison
        "compared_columns": len(fd_cols),
        "base_columns": int(len(base)),
        "base_columns_identical": sum(
            s["maxdiff"] == 0 and not s["nan_mismatch"] for s in base_stats
        ),
        "schema_equal": pq.read_schema(src_path).equals(pq.read_schema(ref_path)),
        "extra_column_count": len(extra),
        "extra_columns_exact_all": sum(
            s["maxdiff"] < 1e-5 and not s["nan_mismatch"] for s in extra_valid
        ),
        "extra_columns_close_all": sum(
            s["maxdiff"] < 0.005 and not s["nan_mismatch"] for s in extra_valid
        ),
        "extra_nan_mismatch": sum(stats[c]["nan_mismatch"] for c in extra),
        "base_all_exact_99_9": bool(
            len(base_stats) == len(base)
            and all(s["exact"] >= 0.999 and not s["nan_mismatch"] for s in base_stats)
        ),
        "base_exact_mean": round(float(np.mean([s["exact"] for s in base_stats])), 4)
        if base_stats
        else None,
        "extra_exact_mean": round(float(np.mean([s["exact"] for s in extra_valid])), 4)
        if extra_valid
        else None,
        "extra_close5e3_mean": round(
            float(np.mean([s["close5e3"] for s in extra_valid])), 4
        )
        if extra_valid
        else None,
        "extra_columns_exact_99": int(sum(s["exact"] >= 0.99 for s in extra_valid)),
        "extra_columns_close_99": int(sum(s["close5e3"] >= 0.99 for s in extra_valid)),
        "families": {
            k: {kk: vv for kk, vv in v.items() if kk != "columns"}
            for k, v in sorted(families.items())
        },
        "extra_columns": {c: stats[c] for c in extra},
    }
    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    if out_md:
        lines = [
            f"# factor_dictionary 自建快照核对报告（{ref.date.iloc[0]:%Y-%m-%d}）",
            "",
            f"- 构建分区：`{src_path}`",
            f"- 官方基准：`{ref_path}`",
            f"- 行数：src={len(src)} / ref={len(ref)}，symbol 交集 {len(common)}",
            f"- 列数：{len(fd_cols) + 1}（symbol + 基础列 {len(base)} + 公式扩展列 {len(extra)}），字段类型一致 {result['schema_equal']}",
            f"- 公式列全部有效行误差 < 1e-5 的有 {result['extra_columns_exact_all']} 列，"
            f"< 0.005 的有 {result['extra_columns_close_all']} 列，空值错位 {result['extra_nan_mismatch']} 处。",
            f"- 基础列全部 >=99.9% 精确匹配：{result['base_all_exact_99_9']}（平均 exact={result['base_exact_mean']}）",
            f"- 扩展列平均 exact={result['extra_exact_mean']}，平均 abs<0.005={result['extra_close5e3_mean']}；exact>=0.99 列 {result['extra_columns_exact_99']}，abs<0.005>=0.99 列 {result['extra_columns_close_99']}",
            "",
            "## 按因子族汇总",
            "",
            "| 族 | 列数 | 可计算 | exact 均值 | abs<0.005 均值 | exact>=0.99 列 | abs<0.005>=0.99 列 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for f, info in result["families"].items():
            lines.append(
                f"| {f} | {info['n_columns']} | {info['evaluated']} | {info['exact_mean']} | "
                f"{info['close5e3_mean']} | {info['columns_exact_99']} | {info['columns_close_99']} |"
            )
        lines += [
            "",
            "## 公式列差异（绝对误差 ≥ 1e-5 或缺失状态不同）",
            "",
            "| 列 | n | exact | abs<0.005 | rel1e-4 | maxdiff | meddiff | nan_mismatch |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        low = [
            (c, stats[c])
            for c in extra
            if stats[c]["nan_mismatch"] or (stats[c]["maxdiff"] or 0) >= 1e-5
        ]
        for c, s in sorted(low, key=lambda z: z[1]["exact"] or 0):
            lines.append(
                f"| {c} | {s['n']} | {s['exact']} | {s['close5e3']} | {s['rel']} | "
                f"{s['maxdiff']} | {s['meddiff']} | {s['nan_mismatch']} |"
            )
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--date", default="20261218", help="trading day YYYYMMDD")
    ap.add_argument("--src", type=Path)
    ap.add_argument("--ref", type=Path)
    ap.add_argument("--l2", type=Path)
    ap.add_argument(
        "--out-json", default=str(REPO_ROOT / "temp/factor_dictionary_validate.json")
    )
    ap.add_argument(
        "--out-md",
        default=str(REPO_ROOT / "temp/factor_dictionary_validate.md"),
    )
    args = ap.parse_args()
    date = pd.Timestamp(args.date).strftime("%Y%m%d")
    part = Path(f"dt={date}") / "data.parquet"
    official = REPO_ROOT / "data/quantdb/6_ml_datasets"
    built = REPO_ROOT / "data/ashare_build/reference/6_ml_datasets"
    res = validate(
        args.src or built / "factor_dictionary" / part,
        args.ref or official / "factor_dictionary" / part,
        args.l2 or official / "l1_l2_factors" / part,
        out_json=Path(args.out_json),
        out_md=Path(args.out_md),
    )
    print(
        json.dumps(
            {
                k: res[k]
                for k in (
                    "rows_overlap",
                    "columns",
                    "schema_equal",
                    "base_columns_identical",
                    "extra_columns_exact_all",
                    "extra_columns_close_all",
                    "extra_nan_mismatch",
                    "base_all_exact_99_9",
                    "base_exact_mean",
                    "extra_exact_mean",
                    "extra_close5e3_mean",
                    "extra_columns_exact_99",
                    "extra_columns_close_99",
                )
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
