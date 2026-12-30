#!/usr/bin/env python3
"""Validate self-built ``etf_factors`` snapshot against official QuantDB."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
BASE_COLS = ("symbol", "date", "time", "open", "high", "low", "close", "volume", "amount")


def _load(path: str | Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if df.empty or df["symbol"].isna().any() or df["symbol"].duplicated().any():
        raise ValueError(f"empty or invalid ETF symbol keys: {path}")
    df["symbol"] = df["symbol"].astype(str)
    return df.set_index("symbol").sort_index()


def validate(
    src_path: Path,
    ref_path: Path,
    *,
    out_json: Path | None = None,
    out_md: Path | None = None,
) -> dict:
    src = _load(src_path)
    ref = _load(ref_path)
    common = src.index.intersection(ref.index)
    cols = list(ref.columns)
    stats: dict[str, dict | None] = {}
    for col in cols:
        if col not in src.columns:
            stats[col] = None
            continue
        a = src.loc[common, col]
        b = ref.loc[common, col]
        if col in ("date", "time"):
            unequal = ~((a == b) | (a.isna() & b.isna()))
            stats[col] = {
                "kind": "datetime",
                "equal_ratio": round(float((~unequal).mean()), 6),
                "different": int(unequal.sum()),
                "nan_mismatch": int((a.isna() != b.isna()).sum()),
            }
            continue
        x = pd.to_numeric(a, errors="coerce").to_numpy(float)
        y = pd.to_numeric(b, errors="coerce").to_numpy(float)
        both = np.isfinite(x) & np.isfinite(y)
        nan_mismatch = int((np.isnan(x) != np.isnan(y)).sum())
        different = int((~((x == y) | (np.isnan(x) & np.isnan(y)))).sum())
        if both.sum() == 0:
            stats[col] = {
                "n": 0, "exact": None, "close5e3": None, "rel": None,
                "maxdiff": None, "meddiff": None, "nan_mismatch": nan_mismatch,
                "different": different,
                "src_nonnull_ratio": round(float(np.isfinite(x).mean()), 4),
                "ref_nonnull_ratio": round(float(np.isfinite(y).mean()), 4),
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
            "different": different,
            "ge1e5": int((diff >= 1e-5).sum()),
            "ge005": int((diff >= 5e-3).sum()),
            "src_nonnull_ratio": round(float(np.isfinite(x).mean()), 4),
            "ref_nonnull_ratio": round(float(np.isfinite(y).mean()), 4),
        }
    feature_cols = [c for c in cols if c not in BASE_COLS]
    base_numeric = [c for c in BASE_COLS if c in cols and c not in ("symbol", "date", "time")]
    covered = [c for c in feature_cols if stats.get(c) and stats[c].get("n", 0) > 0]
    uncovered = [c for c in feature_cols if not (stats.get(c) and stats[c].get("n", 0) > 0)]
    valid = [stats[c] for c in covered]
    mismatches = {
        c: stats[c]["different"]
        for c in cols
        if stats[c] is not None and stats[c]["different"]
    }
    same_keys = src.index.equals(ref.index)
    dtype_diff = [
        c for c in cols if c in src and src[c].dtype != ref[c].dtype
    ]
    strict_features = [
        c for c in feature_cols
        if same_keys and stats[c] is not None and c not in mismatches
    ]
    low = sorted(
        [
            (c, stats[c])
            for c in covered
            if stats[c]["exact"] is not None and stats[c]["exact"] < 0.5
            and stats[c]["close5e3"] < 0.5
        ],
        key=lambda z: (z[1]["close5e3"], z[1]["exact"]),
    )
    # group by family prefix
    families: dict[str, list[str]] = {}
    for c in feature_cols:
        pref = c.split("_")[0] if "_" in c else "other"
        families.setdefault(pref, []).append(c)
    fam_stats = {}
    for f, cs in sorted(families.items()):
        vs = [stats[c] for c in cs if stats.get(c) and stats[c].get("n", 0) > 0]
        fam_stats[f] = {
            "columns": len(cs),
            "covered": len(vs),
            "exact_mean": round(float(np.mean([s["exact"] for s in vs])), 4) if vs else None,
            "close5e3_mean": round(float(np.mean([s["close5e3"] for s in vs])), 4) if vs else None,
        }
    result = {
        "rows_src": int(len(src)),
        "rows_ref": int(len(ref)),
        "rows_overlap": int(len(common)),
        "columns": len(cols) + 1,
        "same_symbol_keys": same_keys,
        "missing_columns_in_src": [c for c in cols if c not in src],
        "dtype_mismatches": dtype_diff,
        "different_cells_on_overlap": sum(mismatches.values()),
        "different_columns_on_overlap": mismatches,
        "feature_strict_equal": len(strict_features),
        "strict_equal": (
            same_keys and src.columns.equals(ref.columns)
            and not dtype_diff and not mismatches
        ),
        "feature_columns": int(len(feature_cols)),
        "covered_feature_columns": int(len(covered)),
        "uncovered_feature_columns": uncovered,
        "extra_columns_in_src": [c for c in src.columns if c not in cols],
        "base_stats": {c: stats.get(c) for c in base_numeric + ["date", "time"] if c in stats},
        "feature_exact_mean": round(float(np.mean([s["exact"] for s in valid])), 4) if valid else None,
        "feature_close5e3_mean": round(float(np.mean([s["close5e3"] for s in valid])), 4) if valid else None,
        "feature_exact_ge_99": int(sum(s["exact"] >= 0.99 for s in valid)),
        "feature_close_ge_99": int(sum(s["close5e3"] >= 0.99 for s in valid)),
        "families": fam_stats,
        "low_columns": {c: stats[c] for c, _ in low},
        "columns_stats": {c: stats.get(c) for c in cols},
    }
    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if out_md:
        lines = [
            f"# etf_factors 自建快照核对报告（基准 {ref_path.parent.name}）",
            "",
            f"- 构建分区：`{src_path}`",
            f"- 官方基准：`{ref_path}`",
            f"- 行数：src={len(src)} / ref={len(ref)}，symbol 交集 {len(common)}",
            f"- 列数：{len(cols)+1}（特征列 {len(feature_cols)}，基础键/行情列 {len(cols)+1-len(feature_cols)}）",
            f"- 键集合一致 {same_keys}，逐值及空值位置完全相同的特征 {len(strict_features)}/{len(feature_cols)}，交集内不一致 {sum(mismatches.values())} 处",
            f"- 字段类型差异 {dtype_diff}，交集内有差异的字段及处数 {mismatches}",
            f"- 已计算特征列：{len(covered)}/{len(feature_cols)}；未覆盖/依赖官方快照或外部公式列：{len(uncovered)}",
            f"- 已计算特征列平均 exact={result['feature_exact_mean']}，平均 abs<0.005={result['feature_close5e3_mean']}；exact>=99% 列 {result['feature_exact_ge_99']}，abs<0.005>=99% 列 {result['feature_close_ge_99']}",
            "",
            "## 基础行情列",
            "",
            "| 列 | n | exact | abs<0.005 | maxdiff | nan_mismatch |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for c in base_numeric:
            s = stats.get(c)
            if s and s.get("exact") is not None:
                lines.append(f"| {c} | {s['n']} | {s['exact']} | {s['close5e3']} | {s['maxdiff']:.4g} | {s['nan_mismatch']} |")
        lines += [
            "",
            "表内 exact 沿用旧版绝对误差小于 1e-5 的比例，仅统计双方均有有限数值的记录。逐值统计不使用容差，单侧缺失也计入差异。",
            "",
            "## 因子族汇总",
            "",
            "| 前缀 | 列数 | 已覆盖 | exact 均值 | abs<0.005 均值 |",
            "|---|---:|---:|---:|---:|",
        ]
        for f, info in fam_stats.items():
            lines.append(
                f"| {f} | {info['columns']} | {info['covered']} | {info['exact_mean']} | {info['close5e3_mean']} |"
            )
        lines += [
            "",
            "## 未覆盖列（依赖官方历史快照 / 外部 Alpha 公式字典）",
            "",
            f"共 {len(uncovered)} 列：" + "、".join(f"`{c}`" for c in uncovered),
            "",
            "## 低一致已覆盖列（exact<0.5 且 abs<0.005<0.5）",
            "",
            "| 列 | n | exact | abs<0.005 | maxdiff | meddiff | nan_mismatch |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for c, s in low:
            lines.append(
                f"| {c} | {s['n']} | {s['exact']} | {s['close5e3']} | {s['maxdiff']:.4g} | {s['meddiff']:.3g} | {s['nan_mismatch']} |"
            )
        residual = sorted(
            [
                (c, stats[c])
                for c in covered
                if stats[c].get("exact") is not None and stats[c]["exact"] < 0.99
            ],
            key=lambda z: (z[1]["exact"], z[1]["close5e3"]),
        )
        lines += [
            "",
            "## 残余差异列（exact<0.99）",
            "",
            "| 列 | n | exact | abs<0.005 | maxdiff | meddiff | nan_mismatch |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for c, s in residual:
            lines.append(
                f"| {c} | {s['n']} | {s['exact']} | {s['close5e3']} | {s['maxdiff']:.4g} | {s['meddiff']:.3g} | {s['nan_mismatch']} |"
            )
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--src",
        default=str(REPO_ROOT / "data/ashare_build/reference/6_ml_datasets/etf_factors/dt=20261218/data.parquet"),
    )
    ap.add_argument(
        "--ref",
        default=str(REPO_ROOT / "data/quantdb/6_ml_datasets/etf_factors/dt=20261218/data.parquet"),
    )
    ap.add_argument("--out-json", default=str(REPO_ROOT / "temp/etf_factors_validate.json"))
    ap.add_argument("--out-md", default=str(REPO_ROOT / "temp/etf_factors_validate.md"))
    ap.add_argument(
        "--strict", action="store_true",
        help="Fail on any key, schema, dtype, value or missingness mismatch",
    )
    args = ap.parse_args()
    res = validate(Path(args.src), Path(args.ref), out_json=Path(args.out_json), out_md=Path(args.out_md))
    print(
        json.dumps(
            {
                k: res[k]
                for k in (
                    "rows_overlap",
                    "columns",
                    "feature_columns",
                    "feature_strict_equal",
                    "strict_equal",
                    "same_symbol_keys",
                    "missing_columns_in_src",
                    "extra_columns_in_src",
                    "dtype_mismatches",
                    "different_columns_on_overlap",
                    "covered_feature_columns",
                    "feature_exact_mean",
                    "feature_close5e3_mean",
                    "feature_exact_ge_99",
                    "feature_close_ge_99",
                    "base_stats",
                )
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return int(args.strict and not res["strict_equal"])


if __name__ == "__main__":
    raise SystemExit(main())
