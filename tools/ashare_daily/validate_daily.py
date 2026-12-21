#!/usr/bin/env python3
"""Shadow-compare a generated daily partition against official QuantDB data.

Outputs JSON + concise Markdown summary with per-column agreement stats.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ashare_daily.common import data_dir  # noqa: E402

DATASET_PATHS = {
    "l1_factors": "6_ml_datasets/l1_factors",
    "l1_l2_factors": "6_ml_datasets/l1_l2_factors",
    "features_daily": "6_ml_datasets/features_daily",
    "technical_indicators": "5_technical_derived/technical_indicators",
    "market_sentiment": "5_technical_derived/market_sentiment",
    "valuation": "5_technical_derived/valuation",
    "margin_trading": "2_base_sector/margin_trading",
}


def _compare_column(a: pd.Series, b: pd.Series, tol: float = 1e-6) -> dict:
    a = pd.to_numeric(a, errors="coerce")
    b = pd.to_numeric(b, errors="coerce")
    both = a.notna() & b.notna()
    n = int(both.sum())
    if n == 0:
        return {"n": 0, "status": "no_overlap", "pearson": None, "median_abs_err": None, "max_abs_err": None,
                "pct_close": None, "only_new": int((a.notna() & b.isna()).sum()), "only_official": int((a.isna() & b.notna()).sum())}
    av = a[both].astype(float).to_numpy()
    bv = b[both].astype(float).to_numpy()
    d = np.abs(av - bv)
    scale = np.maximum(np.abs(bv), 1.0)
    rel = d / scale
    if n > 1 and np.std(av) > 0 and np.std(bv) > 0:
        corr = float(np.corrcoef(av, bv)[0, 1])
    else:
        corr = None
    close = float(np.mean(d <= tol)) if n else 0.0
    rel_close = float(np.mean(rel <= 1e-4)) if n else 0.0
    if rel_close >= 0.999:
        status = "match"
    elif corr is not None and corr >= 0.99 and rel_close >= 0.9:
        status = "high"
    elif corr is not None and corr >= 0.8:
        status = "medium"
    else:
        status = "low"
    return {
        "n": n,
        "status": status,
        "pearson": corr,
        "median_abs_err": float(np.median(d)),
        "median_rel_err": float(np.median(rel)),
        "max_abs_err": float(np.max(d)),
        "pct_close": close,
        "pct_rel_close": rel_close,
        "only_new": int((a.notna() & b.isna()).sum()),
        "only_official": int((a.isna() & b.notna()).sum()),
    }


def compare_partitions(generated_path: Path, official_path: Path, key: list[str] | None = None) -> dict:
    gen = pd.read_parquet(generated_path)
    off = pd.read_parquet(official_path)
    key = key or (["symbol", "date"] if "date" in gen.columns and "date" in off.columns else ["symbol"])
    for df in (gen, off):
        for k in key:
            if k in df.columns:
                if k == "symbol":
                    df[k] = df[k].astype(str)
                elif k == "date":
                    df[k] = pd.to_datetime(df[k]).dt.strftime("%Y%m%d")
    gen_syms = set(gen["symbol"].astype(str))
    off_syms = set(off["symbol"].astype(str))
    common_syms = sorted(gen_syms & off_syms)
    gen_c = gen[gen["symbol"].isin(common_syms)].drop_duplicates(key).set_index(key).sort_index()
    off_c = off[off["symbol"].isin(common_syms)].drop_duplicates(key).set_index(key).sort_index()
    cols = [c for c in gen.columns if c not in key]
    per_col = {}
    for col in cols:
        if col in off_c.columns:
            per_col[col] = _compare_column(gen_c[col], off_c.loc[gen_c.index, col])
        else:
            per_col[col] = {"status": "missing_in_official"}
    summary = {
        "generated_path": str(generated_path),
        "official_path": str(official_path),
        "generated_rows": int(len(gen)),
        "official_rows": int(len(off)),
        "common_symbols": len(common_syms),
        "only_generated_symbols": len(gen_syms - off_syms),
        "only_official_symbols": len(off_syms - gen_syms),
        "columns": len(cols),
        "status_counts": {},
        "per_column": per_col,
    }
    counts: dict[str, int] = {}
    for v in per_col.values():
        st = v.get("status", "unknown")
        counts[st] = counts.get(st, 0) + 1
    summary["status_counts"] = counts
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare generated vs official daily partition")
    ap.add_argument("--date", required=True)
    ap.add_argument("--dataset", default="l1_l2_factors", choices=sorted(DATASET_PATHS))
    ap.add_argument("--generated", default="", help="generated data.parquet path")
    ap.add_argument("--official", default="", help="official data.parquet path")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--out-md", default="")
    args = ap.parse_args()
    ds = DATASET_PATHS[args.dataset]
    gen_path = Path(args.generated) if args.generated else None
    if gen_path is None:
        date_dir = Path(args.date.replace("-", "")[:8])
        # default: look under temp/shadow_<date>/dt=<date>/data.parquet
        cand = REPO_ROOT / "temp" / f"shadow_{date_dir}" / f"dt={date_dir}" / "data.parquet"
        gen_path = cand
    off_path = Path(args.official) if args.official else data_dir() / ds / f"dt={args.date.replace('-', '')[:8]}" / "data.parquet"
    rep = compare_partitions(gen_path, off_path)
    print(json.dumps({k: v for k, v in rep.items() if k != "per_column"}, ensure_ascii=False, indent=2))
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.out_md:
        lines = [f"# 影子对比 {args.dataset} dt={args.date}", "",
                 f"- 生成路径: `{rep['generated_path']}`",
                 f"- 官方路径: `{rep['official_path']}`",
                 f"- 行数: 生成 {rep['generated_rows']} / 官方 {rep['official_rows']} / 共同标的 {rep['common_symbols']}",
                 f"- 列数: {rep['columns']}",
                 f"- 列状态计数: {rep['status_counts']}", "",
                 "| 列 | 状态 | 样本数 | Pearson | 中位相对误差 | 1e-4内占比 |", "|---|---|---:|---:|---:|---:|"]
        for c, v in rep["per_column"].items():
            corr = v.get("pearson")
            mre = v.get("median_rel_err")
            prc = v.get("pct_rel_close")
            lines.append(f"| {c} | {v.get('status')} | {v.get('n', '')} | "
                         f"{'' if corr is None else f'{corr:.4f}'} | "
                         f"{'' if mre is None else f'{mre:.3g}'} | "
                         f"{'' if prc is None else f'{prc:.3f}'} |")
        Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
