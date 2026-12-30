#!/usr/bin/env python3
"""Validate instrument_detail / sector_concept / index_weights / etf_adjust_factors."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ashare_daily.fin_compare import (  # noqa: E402
    compare_against_quantdb,
    summarize_result,
)

log = logging.getLogger("validate_reference_sources")


def _compare_instrument(src_root: Path, official_root: Path) -> dict:
    src = pd.read_parquet(
        src_root / "2_base_sector/instrument_detail/instrument_list.parquet"
    )
    ref = pd.read_parquet(
        official_root / "2_base_sector/instrument_detail/instrument_list.parquet"
    )
    m = ref.merge(src, on="Symbol", suffixes=("_o", "_s"))
    cols: dict[str, dict] = {}
    for c in ref.columns:
        if c == "Symbol":
            continue
        x, y = m[c + "_o"], m[c + "_s"]
        if pd.api.types.is_numeric_dtype(x) or pd.api.types.is_numeric_dtype(y):
            xv = pd.to_numeric(x, errors="coerce")
            yv = pd.to_numeric(y, errors="coerce")
            mask = xv.notna() & yv.notna()
            if not mask.any():
                cols[c] = {"match": None, "n": 0}
                continue
            diff = (xv[mask] - yv[mask]).abs()
            cols[c] = {
                "match": round(float((diff <= np.maximum(0.011, xv[mask].abs() * 1e-4)).mean()), 4),
                "median_abs_diff": float(diff.median()),
                "max_abs_diff": float(diff.max()),
                "n": int(mask.sum()),
            }
        else:
            xs = x.fillna("").astype(str)
            ys = y.fillna("").astype(str)
            cols[c] = {
                "match": round(float((xs == ys).mean()), 4),
                "n": int(len(xs)),
            }
    matched = [v["match"] for v in cols.values() if v.get("match") is not None]
    return {
        "src_rows": int(len(src)),
        "ref_rows": int(len(ref)),
        "extra_symbols": sorted(set(src["Symbol"]) - set(ref["Symbol"]))[:20],
        "missing_symbols": sorted(set(ref["Symbol"]) - set(src["Symbol"]))[:20],
        "mean_column_match": round(float(np.mean(matched)), 4) if matched else None,
        "columns": cols,
    }


def _compare_sector(src_root: Path, official_root: Path) -> dict:
    src = pd.read_parquet(
        src_root / "2_base_sector/sector_concept/sector_members.parquet"
    )
    ref = pd.read_parquet(
        official_root / "2_base_sector/sector_concept/sector_members.parquet"
    )
    a = set(map(tuple, src[["SectorCode", "Symbol"]].astype(str).values))
    b = set(map(tuple, ref[["SectorCode", "Symbol"]].astype(str).values))
    by_type = {}
    for sector_type in sorted(set(ref["SectorType"]) | set(src["SectorType"])):
        aset = set(
            map(
                tuple,
                src[src["SectorType"] == sector_type][
                    ["SectorCode", "Symbol"]
                ]
                .astype(str)
                .values,
            )
        )
        bset = set(
            map(
                tuple,
                ref[ref["SectorType"] == sector_type][
                    ["SectorCode", "Symbol"]
                ]
                .astype(str)
                .values,
            )
        )
        by_type[sector_type] = {
            "src_rows": len(aset),
            "ref_rows": len(bset),
            "overlap": len(aset & bset),
        }
    return {
        "src_rows": len(src),
        "ref_rows": len(ref),
        "src_sectors": int(src["SectorCode"].nunique()),
        "ref_sectors": int(ref["SectorCode"].nunique()),
        "pair_overlap": len(a & b),
        "src_only_pairs": len(a - b),
        "ref_only_pairs": len(b - a),
        "pair_recall": round(len(a & b) / len(b), 4) if b else None,
        "by_type": by_type,
    }


def _compare_index_weights(src_root: Path, official_root: Path) -> dict:
    out = {}
    base_s = src_root / "2_base_sector/index_weights"
    base_o = official_root / "2_base_sector/index_weights"
    for ref_path in sorted(base_o.glob("*.parquet")):
        idx = ref_path.stem
        ref = pd.read_parquet(ref_path)
        sp = base_s / ref_path.name
        src = pd.read_parquet(sp) if sp.is_file() else pd.DataFrame(
            columns=["Symbol", "Weight", "IndexCode"]
        )
        # Dated histories repeat each constituent for thousands of sessions.
        # A symbol-only merge creates a Cartesian product across all dates.
        keys = ["Symbol", "IndexCode"]
        dated = "Enddt" in ref and "Enddt" in src
        if dated:
            keys.append("Enddt")
            if len(src):
                dates = src["Enddt"]
                ref = ref.loc[ref["Enddt"].between(dates.min(), dates.max())]
        else:
            # A legacy three-column snapshot has no trustworthy effective date.
            if "Enddt" in ref:
                ref = ref.loc[ref["Enddt"] == ref["Enddt"].max()]
            if "Enddt" in src:
                src = src.loc[src["Enddt"] == src["Enddt"].max()]
        m = ref.merge(
            src, on=keys, how="outer", suffixes=("_o", "_s"), validate="one_to_one"
        )
        both = m[m["Weight_o"].notna() & m["Weight_s"].notna()]
        diff = (both["Weight_o"] - both["Weight_s"]).abs()
        mismatched = pd.Series(False, index=both.index)
        for col in ("Name", "IndexName"):
            if f"{col}_o" in both and f"{col}_s" in both:
                x, y = both[f"{col}_o"], both[f"{col}_s"]
                mismatched |= ~(x.eq(y).fillna(False) | (x.isna() & y.isna()))
        out[idx] = {
            "date_matched": dated,
            "name_mismatch": int(mismatched.sum()) if dated else None,
            "src_rows": int(len(src)),
            "ref_rows": int(len(ref)),
            "overlap": int(both.shape[0]),
            "missing": int((m["Weight_o"].notna() & m["Weight_s"].isna()).sum()),
            "extra": int((m["Weight_o"].isna() & m["Weight_s"].notna()).sum()),
            "max_abs_diff": round(float(diff.max()), 6) if len(diff) else None,
            "exact_ratio": round(float((diff <= 0.0001).mean()), 4) if len(diff) else None,
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src-root", default=str(REPO_ROOT / "data/ashare_build/reference"))
    ap.add_argument("--quantdb-root", default=str(REPO_ROOT / "data/quantdb"))
    ap.add_argument("--out-json", default=str(REPO_ROOT / "temp/validate_reference.json"))
    ap.add_argument("--out-md", default=str(REPO_ROOT / "temp/validate_reference.md"))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    src_root = Path(args.src_root)
    official = Path(args.quantdb_root)
    results: dict[str, object] = {}
    results["instrument_detail"] = _compare_instrument(src_root, official)
    results["sector_concept"] = _compare_sector(src_root, official)
    results["index_weights"] = _compare_index_weights(src_root, official)
    etf = compare_against_quantdb(
        src_root, official, "etf_adjust_factors"
    )
    results["etf_adjust_factors"] = {
        "summary": summarize_result(etf),
        "columns": {
            c: {k: v for k, v in stats.items() if k != "examples"}
            for c, stats in etf["columns"].items()
        },
    }
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# 基础快照与 ETF 复权因子核对报告（2026-12-22）",
        "",
        "## instrument_detail",
        f"- 行数: src={results['instrument_detail']['src_rows']} / ref={results['instrument_detail']['ref_rows']}",
        f"- 列平均匹配率: {results['instrument_detail']['mean_column_match']}",
        "",
        "| 列 | 匹配率 | n | 中位差 |",
        "|---|---:|---:|---:|",
    ]
    id_cols = results["instrument_detail"]["columns"]
    for col, stat in sorted(
        id_cols.items(), key=lambda kv: kv[1].get("match") if kv[1].get("match") is not None else -1
    )[:20]:
        lines.append(
            f"| {col} | {stat.get('match')} | {stat.get('n')} | {stat.get('median_abs_diff')} |"
        )
    sec = results["sector_concept"]
    lines += [
        "",
        "## sector_concept",
        f"- 行数: src={sec['src_rows']} / ref={sec['ref_rows']}; 板块数 src={sec['src_sectors']} / ref={sec['ref_sectors']}",
        f"- (SectorCode, Symbol) 重合: {sec['pair_overlap']} / {sec['ref_rows']} (recall={sec['pair_recall']})",
        "",
        "| 类型 | src行 | ref行 | 重合 |",
        "|---|---:|---:|---:|",
    ]
    for typ, val in sec["by_type"].items():
        lines.append(
            f"| {typ} | {val['src_rows']} | {val['ref_rows']} | {val['overlap']} |"
        )
    lines += [
        "",
        "## index_weights",
        "",
        "| 指数 | 按日期匹配 | src | ref | 重合 | 名称差异 | 最大权重差 | 权重匹配率 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for idx, val in results["index_weights"].items():
        lines.append(
            f"| {idx} | {'是' if val['date_matched'] else '无日期快照'} | "
            f"{val['src_rows']} | {val['ref_rows']} | {val['overlap']} | "
            f"{val['name_mismatch']} | {val['max_abs_diff']} | {val['exact_ratio']} |"
        )
    etf_summary = results["etf_adjust_factors"]["summary"]
    lines += [
        "",
        "## etf_adjust_factors",
        f"- 行覆盖率: {etf_summary['row_coverage']} ({etf_summary['matched_rows']} / {etf_summary['ref_rows']})",
        f"- 额外行: {etf_summary['extra_in_src']}（新股/新基金）",
        f"- 列匹配>=99.9%: {etf_summary['columns_match_ge_99_9']} / {etf_summary['covered_columns']}",
    ]
    for item in etf_summary["lowest_columns"]:
        lines.append(
            f"  - {item['col']}: fidelity={item['match_ratio']} coverage={item['coverage']} mismatch={item['mismatch']} maxdiff={item['max_abs_diff']}"
        )
    Path(args.out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("wrote %s and %s", out_json, args.out_md)
    print(
        json.dumps(
            {
                "instrument_detail": results["instrument_detail"]["mean_column_match"],
                "sector_concept": results["sector_concept"]["pair_recall"],
                "index_weights": {
                    k: v["max_abs_diff"] for k, v in results["index_weights"].items()
                },
                "etf_adjust_factors": etf_summary,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
