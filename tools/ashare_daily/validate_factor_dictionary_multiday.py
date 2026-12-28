#!/usr/bin/env python3
"""Multi-date validation of factor_dictionary formula columns.

Evaluates all non-base formula columns on independent as-of panels and compares them with
official ``factor_dictionary`` snapshots for multiple dates (default
20261215..20261218).  Useful for calibrating formula overrides without
overfitting a single day.
"""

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
sys.path.insert(0, str(REPO_ROOT))

from ashare_daily.factor_dictionary import (  # noqa: E402
    HISTORY_DAYS,
    evaluate_extra_columns,
    extra_formula_columns,
    load_panel,
)


def _official(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if df.attrs.get("source") == "self_built_ashare_daily":
        raise ValueError(f"self-built reference: {path}")
    df["symbol"] = df["symbol"].astype(str)
    return df.set_index("symbol")


def run(
    *,
    dates: list[str],
    panel: Path | None = None,
    universe_days: int = HISTORY_DAYS,
    data_root: Path,
    workers: int = 8,
    cache_size: int = 16,
) -> dict:
    if not dates or len(set(dates)) != len(dates):
        raise ValueError("expected distinct trading dates")
    cols = extra_formula_columns()
    metrics: dict[str, dict] = {}
    panels = {}
    supplied_date = None
    if panel:
        with np.load(panel) as d:
            supplied_date = str(d["dates"][-1])
        if supplied_date not in dates:
            raise ValueError("supplied panel must end on one requested date")
    for date in dates:
        ref_path = (
            data_root
            / "6_ml_datasets"
            / "factor_dictionary"
            / f"dt={date}"
            / "data.parquet"
        )
        ref = _official(ref_path)
        if (
            ref.empty
            or not ref.index.is_unique
            or not ref["date"].eq(pd.Timestamp(date)).all()
        ):
            raise ValueError(f"invalid official keys: {ref_path}")
        # A subsequent session changes both the rolling start and panel repairs.
        path = (
            panel
            if panel and date == supplied_date
            else load_panel(date, data_root=data_root)
        )
        panels[date] = str(path)
        results, errors, symbols = evaluate_extra_columns(
            path, workers=workers, cache_size=cache_size, universe_days=universe_days
        )
        if errors:
            raise RuntimeError(f"{date} formula errors: {errors}")
        pos = pd.Index(symbols).get_indexer(ref.index)
        if (pos < 0).any():
            raise ValueError(f"{date} reference symbols missing in panel")
        for col in cols:
            x = results[col][pos].astype(np.float32).astype(float)
            y = ref[col].to_numpy(float)
            both = np.isfinite(x) & np.isfinite(y)
            if not both.any():
                raise ValueError(f"{date} {col} has no comparable values")
            diff = np.abs(x[both] - y[both])
            metrics.setdefault(col, {})[date] = {
                "n": int(both.sum()),
                "exact": round(float((diff < 1e-5).mean()), 4),
                "close5e3": round(float((diff < 5e-3).mean()), 4),
                "meddiff": float(np.median(diff)),
                "maxdiff": float(diff.max()),
                "corr": round(
                    float(np.corrcoef(x[both], y[both])[0, 1])
                    if x[both].std() > 0 and y[both].std() > 0
                    else float("nan"),
                    5,
                ),
                "nan_mismatch": int((np.isfinite(x) != np.isfinite(y)).sum()),
            }
    summary_rows = []
    for col, per in metrics.items():
        exact = [per[d]["exact"] for d in dates if d in per]
        close = [per[d]["close5e3"] for d in dates if d in per]
        corr = [per[d]["corr"] for d in dates if d in per]
        summary_rows.append(
            {
                "column": col,
                "mean_exact": round(float(np.mean(exact)), 4),
                "mean_close5e3": round(float(np.mean(close)), 4),
                "min_close5e3": round(float(np.min(close)), 4),
                "mean_corr": round(float(np.nanmean(corr)), 5),
            }
        )
    summary_rows.sort(key=lambda r: (r["mean_close5e3"], r["mean_exact"]))
    return {
        "dates": dates,
        "panels": panels,
        "nan_mismatch": {
            day: sum(m[day]["nan_mismatch"] for m in metrics.values()) for day in dates
        },
        "universe_days": universe_days,
        "columns": len(cols),
        "evaluated": len(results),
        "errors": errors,
        "mean_exact": round(float(np.mean([r["mean_exact"] for r in summary_rows])), 4),
        "mean_close5e3": round(
            float(np.mean([r["mean_close5e3"] for r in summary_rows])), 4
        ),
        "columns_exact_99": int(sum(r["mean_exact"] >= 0.99 for r in summary_rows)),
        "columns_close_99": int(sum(r["mean_close5e3"] >= 0.99 for r in summary_rows)),
        "summary": summary_rows,
        "metrics": metrics,
    }


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dates", default="20261215,20261216,20261217,20261218")
    ap.add_argument("--panel", type=Path, help="optional cache for its end date only")
    ap.add_argument("--universe-days", type=int, default=HISTORY_DAYS)
    ap.add_argument("--data-root", default=str(REPO_ROOT / "data" / "quantdb"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cache-size", type=int, default=16)
    ap.add_argument(
        "--out-json", default=str(REPO_ROOT / "temp/fd_multiday_validate.json")
    )
    ap.add_argument("--out-md", default=None)
    args = ap.parse_args()
    dates = [d.strip() for d in args.dates.split(",") if d.strip()]
    res = run(
        dates=dates,
        panel=args.panel,
        universe_days=args.universe_days,
        data_root=Path(args.data_root),
        workers=args.workers,
        cache_size=args.cache_size,
    )
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.out_md:
        lines = [
            "# factor_dictionary 多日核对报告",
            "",
            f"- 日期：{', '.join(dates)}",
            f"- 逐日独立面板，历史回溯 {HISTORY_DAYS} 自然日，股票池回溯 {args.universe_days} 自然日。",
            f"- 各日空值错位数：{res['nan_mismatch']}",
            f"- 列数：{res['columns']}，已计算：{res['evaluated']}，报错：{len(res['errors'])}",
            f"- 扩展列多日均值：exact={res['mean_exact']}，abs<0.005={res['mean_close5e3']}",
            f"- exact>=0.99 列：{res['columns_exact_99']}，abs<0.005>=0.99 列：{res['columns_close_99']}",
            "",
            "## 低一致列（按多日平均 abs<0.005 升序，前 60）",
            "",
            "| 列 | 平均 exact | 平均 abs<0.005 | 最差日 abs<0.005 | 平均 corr |",
            "|---|---:|---:|---:|---:|",
        ]
        for r in res["summary"][:60]:
            lines.append(
                f"| {r['column']} | {r['mean_exact']} | {r['mean_close5e3']} | "
                f"{r['min_close5e3']} | {r['mean_corr']} |"
            )
        lines += [
            "",
            "## 公式覆盖说明",
            "",
            "本工具用于对 `COLUMN_FORMULA_OVERRIDES` 做多日一致性检验：新增覆盖需在全部日期上"
            "同时优于原 V5 文档公式，避免只对单日快照过拟合。",
        ]
        md = Path(args.out_md)
        md.parent.mkdir(parents=True, exist_ok=True)
        md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                k: res[k]
                for k in (
                    "dates",
                    "columns",
                    "evaluated",
                    "mean_exact",
                    "mean_close5e3",
                    "columns_exact_99",
                    "columns_close_99",
                )
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
