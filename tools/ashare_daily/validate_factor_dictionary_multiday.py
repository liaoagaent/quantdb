#!/usr/bin/env python3
"""Multi-date validation of factor_dictionary formula columns.

Evaluates all non-base formula columns on a panel cache and compares them with
official ``factor_dictionary`` snapshots for multiple dates (default
20261215..20261218).  Useful for calibrating formula overrides without
overfitting a single day.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO_ROOT))

from ashare_daily.factor_dictionary import (  # noqa: E402
    COLUMN_FORMULA_OVERRIDES,
    extra_formula_columns,
    load_base_variables,
)
from ashare_daily.factor_expr_np import FactorEvaluatorNP  # noqa: E402

log = logging.getLogger("validate_fd_multiday")

_G_EVAL = None
_G_SYMBOLS: list[str] = []
_G_ROWS: list[int] = []


def _init(panel: str, rows: list[int], cache_size: int) -> None:
    global _G_EVAL, _G_SYMBOLS, _G_ROWS
    variables, _dates, symbols = load_base_variables(panel)
    _G_EVAL = FactorEvaluatorNP(variables, cache_size=cache_size)
    _G_SYMBOLS = [str(s) for s in symbols]
    _G_ROWS = rows


def _eval_one(name: str) -> tuple[str, np.ndarray | None, str | None]:
    from backend.services.engine.data_platform.quantdb_factor_v5 import V5_FIELDS

    try:
        meta = V5_FIELDS.get(name) or {}
        formula = COLUMN_FORMULA_OVERRIDES.get(name) or str(meta.get("formula") or "")
        if not formula.strip():
            return name, None, "missing formula"
        res = _G_EVAL.evaluate(formula)
        arr = np.asarray(res, dtype=np.float64)
        if arr.ndim == 2:
            out = arr[_G_ROWS]
        elif arr.ndim == 1 and len(arr) == len(_G_SYMBOLS):
            out = np.repeat(arr[None, :], len(_G_ROWS), axis=0)
        elif arr.ndim == 0:
            out = np.full((len(_G_ROWS), len(_G_SYMBOLS)), float(arr), dtype=np.float64)
        else:
            return name, None, f"unexpected shape {arr.shape}"
        return name, out, None
    except Exception as exc:  # noqa: BLE001
        return name, None, f"{type(exc).__name__}: {exc}"


def _official(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["symbol"] = df["symbol"].astype(str)
    return df.set_index("symbol")


def run(
    *,
    dates: list[str],
    panel: Path,
    data_root: Path,
    workers: int = 8,
    cache_size: int = 16,
) -> dict:
    variables, panel_dates, symbols = load_base_variables(panel)
    panel_dates = [str(d) for d in panel_dates]
    symbols = [str(s) for s in symbols]
    missing = [d for d in dates if d not in panel_dates]
    if missing:
        raise ValueError(f"dates not in panel: {missing}")
    rows = [panel_dates.index(d) for d in dates]
    cols = extra_formula_columns()
    results: dict[str, np.ndarray] = {}
    errors: dict[str, str] = {}
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init,
        initargs=(str(panel), rows, cache_size),
    ) as pool:
        futs = {pool.submit(_eval_one, c): c for c in cols}
        for fut in as_completed(futs):
            name, arr, err = fut.result()
            if err or arr is None:
                errors[name] = err or "empty"
            else:
                results[name] = arr

    sym_index = {s: i for i, s in enumerate(symbols)}
    metrics: dict[str, dict] = {}
    for di, date in enumerate(dates):
        ref_path = (
            data_root / "6_ml_datasets" / "factor_dictionary" / f"dt={date}" / "data.parquet"
        )
        ref = _official(ref_path)
        common = [s for s in ref.index if s in sym_index]
        pos = [sym_index[s] for s in common]
        for col in cols:
            if col not in results:
                continue
            x = results[col][di][pos]
            y = pd.to_numeric(ref.loc[common, col], errors="coerce").to_numpy(float)
            both = np.isfinite(x) & np.isfinite(y)
            if not both.any():
                continue
            diff = np.abs(x[both] - y[both])
            metrics.setdefault(col, {})[date] = {
                "n": int(both.sum()),
                "exact": round(float((diff < 1e-5).mean()), 4),
                "close5e3": round(float((diff < 5e-3).mean()), 4),
                "meddiff": float(np.median(diff)),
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
        "panel": str(panel),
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
    ap.add_argument(
        "--panel",
        default=str(
            REPO_ROOT
            / "data/ashare_fin_cache/factor_panel/panel_20261218_900.npz"
        ),
    )
    ap.add_argument(
        "--data-root", default=str(REPO_ROOT / "data" / "quantdb")
    )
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
        panel=Path(args.panel),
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
            f"- Panel：`{args.panel}`",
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
