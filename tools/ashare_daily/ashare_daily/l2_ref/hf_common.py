"""Context-based compatibility shim for the legacy L2 factor scripts.

The twelve `factor_2_*.py` modules were extracted from
`scripts/l2_alpha300_factors.zip` (QuantMind internal legacy L2 pipeline) and are
executed against data frames loaded from our Rust-collected `.tck` / `.img`
files.  This shim replaces the original 7z/CSV data loading with an in-memory
context so the formulas stay unchanged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SEG_CALL_AUCTION = (33300, 34000)   # 09:15-09:25
SEG_OPEN = (34200, 36000)           # 09:30-10:00
SEG_MID = (36000, 52200)            # 10:00-14:30
SEG_CLOSE = (52200, 54000)          # 14:30-15:00
SEG_AM = (34200, 41400)             # 09:30-11:30
SEG_PM = (46800, 54000)             # 13:00-15:00

_CTX: dict[str, pd.DataFrame | None] = {"snap": None, "deal": None, "order": None}


def set_context(snap: pd.DataFrame | None = None, deal: pd.DataFrame | None = None,
                order: pd.DataFrame | None = None) -> None:
    _CTX["snap"] = snap if snap is not None else pd.DataFrame()
    _CTX["deal"] = deal if deal is not None else pd.DataFrame()
    _CTX["order"] = order if order is not None else pd.DataFrame()


def load_snapshot(stock_dir) -> pd.DataFrame:  # noqa: ANN001
    return _CTX["snap"] if _CTX["snap"] is not None else pd.DataFrame()


def load_deal(stock_dir) -> pd.DataFrame:  # noqa: ANN001
    return _CTX["deal"] if _CTX["deal"] is not None else pd.DataFrame()


def load_order(stock_dir) -> pd.DataFrame:  # noqa: ANN001
    return _CTX["order"] if _CTX["order"] is not None else pd.DataFrame()


def wavg(v, w) -> float:
    v = pd.to_numeric(v, errors="coerce")
    w = pd.to_numeric(w, errors="coerce").fillna(0)
    mask = v.notna() & w.gt(0)
    return float((v[mask] * w[mask]).sum() / w[mask].sum()) if mask.any() else np.nan


def safe_div(a, b) -> float:
    return float(a / b) if b and b != 0 else np.nan


def chunk_list(items, size):
    return [items[i:i + size] for i in range(0, len(items), size)]
