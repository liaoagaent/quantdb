"""Point-in-time instrument data shared by features and reference updates."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .instrument_detail import INSTRUMENT_REL_DIR


def snapshot_day(frame: pd.DataFrame, path: Path) -> str:
    dates = frame["HqDate"].astype(str)
    if (
        dates.empty
        or dates.nunique(dropna=False) != 1
        or not dates.str.fullmatch(r"\d{8}", na=False).all()
    ):
        raise ValueError(f"invalid instrument HqDate: {path}")
    return dates.iloc[0]


def instrument_asof(root: Path, day: str) -> pd.DataFrame:
    """Prefer the frozen session, then the newest complete snapshot as of day."""
    folder = root / INSTRUMENT_REL_DIR
    history = folder / "history"
    archive = max(
        (
            p
            for p in history.glob("dt=????????.parquet")
            if p.stem[3:].isdigit() and p.stem[3:] <= day
        ),
        default=None,
    )
    master = folder / "instrument_list.parquet"
    if master.is_file() and (archive is None or archive.stem[3:] != day):
        frame = pd.read_parquet(master)
        stamp = snapshot_day(frame, master)
        if stamp <= day and (archive is None or stamp > archive.stem[3:]):
            return frame
    if archive is None:
        raise FileNotFoundError(f"no instrument snapshot on or before {day}: {folder}")
    frame = pd.read_parquet(archive)
    if snapshot_day(frame, archive) != archive.stem[3:]:
        raise ValueError(f"instrument history HqDate mismatch: {archive}")
    return frame


def with_frozen_industry(frame: pd.DataFrame, root: Path, day: str) -> pd.DataFrame:
    """Apply the same session's L1 industry codes without consulting live TDX."""
    path = root / INSTRUMENT_REL_DIR / "industry_history" / f"dt={day}.parquet"
    if not path.is_file():
        return frame
    code = "rs_hycode_sim"
    mapping = pd.read_parquet(path, columns=["Symbol", code])
    codes = mapping.set_index("Symbol", verify_integrity=True)[code]
    new = frame["Symbol"].map(codes)
    if code not in frame:
        frame = frame.assign(rs_hycode_sim=pd.NA)
    changed = new.notna() & (frame[code].isna() | frame[code].ne(new))
    if not changed.any():
        return frame
    out = frame.copy()
    out.loc[changed, code] = new[changed]
    # The freeze stores codes only. A reclassified stock must not retain the
    # previous industry's name or block. Resolve only unambiguous as-of labels.
    for field in ("rs_hyname", "blockzscode"):
        if field in frame:
            labels = frame[[code, field]].dropna().drop_duplicates()
            labels = labels.drop_duplicates(code, keep=False).set_index(code)[field]
            out.loc[changed, field] = new[changed].map(labels).fillna("")
    return out
