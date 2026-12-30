"""Prior-session TDX strength and range groups. Research estimates only."""

import numpy as np
import pandas as pd

MOVEMENT_BOARDS = {
    "880690.SH": "昨日强势",
    "880691.SH": "昨日弱势",
    "880784.SH": "昨日较弱",
    "880886.SH": "昨日较强",
    "880864.SH": "昨日振荡",
}


def movement_members(bars, basis, live, risk, sealed):
    """Round the ex-rights reference to cents, then changes to basis points.

    The BJ range cutoff is a hypothesis. The sample does not identify a
    unique threshold. Do not use this filter for exchange price-limit checks.
    """
    idx = bars.index
    if (
        bars.empty
        or not idx.is_unique
        or any(not v.index.equals(idx) for v in (live, risk, sealed, basis))
        or any(v.isna().any() or v.dtype != bool for v in (live, risk, sealed))
    ):
        raise ValueError("Invalid movement board inputs")
    eligible = live & bars.volume.gt(0)
    prev = np.rint(basis * 100)
    if not (np.isfinite(prev[eligible]) & prev[eligible].gt(0)).all():
        raise ValueError("Missing ex-rights reference for an eligible stock")
    c, h, low = [np.rint(bars[k] * 100) for k in ("close", "high", "low")]
    if not ((h >= c) & (low <= c) & low.gt(0) & np.isfinite(h))[eligible].all():
        raise ValueError("Invalid movement prices")
    bp = np.rint((c - prev) * 10000 / prev)
    amp = np.rint((h - low) * 10000 / prev)
    scale = np.select(
        [idx.str.endswith(".BJ"), idx.str.startswith(("30", "68"))], [3, 2], 1
    )
    normal = eligible & ~risk
    masks = {
        "880690.SH": normal & ~sealed & bp.gt(700 * scale) & bp.lt(1000 * scale),
        "880691.SH": normal & ~sealed & bp.lt(-700 * scale) & bp.gt(-1000 * scale),
        "880784.SH": normal & bp.le(-500 * scale) & bp.ge(-700 * scale),
        "880886.SH": normal & bp.ge(500 * scale) & bp.le(700 * scale),
        "880864.SH": eligible
        & ~sealed
        & h.gt(prev)
        & low.lt(prev)
        & amp.gt(np.minimum(800 * scale, 2000)),
    }
    return pd.DataFrame(
        [
            (code, MOVEMENT_BOARDS[code], s)
            for code, mask in masks.items()
            for s in sorted(idx[mask])
        ],
        columns=["SectorCode", "SectorName", "Symbol"],
    )
