"""Conservative resampling on a copy of an unchanged instrument book."""

import numpy as np
import pandas as pd


def sample_static(frame, times):
    """Change weights on a copy. Keep the closing print and every active window."""
    t = frame.seconds.to_numpy()
    if not (np.diff(t) > 0).all() or not (np.diff(times) > 0).all():
        raise ValueError("Expected strictly increasing timestamps")
    windows = [(0, 33300, "pre"), (33960, 34200, "wait"), (41404, 46800, "lunch")]
    first = t.searchsorted(54000)
    # The last post-close slot can be the only repeat in that window.
    # Anchor both views on the same closing event even when one stops there.
    if first < len(t) and t[first] < 54003 and t[first] in times:
        windows.append((t[first] + 1, 54091, "post"))
    omit, extra, info = [], [], {}
    for lo, hi, name in windows:
        ids = np.flatnonzero((t >= lo) & (t < hi))
        target = times[(times >= lo) & (times < hi)]
        if np.array_equal(t[ids], target):
            continue
        if name != "post" and (not len(ids) or not len(target)):
            continue
        rows = frame.iloc[ids]
        if rows.volume.ne(0).any() or rows._row_source.eq("replayed").any():
            continue
        if "amount" in rows and rows.amount.ne(0).any():
            continue
        sample = frame.iloc[np.r_[first, ids]] if name == "post" else rows
        state = sample.drop(
            columns=["seconds", "volume", "amount", "_row_source"], errors="ignore"
        )
        values = state.to_numpy(dtype=float)
        if (
            state.empty
            or not np.isfinite(values).all()
            or not (values == values[0]).all()
        ):
            continue
        removed = ids[~np.isin(t[ids], target)]
        added = np.setdiff1d(target, t[ids])
        # An unchanged window may start with a genuine update. Never drop
        # that transition or copy a later book back across the boundary.
        anchor = first if name == "post" else ids[0]
        if (anchor in removed) or (len(added) and added[0] < t[anchor]):
            if anchor:
                previous = frame.iloc[anchor - 1]
                if previous["_row_source"] == "replayed" or not np.array_equal(
                    previous[state.columns].to_numpy(dtype=float), values[0]
                ):
                    continue
                anchor -= 1
                if len(added) and added[0] < t[anchor]:
                    continue
            elif (
                name != "pre"
                or frame.iloc[0]._row_source != "clock"
                or state.drop(columns="pre_close", errors="ignore").ne(0).any().any()
            ):
                continue
        if len(added):
            carry = frame.iloc[np.full(len(added), anchor)].copy()
            carry["seconds"] = added
            carry["_row_source"] = "trial"
            carry["volume"] = 0.0
            if "amount" in carry:
                carry["amount"] = 0.0
            extra.append(carry)
        omit.extend(removed)
        info[name] = len(removed) + len(added)
        info[name + "_reported"] = int(
            frame._row_source.iloc[removed].eq("reported").sum()
        )
    if not info:
        return frame, info
    keep = np.ones(len(t), dtype=bool)
    keep[omit] = False
    result = pd.concat([frame.iloc[keep], *extra], ignore_index=True)
    result.attrs = frame.attrs.copy()
    return result.sort_values("seconds", ignore_index=True), info
