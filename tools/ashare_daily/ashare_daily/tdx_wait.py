"""Estimate 09:27 static sampling windows from native TDX packet counts.

Only Shanghai contributes to the estimates. The historical and adjacent
rules also require the candidate itself to share a Shanghai channel over
all three sessions. A caller must independently verify that a candidate
is an inferred, untraded repeat before considering any sampling change.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

VOTES = ("equal", "recent", "maximum")
_WIDTHS = (2000, 2250, 2500)
_FIELDS = (
    "symbol",
    "day",
    "channel",
    "step",
    "phase",
    "delayed",
    "mark",
    "pulse60",
    "pulse30",
)


def peak(sample, width):
    """All tied starts of the deepest packet deficit within the folded grid."""
    if (
        not 0 < width < 30000
        or sample.empty
        or not sample.mark.between(-15000, 14999).all()
    ):
        raise ValueError("Invalid window or sample")
    ordered = sample.sort_values("mark", kind="stable")
    marks = ordered.mark.to_numpy()
    signal = ordered.residual.to_numpy(dtype=float)
    if not np.isfinite(signal).all():
        raise ValueError("Non-finite residual")
    starts = np.arange(-15000, 15001 - width)
    left = marks.searchsorted(starts)
    right = marks.searchsorted(starts + width)
    count = right - left
    prefix = np.r_[0, np.cumsum(signal - signal.mean())]
    score = (prefix[left] - prefix[right]) / np.sqrt(np.maximum(1, count))
    score[count == 0] = -np.inf
    ties = starts[score == score.max()]
    return int(ties[0]), int(ties[-1])


def stability_windows(frame, *, latest_only=False, find_peak=peak):
    """Compare each phase to all preceding sessions, including channel folds."""
    keys = ["phase", "delayed"]
    if frame.duplicated(["day", "symbol"]).any() or frame.day.nunique() < 2:
        raise ValueError("Need distinct sessions and one observation per stock day")
    trials = []
    dates = sorted(frame.day.unique())
    for day in dates[-1:] if latest_only else dates[1:]:
        past = frame[frame.day < day]
        today = frame[frame.day == day]
        for channel in [None, *sorted(today.channel.unique())]:
            history = past if channel is None else past[past.channel.ne(channel)]
            rows = today if channel is None else today[today.channel.ne(channel)]
            prior = history.groupby(keys).signal.mean().rename("past")
            v = rows.join(prior, on=keys).dropna(subset=["past"])
            v["residual"] = v.signal - v.past
            v["residual"] -= v.groupby("phase").residual.transform("mean")
            for width in _WIDTHS:
                low, high = find_peak(v, width)
                trials.append((day, channel or 0, len(v), width, low, high))
    table = pd.DataFrame(
        trials, columns=["day", "omit_channel", "stocks", "width_ms", "lo", "hi"]
    )
    b = table.groupby(["day", "width_ms"])
    table["overlap_ms"] = (
        b.lo.transform("min") + table.width_ms - b.hi.transform("max")
    ).clip(lower=0)
    return table


def interval(table):
    """Intersection over all widths, channel folds, and tied optima."""
    if (
        table.day.nunique() != 1
        or set(table.width_ms) != set(_WIDTHS)
        or table.duplicated(["width_ms", "omit_channel"]).any()
        or table.omit_channel.nunique() < 4
        or 0 not in table.omit_channel.values
        or not table.groupby("omit_channel").size().eq(3).all()
        or (table.lo > table.hi).any()
    ):
        raise ValueError("Invalid or incomplete sensitivity table")
    return int(table.hi.max()), int((table.lo + table.width_ms).min())


def paired(frame, dates):
    """No imputation for new stocks, absent observations or changed channels."""
    if len(dates) != 3 or list(dates) != sorted(set(dates)):
        raise ValueError("Expected three chronological sessions")
    today = frame[frame.day == dates[-1]].copy()
    for day, key in zip(dates[:2], ["older", "recent"], strict=True):
        past = frame.loc[frame.day == day, ["symbol", "channel", "signal"]]
        today = today.merge(
            past.rename(columns={"signal": key}),
            on=["symbol", "channel"],
            validate="1:1",
        )
    return today


def historical_windows(frame, *, find_peak=peak):
    """Require agreement over three signed contrasts with the preceding two days."""
    days = sorted(frame.day.unique())
    if (
        len(days) < 3
        or frame.duplicated(["day", "symbol"]).any()
        or frame[["day", "symbol", "channel", "mark", "signal"]].isna().any().any()
        or not frame.channel.gt(0).all()
        or not frame.mark.between(-15000, 14999).all()
        or not np.isfinite(frame.signal).all()
    ):
        raise ValueError("Invalid or duplicated observations")
    trials = []
    for i in range(2, len(days)):
        session = paired(frame, days[i - 2 : i + 1])
        channels = sorted(session.channel.unique())
        if len(channels) < 3:
            raise ValueError("Insufficient common channels")
        now, recent, older = session.signal, session.recent, session.older
        # Take the larger signed pulse, not maxima of its three packet counts.
        signals = (
            2 * now - recent - older,
            3 * now - 2 * recent - older,
            now - np.maximum(recent, older),
        )
        for tag, signal in zip(VOTES, signals, strict=True):
            all_rows = session.assign(residual=signal)
            for drop in [0, *channels]:
                rows = all_rows[all_rows.channel != drop]
                for width in _WIDTHS:
                    low, high = find_peak(rows, width)
                    trials.append(
                        {
                            "day": days[i],
                            "older_day": days[i - 2],
                            "recent_day": days[i - 1],
                            "historical_trial": True,
                            "vote": tag,
                            "omit_channel": drop,
                            "stocks": len(rows),
                            "width_ms": width,
                            "lo": low,
                            "hi": high,
                        }
                    )
    table = pd.DataFrame(trials)
    for _, rows in table.groupby("day"):
        start, end = historical_interval(rows)
        table.loc[rows.index, ["start_ms", "end_ms", "overlap_ms"]] = [
            start,
            end,
            max(0, end - start),
        ]
    return table.astype({"start_ms": int, "end_ms": int, "overlap_ms": int})


def historical_interval(rows):
    """Intersect all tied optima from the same widths and channel folds."""
    if rows.day.nunique() != 1 or set(rows.vote) != set(VOTES):
        raise ValueError("Missing historical votes")
    spans = []
    for _, group in rows.groupby("vote"):
        if set(group.omit_channel) != set(rows.omit_channel):
            raise ValueError("Inconsistent omitted channels")
        spans.append(interval(group))
    return max(s for s, _ in spans), min(e for _, e in spans)


def _session(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or not set(_FIELDS).issubset(frame):
        raise ValueError("Incomplete wait observations")
    rows = frame.loc[:, list(_FIELDS)].copy()
    if (
        rows.isna().any().any()
        or rows.day.nunique() != 1
        or not rows.symbol.is_unique
        or not pd.api.types.is_string_dtype(rows.symbol)
    ):
        raise ValueError("Invalid wait session identities")
    day = rows.day.iat[0]
    if not isinstance(day, str) or len(day) != 8 or not day.isdigit():
        raise ValueError("Expected one YYYYMMDD session")
    datetime.strptime(day, "%Y%m%d")
    for field in _FIELDS[2:]:
        values = rows[field]
        if (
            not pd.api.types.is_numeric_dtype(values)
            or not np.isfinite(values).all()
            or values.mod(1).ne(0).any()
        ):
            raise ValueError(f"Invalid integer wait field {field}")
    half = rows.step * 500
    if not (
        rows.channel.gt(0)
        & rows.step.isin([30, 60])
        & rows.phase.ge(0)
        & rows.phase.lt(rows.step)
        & rows.delayed.isin([0, 1])
        & rows.mark.ge(-half)
        & rows.mark.lt(half)
        & (
            (rows.step.eq(30) & rows.symbol.str.endswith(".SH"))
            | (rows.step.eq(60) & rows.symbol.str.endswith(".SZ") & rows.delayed.eq(0))
        )
    ).all():
        raise ValueError("Invalid exchange, phase, channel or wait mark")
    return (
        rows[rows.step.eq(30)].sort_values(["channel", "symbol"]).reset_index(drop=True)
    )


def _neighbor_pulses(rows: pd.DataFrame) -> pd.DataFrame:
    """Remove a channel trend using only immediate, properly spaced neighbors."""
    fields = ["pulse60", "pulse30"]
    by_channel = rows.groupby(["day", "channel"], sort=False)
    neighbors = []
    for direction in (-1, 1):
        other = by_channel[["mark", *fields]].shift(direction)
        # The trading clock wraps every 30 s. A break in the usual 3.05 s
        # cadence excludes that side, including skipped or simultaneous slots.
        distance = ((other.mark - rows.mark + 15000) % 30000 - 15000).abs()
        neighbors.append(other[fields].where(distance.between(2900, 3200), axis=0))
    local = pd.concat(neighbors).groupby(level=0, sort=False).mean()
    return rows[fields] - local


def _conservative_peak(rows, width):
    if rows.mark.nunique() < 2 or rows.residual.nunique() < 2:
        # No evidence in even one fold vetoes this window.
        return -15000, 15000 - width
    return peak(rows, width)


def _historical_span(rows, signal):
    sample = rows.assign(signal=signal).dropna(subset=["signal"])
    dates = sorted(sample.day.unique())
    if len(dates) != 3 or paired(sample, dates).channel.nunique() < 3:
        return None
    table = historical_windows(sample, find_peak=_conservative_peak)
    lo, hi = historical_interval(table)
    return (lo, hi) if lo < hi else None


def _median_window(table, span):
    """Accept a median only if dropping any fold preserves its exact value."""
    twice = table.lo + table.hi + table.width_ms
    center = twice.median()
    if not span[0] * 2 <= center < span[1] * 2:
        return None
    for omitted in table.omit_channel.unique():
        if twice[table.omit_channel.ne(omitted)].median() != center:
            return None
    # Integer millisecond marks, with the right endpoint excluded.
    left = int(np.ceil((center - min(_WIDTHS)) / 2))
    return left, left + min(_WIDTHS)


def stable_center_window(history):
    """Use the shortest tested width about the robust SH historical center."""
    if len(history) < 3:
        return None
    rows = pd.concat([_session(day) for day in history[-3:]], ignore_index=True)
    raw = rows.assign(signal=rows.pulse60)
    dates = sorted(raw.day.unique())
    if len(dates) != 3 or paired(raw, dates).channel.nunique() < 3:
        return None
    table = historical_windows(raw, find_peak=_conservative_peak)
    return _median_window(table, historical_interval(table))


def wait_windows(history: list[pd.DataFrame]) -> dict[str, tuple[int, int]]:
    """Return supported half-open millisecond intervals relative to 09:27.

    Pass one complete table per trading session in chronological order, ending
    today. 'stability' uses all available past sessions and applies to SH/SZ.
    'history' and 'adjacent' use only the last three sessions, and apply only
    to SH symbols observed on the same channel in all three. No row is edited.
    """
    if not history:
        return {}
    sessions = [_session(rows) for rows in history]
    if any(rows.empty for rows in sessions):
        return {}
    dates = [rows.day.iat[0] for rows in sessions]
    if dates != sorted(set(dates)):
        raise ValueError("Expected distinct chronological wait sessions")
    if len(dates) < 2 or sessions[-1].channel.nunique() < 3:
        return {}

    out = {}
    all_rows = pd.concat(sessions, ignore_index=True).sort_values(["day", "symbol"])
    table = stability_windows(
        all_rows.assign(signal=all_rows.pulse60),
        latest_only=True,
        find_peak=_conservative_peak,
    )
    start, end = interval(table)
    if start < end:
        out["stability"] = (start, end)
    if len(dates) < 3:
        return out

    rows = pd.concat(sessions[-3:], ignore_index=True)
    raw = _historical_span(rows, rows.pulse60)
    if raw:
        out["history"] = raw
    adjusted = _neighbor_pulses(rows)
    # Separate 30 and 60 second control arms can give contradictory windows.
    # Either missing arm must veto a sampling change.
    first = _historical_span(rows, adjusted.pulse60)
    if first:
        second = _historical_span(rows, adjusted.pulse30)
        if second:
            start, end = max(first[0], second[0]), min(first[1], second[1])
            if start < end:
                out["adjacent"] = (start, end)
    return out
