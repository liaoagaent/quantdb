"""Check the limit-down audit using synthetic prices and order books."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import audit_limit_down_boards as audit  # noqa: E402

DAY = "20261218"
SYMBOL = "600001.SH"


@pytest.mark.parametrize("fault", ["missing", "duplicate", "other_day", "null"])
def test_proxy_requires_exact_ten_minutes(monkeypatch, fault):
    minute = pd.DataFrame(
        {
            "symbol": SYMBOL,
            "time": pd.date_range("2026-12-18 14:51", periods=10, freq="min"),
            "close": 9.0,
        }
    )
    if fault == "missing":
        minute = minute.iloc[1:]
    elif fault == "duplicate":
        minute.loc[1, "time"] = minute.time.iloc[0]
    elif fault == "other_day":
        minute.time += pd.Timedelta(days=1)
    else:
        minute.loc[0, "close"] = np.nan
    monkeypatch.setattr(pd, "read_parquet", lambda *a, **kw: minute)
    with pytest.raises(ValueError):
        audit.minute_proxy(Path("."), DAY, pd.Series({SYMBOL: 9}), pd.Series(dtype=str))


def test_proxy_uses_closes_and_down_events(monkeypatch):
    names = [SYMBOL, "600002.SH", "600003.SH"]
    minute = pd.DataFrame(
        {
            "symbol": np.repeat(names, 10),
            "time": list(pd.date_range("2026-12-18 14:51", periods=10, freq="min")) * 3,
            "close": 9.0,
        }
    )
    minute.loc[[1, 15], "close"] = 9.01
    monkeypatch.setattr(pd, "read_parquet", lambda *a, **kw: minute)
    result = audit.minute_proxy(
        Path("."), DAY, pd.Series(9, index=names), pd.Series({SYMBOL: "D"})
    )
    assert result.tolist() == [True, False, True]


@pytest.mark.parametrize(
    "bad_field,value",
    [
        ("time_ms", 145959000),
        ("ask_shares", 0),
        ("bid_shares_valid", 0),
        ("ask_shares_valid", 0),
        ("bid_px", 9),
        ("limit_down", 8),
        ("last", 10),
    ],
)
def test_final_book_validation(monkeypatch, bad_field, value):
    book = {
        "time_ms": np.array([153002692, 153002000]),
        "last": np.array([9]),
        "limit_down": np.array([9]),
        "bid_shares_valid": np.array([[1]]),
        "ask_shares_valid": np.array([[1]]),
        "bid_px": np.array([[0]]),
        "ask_px": np.array([[9.0]]),
        "bid_shares": np.array([[0]]),
        "ask_shares": np.array([[200]]),
    }
    header = {"version": 2, "record_count": 2}
    monkeypatch.setattr(audit, "read_colbin", lambda _: (header, book))
    assert audit.img_lock(Path("."), 9)
    book[bad_field].flat[-1] = value
    with pytest.raises(ValueError, match="IMG"):
        audit.img_lock(Path("."), 9)


def test_prediction_never_uses_audit_day_and_overrides_proxy(monkeypatch, tmp_path):
    symbols = [SYMBOL, "600002.SH", "600003.SH", "600004.SH", "920001.BJ"]
    frame = pd.DataFrame(
        {
            "open": [10, 10, 9, 10, 10],
            "high": [10, 11, 11, 11, 10],
            "low": [9, 9, 9, 9, 7],
            "close": [9, 11, 11, 11, 7],
            "volume": 100,
        },
        index=symbols,
    )
    history = {DAY: frame, "20261217": frame.assign(close=10)}
    monkeypatch.setattr(audit, "prices", lambda root, d: history[d])
    flags = pd.DataFrame({"ts_code": [symbols[3]], "limit": ["Z"]})
    monkeypatch.setattr(audit, "records", lambda *args: flags)
    monkeypatch.setattr(
        audit, "minute_proxy", lambda r, d, f, t: pd.Series(True, index=f.index)
    )
    path = tmp_path / f"dt={DAY}/img/{SYMBOL}.bin.gz"
    path.parent.mkdir(parents=True)
    path.touch()
    monkeypatch.setattr(audit, "img_lock", lambda *_: False)
    sessions = set(history) | {"20261221"}
    args = (tmp_path, tmp_path, tmp_path)
    with pytest.raises(ValueError, match="session"):
        audit.predict(*args, "20261220", sessions)
    groups, counts = audit.predict(*args, "20261221", sessions)
    assert groups["880751.SH"] == {symbols[4]}
    assert groups["880752.SH"] == {SYMBOL, symbols[2], symbols[3]}
    assert counts["img_checked"] == counts["proxy_used"] == counts["proxy_errors"] == 1
    assert counts["proxy_error_symbols"] == SYMBOL
    supplemental = tmp_path / "supplement"
    with pytest.raises(FileNotFoundError, match="920001.BJ"):
        audit.predict(
            *args, "20261221", sessions, extra_img=supplemental, require_img=True
        )
    second = supplemental / f"dt={DAY}/img/920001.BJ.bin.gz"
    second.parent.mkdir(parents=True)
    second.write_bytes(b"book")
    evidence = []
    rebuilt, summary = audit.predict(
        *args,
        "20261221",
        sessions,
        extra_img=supplemental,
        require_img=True,
        evidence=evidence,
    )
    assert rebuilt["880751.SH"] == set()
    assert summary["img_checked"] == 2 and summary["proxy_used"] == 0
    assert {s["source"] for s in evidence} == {"primary", "supplement"}
    assert all(
        not s["observed"] and s["proxy"] and len(s["img_sha256"]) == 64
        for s in evidence
    )
    # An invalid primary must never be replaced silently by a usable duplicate.
    (second.parent / path.name).write_bytes(b"book")

    def strict_read(file, _):
        if not file.read_bytes():
            raise ValueError("Invalid primary")
        return True

    monkeypatch.setattr(audit, "img_lock", strict_read)
    with pytest.raises(ValueError, match="Invalid primary"):
        audit.predict(*args, "20261221", sessions, extra_img=supplemental)


def test_score_reports_membership_errors_even_if_totals_match(monkeypatch):
    groups = {"880751.SH": {SYMBOL}, "880752.SH": {"600002.SH"}}
    prices = pd.DataFrame({"volume": 100, "amount": 1.0}, index=[SYMBOL, "600002.SH"])
    bars = pd.DataFrame({"volume": 1.0, "amount": 10000.0}, index=list(audit.BOARDS))
    archive = pd.DataFrame(
        {
            "SectorCode": list(audit.BOARDS),
            "SectorName": list(audit.BOARDS.values()),
            "SectorType": "概念板块",
            "Symbol": ["600002.SH", SYMBOL],
        }
    )
    monkeypatch.setattr(pd, "read_parquet", lambda _: archive)
    result = audit.score(groups, prices, bars, "archive")
    assert result.aggregate_ok.all() and result.member_diff.tolist() == [2, 2]
    archive.drop(index=0, inplace=True)
    with pytest.raises(ValueError, match="Incomplete"):
        audit.score(groups, prices, bars, "archive")


def test_wrong_session_in_daily_partition(monkeypatch):
    bars = pd.DataFrame(
        {"symbol": [SYMBOL], "time": [pd.Timestamp("2026-12-17")], "close": [9.0]}
    )
    monkeypatch.setattr(pd, "read_parquet", lambda *a, **kw: bars)
    with pytest.raises(ValueError, match="wrong-date"):
        audit.prices(Path("."), DAY)
