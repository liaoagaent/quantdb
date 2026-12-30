"""Static sampling used by the paired diagnostic and explicit shadow builds."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_l2_clock_effect import sample_static, wind_times  # noqa: E402


def test_experiment_preserves_native_frame_and_samples_only_an_unchanged_book():
    quotes = pd.DataFrame(
        {
            "seconds": [33961, 34021, 34081, 34141, 41405, 41465, 54000, 54090],
            "_row_source": "reported",
            "volume": [0, 0, 0, 0, 0, 0, 400, 0],
            "bid_vol1": [5, 5, 5, 5, 4, 4, 1, 1],
        }
    )
    original = quotes.copy()
    times = np.array([33961, 34081, 34141, 41405, 41435, 41465, 54000])
    trial, info = sample_static(quotes, times)
    pd.testing.assert_frame_equal(quotes, original)
    assert info["wait_reported"] == info["post_reported"] == 1
    assert trial.seconds.tolist() == times.tolist()
    assert trial.volume.sum() == 400
    assert trial.loc[trial.seconds == 41435, "bid_vol1"].item() == 4
    assert trial.loc[trial.seconds == 41435, "_row_source"].item() == "trial"


@pytest.mark.parametrize(
    "field,value", [("bid_vol1", 2), ("volume", 1), ("_row_source", "replayed")]
)
def test_changed_book_or_trade_cannot_be_removed(field, value):
    quotes = pd.DataFrame(
        {
            "seconds": [33961, 34021, 34081],
            "volume": 0,
            "_row_source": "reported",
            "bid_vol1": 1,
        }
    )
    quotes.loc[1, field] = value
    trial, info = sample_static(quotes, np.array([33961, 34081]))
    assert not info and trial is quotes


def test_no_trade_created_by_extending_postclose():
    quotes = pd.DataFrame(
        {"seconds": [54000], "price": [5.0], "volume": [12], "_row_source": "reported"}
    )
    trial, _ = sample_static(quotes, np.array([54000, 54090]))
    assert trial.volume.tolist() == [12, 0]
    unchanged, _ = sample_static(quotes, np.array([54001, 54090]))
    assert unchanged is quotes


def test_wind_input_checks_identity_and_lunch_and_ignores_price_values(tmp_path):
    f = tmp_path / "quotes.csv"
    body = "000001.SZ,x,20261224,{},unused\n"
    f.write_text(
        "header\n" + "".join(body.format(i) for i in (91400000, 120000000, 150000000))
    )
    assert wind_times(f, "000001.SZ", "20261224").tolist() == [33240, 43200, 54000]
    with pytest.raises(ValueError, match="identity"):
        wind_times(f, "000001.SZ", "20261225")
    f.write_text("header\n" + body.format(91400000) + body.format(150000000))
    with pytest.raises(ValueError, match="lunch"):
        wind_times(f, "000001.SZ", "20261224")


def test_legacy_trial_requires_explicit_gap_and_real_offset(tmp_path):
    f = tmp_path / "quotes.csv"
    rows = [
        91418000,
        92618000,
        92718000,
        92818000,
        92918000,
        113000000,
        130000000,
        150000000,
        150118000,
        152918000,
    ]

    def write(times):
        f.write_text(
            "header\n" + "".join(f"000001.SZ,x,20261218,{t},unused\n" for t in times)
        )

    write(rows)
    args = (f, "000001.SZ", "20261218")
    gap = ((18100, 18101), 27)
    with pytest.raises(ValueError, match="lunch"):
        wind_times(*args)
    with pytest.raises(ValueError, match="offset"):
        wind_times(*args, legacy_gap=gap)
    trial = wind_times(*args, legacy_gap=gap, offset_ms=100)
    assert trial[(trial >= 33960) & (trial < 34200)].tolist() == [33978, 34098, 34158]
    assert ((trial > 41403) & (trial < 46800)).any()
    assert trial[-1] == 54078
    assert 34038 in wind_times(*args, legacy_gap=gap, offset_ms=101)
    write(sorted([*rows, 120000000]))
    with pytest.raises(ValueError, match="legacy"):
        wind_times(*args, legacy_gap=gap, offset_ms=100)
