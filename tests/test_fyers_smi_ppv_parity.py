"""Regression coverage for unchanged SMI/PPV rules and closed-candle selection."""
from pathlib import Path
import hashlib
from unittest.mock import patch

import pandas as pd
import pytest

from smi_ppv_engine import evaluate_latest_setup
from smi_ppv_screener import completed_weekly

ROOT = Path(__file__).resolve().parents[1]
# Source blobs in the original FYERS branch at aac13078aabb21d448d0277aaf4572c6bd01af95.
ORIGINAL_BLOBS = {
    "smi_ppv_engine.py": "4e8cf04549241dc9150efc06850bebbedfbbb099",
    "smi_ppv_config.py": "7dc9a17333f832bf2268aac0501a0dcfeb3c17c4",
}


def test_engine_and_parameters_match_the_source_branch_exactly():
    for filename, expected in ORIGINAL_BLOBS.items():
        body = (ROOT / filename).read_bytes()
        assert hashlib.sha1(f"blob {len(body)}\0".encode() + body).hexdigest() == expected


def candles(dates):
    return pd.DataFrame({"Open": 1., "High": 2., "Low": .5, "Close": 1.5, "Volume": 10.},
                        index=pd.to_datetime(dates))


def test_christmas_week_requires_the_completed_thursday_bar():
    frame = candles(["2026-12-18", "2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24"])
    assert list(completed_weekly(frame, "2026-12-24 15:34").index.day) == [18]
    closed = completed_weekly(frame, "2026-12-24 15:35")
    assert list(closed.index.day) == [18, 25]
    assert closed.iloc[-1]["Volume"] == 40
    assert list(completed_weekly(frame.iloc[:-1], "2026-12-24 17:00").index.day) == [18]


def test_regular_week_needs_friday_close_even_if_provider_delivered_partial_bar():
    frame = candles(["2026-12-11", "2026-12-14", "2026-12-15", "2026-12-16", "2026-12-17", "2026-12-18"])
    assert list(completed_weekly(frame, "2026-12-18 15:34").index.day) == [11]
    assert list(completed_weekly(frame, "2026-12-18 10:05+00:00").index.day) == [11, 18]
    assert list(completed_weekly(frame.iloc[:-1], "2026-12-18 17:00").index.day) == [11]


@pytest.mark.parametrize(("label","k_before","d_before","k","d","buy"), [
    ("BUY 1", -60, -58, -55, -53, True),
    ("BUY 2", 10, 15, 20, 16, True),
    ("SELL 1", 65, 60, 51, 55, False),
    ("SELL 2", -10, -14, -20, -16, False),
])
def test_original_setups_keep_direction_ppv_and_two_zone_gate(label, k_before, d_before, k, d, buy):
    frame = candles(pd.date_range("2026-01-01", periods=30))
    frame.iloc[-1, frame.columns.get_loc("Close")] = 3. if buy else .2
    smi = pd.DataFrame({"SMI_K": [0.] * 28 + [k_before, k], "SMI_D": [0.] * 28 + [d_before, d]}, index=frame.index)
    ppv = pd.DataFrame({"Bullish_PPV": [buy] * 30, "Bearish_PPV": [not buy] * 30}, index=frame.index)
    good = ("Leading", "Improving") if buy else ("Lagging", "Weakening")
    bad = "Lagging" if buy else "Leading"
    with patch("smi_ppv_engine.calculate_smi", return_value=smi), patch("smi_ppv_engine.calculate_directional_ppv", return_value=ppv):
        assert evaluate_latest_setup(frame, *good)["Setup"].startswith(label)
        assert evaluate_latest_setup(frame, good[0], bad) is None
        assert evaluate_latest_setup(frame, bad, good[1]) is None
        frame.iloc[-1, frame.columns.get_loc("Close")] = 1.5
        assert evaluate_latest_setup(frame, *good) is None
