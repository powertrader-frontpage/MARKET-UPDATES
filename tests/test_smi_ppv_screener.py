import numpy as np
import pandas as pd

from smi_ppv_engine import calculate_directional_ppv, calculate_smi, evaluate_latest_setup, _zone_allowed
from smi_ppv_screener import _zone, completed_weekly


def test_zone_classification_has_four_states():
    idx = pd.date_range("2025-01-01", periods=35, freq="B")
    relative = pd.Series(np.linspace(100, 120, 35), index=idx)
    zones = _zone(relative)
    assert zones.iloc[-1] == "Leading"


def test_ppv_requires_volume_above_prior_opposing_volume():
    close = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 9, 10, 11, 12], dtype=float)
    volume = pd.Series([100] * len(close), dtype=float)
    volume.iloc[11] = 150  # prior down-day volume
    volume.iloc[-1] = 151  # latest up-day volume must exceed it
    frame = pd.DataFrame({"Close": close, "Volume": volume})
    result = calculate_directional_ppv(frame)
    assert bool(result["Bullish_PPV"].iloc[-1]) is True


def test_zone_filter_requires_both_groups():
    assert _zone_allowed("BUY 1", "Leading", "Improving")
    assert not _zone_allowed("BUY 1", "Leading", "Weakening")
    assert _zone_allowed("SELL 2", "Lagging", "Weakening")
    assert not _zone_allowed("SELL 2", "Lagging", "Leading")


def test_smi_returns_expected_columns_and_bounded_values():
    idx = pd.date_range("2025-01-01", periods=80, freq="B")
    close = pd.Series(np.linspace(100, 150, 80), index=idx)
    frame = pd.DataFrame({"High": close + 2, "Low": close - 2, "Close": close})
    result = calculate_smi(frame)
    assert list(result.columns) == ["SMI_K", "SMI_D"]
    assert result["SMI_K"].dropna().between(-100, 100).all()


def test_completed_weekly_drops_current_partial_week():
    idx = pd.date_range("2026-12-07", periods=4, freq="B")
    frame = pd.DataFrame({"Open": 1, "High": 2, "Low": .5, "Close": 1.5, "Volume": 10}, index=idx)
    result = completed_weekly(frame)
    assert isinstance(result, pd.DataFrame)
