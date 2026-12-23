"""Offline tests for the four DI slope states and neutral/unavailable cases."""
import pytest
from fyers_trend_regime import classify_di_regime, DI_REGIME_COLORS


@pytest.mark.parametrize("values, expected", [
    ((35, 15, 30, 20), "Bullish strengthening"),
    ((30, 20, 35, 15), "Bullish weakening"),
    ((15, 35, 20, 30), "Bearish strengthening"),
    ((20, 30, 15, 35), "Bearish weakening"),
    ((25, 25, 30, 20), "Neutral / mixed"),
    ((35, 20, 30, 15), "Neutral / mixed"),
    ((35, 15, 35, 20), "Neutral / mixed"),
    ((35, 15, 40, 20), "Neutral / mixed"),
    ((float("nan"), 15, 30, 20), "Insufficient DI history"),
    ((35, 15, None, 20), "Insufficient DI history"),
    ((35, float("inf"), 30, 20), "Insufficient DI history"),
    ((35, 15, 10, 30), "Bullish strengthening"),
])
def test_di_regime(values, expected):
    assert classify_di_regime(*values) == expected
    assert expected in DI_REGIME_COLORS
