"""Directional movement slope regimes for the FYERS overview (not scanner signals)."""
from math import isfinite


def classify_di_regime(plus, minus, previous_plus, previous_minus):
    """Classify current DI dominance and net slope over the chosen lookback."""
    try:
        plus, minus, previous_plus, previous_minus = map(
            float, (plus, minus, previous_plus, previous_minus)
        )
    except (TypeError, ValueError):
        return "Insufficient DI history"
    if not all(isfinite(x) for x in (plus, minus, previous_plus, previous_minus)):
        return "Insufficient DI history"
    if plus > minus:
        if plus > previous_plus and minus < previous_minus:
            return "Bullish strengthening"
        if plus < previous_plus and minus > previous_minus:
            return "Bullish weakening"
    elif minus > plus:
        if minus > previous_minus and plus < previous_plus:
            return "Bearish strengthening"
        if minus < previous_minus and plus > previous_plus:
            return "Bearish weakening"
    return "Neutral / mixed"


DI_REGIME_COLORS = {
    "Bullish strengthening": "#22c55e",
    "Bearish strengthening": "#ef4444",
    "Bullish weakening": "#f59e0b",
    "Bearish weakening": "#f59e0b",
    "Neutral / mixed": "#94a3b8",
    "Insufficient DI history": "#94a3b8",
}
