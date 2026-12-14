"""Non-repainting SMI + directional PPV signal engine for FYERS Phase 1.

All inputs must be chronologically ordered OHLCV bars. The caller is responsible
for supplying completed daily bars or completed weekly bars only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SMI_LENGTH = 21
SMI_SMOOTHING = 5
SMI_SIGNAL = 5
SMI_OVERBOUGHT = 40.0
SMI_OVERSOLD = -40.0
PPV_LOOKBACK = 10


def _ema(series: pd.Series, length: int) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").ewm(
        span=length, adjust=False, min_periods=length
    ).mean()


def calculate_smi(frame: pd.DataFrame, length: int = SMI_LENGTH,
                  smoothing: int = SMI_SMOOTHING,
                  signal: int = SMI_SIGNAL) -> pd.DataFrame:
    """Return SMI K and D using rolling midpoint, double EMA smoothing."""
    required = {"High", "Low", "Close"}
    if frame is None or frame.empty or not required.issubset(frame.columns):
        return pd.DataFrame(index=getattr(frame, "index", None),
                            columns=["SMI_K", "SMI_D"], dtype=float)
    high = pd.to_numeric(frame["High"], errors="coerce")
    low = pd.to_numeric(frame["Low"], errors="coerce")
    close = pd.to_numeric(frame["Close"], errors="coerce")
    highest = high.rolling(length, min_periods=length).max()
    lowest = low.rolling(length, min_periods=length).min()
    midpoint = (highest + lowest) / 2.0
    relative = close - midpoint
    half_range = (highest - lowest) / 2.0
    numerator = _ema(_ema(relative, smoothing), smoothing)
    denominator = _ema(_ema(half_range, smoothing), smoothing)
    k = 100.0 * numerator / denominator.replace(0, np.nan)
    d = _ema(k, signal)
    return pd.DataFrame({"SMI_K": k, "SMI_D": d}, index=frame.index)


def calculate_directional_ppv(frame: pd.DataFrame, lookback: int = PPV_LOOKBACK) -> pd.DataFrame:
    """Directional PPV: current up/down volume must beat opposite-day volume
    from the prior lookback bars. No SMA filter is added.
    """
    required = {"Close", "Volume"}
    if frame is None or frame.empty or not required.issubset(frame.columns):
        return pd.DataFrame(index=getattr(frame, "index", None),
                            columns=["Bullish_PPV", "Bearish_PPV"], dtype=bool)
    close = pd.to_numeric(frame["Close"], errors="coerce")
    volume = pd.to_numeric(frame["Volume"], errors="coerce")
    change = close.diff()
    bullish, bearish = [], []
    for pos in range(len(frame)):
        start = max(1, pos - lookback)
        prior = slice(start, pos)
        prior_down = volume.iloc[prior][change.iloc[prior] < 0]
        prior_up = volume.iloc[prior][change.iloc[prior] > 0]
        current_up = pos > 0 and pd.notna(change.iloc[pos]) and change.iloc[pos] > 0
        current_down = pos > 0 and pd.notna(change.iloc[pos]) and change.iloc[pos] < 0
        bullish.append(bool(current_up and len(prior_down) and pd.notna(volume.iloc[pos])
                            and volume.iloc[pos] > prior_down.max()))
        bearish.append(bool(current_down and len(prior_up) and pd.notna(volume.iloc[pos])
                            and volume.iloc[pos] > prior_up.max()))
    return pd.DataFrame({"Bullish_PPV": bullish, "Bearish_PPV": bearish},
                        index=frame.index)


def _cross_up(k: pd.Series, d: pd.Series, pos: int) -> bool:
    return pos > 0 and all(pd.notna(x) for x in
        (k.iloc[pos - 1], d.iloc[pos - 1], k.iloc[pos], d.iloc[pos])) and (
        k.iloc[pos - 1] <= d.iloc[pos - 1] and k.iloc[pos] > d.iloc[pos]
    )


def _cross_down(k: pd.Series, d: pd.Series, pos: int) -> bool:
    return pos > 0 and all(pd.notna(x) for x in
        (k.iloc[pos - 1], d.iloc[pos - 1], k.iloc[pos], d.iloc[pos])) and (
        k.iloc[pos - 1] >= d.iloc[pos - 1] and k.iloc[pos] < d.iloc[pos]
    )


def _zone_allowed(setup: str, sector_zone: str, microsector_zone: str) -> bool:
    buy = setup.startswith("BUY")
    allowed = {"Leading", "Improving"} if buy else {"Weakening", "Lagging"}
    return sector_zone in allowed and microsector_zone in allowed


def evaluate_latest_setup(frame: pd.DataFrame, sector_zone: str,
                          microsector_zone: str) -> dict | None:
    """Evaluate only the last supplied (already completed) bar."""
    required = {"Open", "High", "Low", "Close", "Volume"}
    if frame is None or len(frame) < 22 or not required.issubset(frame.columns):
        return None
    data = frame.sort_index().copy()
    smi = calculate_smi(data)
    ppv = calculate_directional_ppv(data)
    pos = len(data) - 1
    k, d = smi["SMI_K"], smi["SMI_D"]
    if pd.isna(k.iloc[pos]) or pd.isna(d.iloc[pos]):
        return None
    prev2_high = pd.to_numeric(data["High"], errors="coerce").iloc[pos - 2:pos].max()
    prev2_low = pd.to_numeric(data["Low"], errors="coerce").iloc[pos - 2:pos].min()
    close = float(data["Close"].iloc[pos])
    k_now, d_now = float(k.iloc[pos]), float(d.iloc[pos])
    k_prev, d_prev = float(k.iloc[pos - 1]), float(d.iloc[pos - 1])
    k_rising, d_rising = k_now > k_prev, d_now > d_prev
    k_falling, d_falling = k_now < k_prev, d_now < d_prev

    setup = None
    if (k_now < SMI_OVERSOLD and d_now < SMI_OVERSOLD and k_rising and d_rising
            and close > prev2_high and bool(ppv["Bullish_PPV"].iloc[pos])):
        setup = "BUY 1 · Oversold recovery"
    elif (_cross_up(k, d, pos) and k_now > SMI_OVERBOUGHT
          and bool(ppv["Bullish_PPV"].iloc[pos])):
        setup = "BUY 2 · Positive momentum"
    elif (k_now > SMI_OVERBOUGHT and d_now > SMI_OVERBOUGHT
          and k_falling and d_falling and _cross_down(k, d, pos)
          and close < prev2_low):
        setup = "SELL 1 · Overbought reversal"
    elif (_cross_down(k, d, pos) and k_now < SMI_OVERSOLD
          and bool(ppv["Bearish_PPV"].iloc[pos])):
        setup = "SELL 2 · Negative momentum"

    if not setup or not _zone_allowed(setup, sector_zone, microsector_zone):
        return None
    return {
        "Setup": setup, "SMI K": round(k_now, 2), "SMI D": round(d_now, 2),
        "PPV": "Bullish" if setup.startswith("BUY") else "Bearish",
        "Close": close, "Signal date": pd.Timestamp(data.index[pos]).date().isoformat(),
        "Sector zone": sector_zone, "Microsector zone": microsector_zone,
    }
