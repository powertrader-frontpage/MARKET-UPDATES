"""Non-repainting SMI + directional PPV signal engine for FYERS Phase 1.

All inputs must be chronologically ordered OHLCV bars. The caller is responsible
for supplying completed daily bars or completed weekly bars only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from smi_ppv_config import (SMI_LENGTH, SMI_SMOOTHING, SMI_SIGNAL,
                            SMI_OVERBOUGHT, SMI_OVERSOLD, PPV_LOOKBACK)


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
    """Canonical HVQ Scanner PPV logic, mirrored for bearish setups.

    Bullish: up-close, close above 10-session SMA, and volume greater than
    the maximum down-day volume in the preceding 10 sessions.
    Bearish: exact directional mirror (down-close, below 10-session SMA,
    volume greater than maximum up-day volume in the preceding 10 sessions).
    The caller supplies completed candles only.
    """
    required = {"Close", "Volume"}
    if frame is None or frame.empty or not required.issubset(frame.columns):
        return pd.DataFrame(index=getattr(frame, "index", None),
                            columns=["Bullish_PPV", "Bearish_PPV"], dtype=bool)
    data = frame.copy().reset_index(drop=True)
    close = pd.to_numeric(data["Close"], errors="coerce")
    volume = pd.to_numeric(data["Volume"], errors="coerce")
    sma = close.rolling(10, min_periods=10).mean()
    bullish = [False] * len(data)
    bearish = [False] * len(data)
    for pos in range(10, len(data)):
        prior_down_volumes = []
        prior_up_volumes = []
        # Same prior-10-session comparison used in Canonical HVQ Scanner.
        for prior_pos in range(pos - lookback, pos):
            if prior_pos <= 0:
                continue
            prior_change = close.iloc[prior_pos] - close.iloc[prior_pos - 1]
            if pd.isna(prior_change) or pd.isna(volume.iloc[prior_pos]):
                continue
            if prior_change < 0:
                prior_down_volumes.append(float(volume.iloc[prior_pos]))
            elif prior_change > 0:
                prior_up_volumes.append(float(volume.iloc[prior_pos]))
        latest_change = close.iloc[pos] - close.iloc[pos - 1]
        if pd.isna(latest_change) or pd.isna(volume.iloc[pos]) or pd.isna(sma.iloc[pos]):
            continue
        bullish[pos] = bool(
            latest_change > 0 and close.iloc[pos] > sma.iloc[pos]
            and prior_down_volumes and volume.iloc[pos] > max(prior_down_volumes)
        )
        bearish[pos] = bool(
            latest_change < 0 and close.iloc[pos] < sma.iloc[pos]
            and prior_up_volumes and volume.iloc[pos] > max(prior_up_volumes)
        )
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
    elif (_cross_up(k, d, pos) and k_now > 0
          and close > prev2_high
          and bool(ppv["Bullish_PPV"].iloc[pos])):
        setup = "BUY 2 · Positive momentum"
    elif (k_now > SMI_OVERBOUGHT and d_now > SMI_OVERBOUGHT
          and k_falling and d_falling and _cross_down(k, d, pos)
          and close < prev2_low and bool(ppv["Bearish_PPV"].iloc[pos])):
        setup = "SELL 1 · Overbought reversal"
    elif (_cross_down(k, d, pos) and k_now < 0
          and close < prev2_low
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
