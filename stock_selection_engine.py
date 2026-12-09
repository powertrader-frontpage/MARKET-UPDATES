"""Daily Stock Selection Engine for the Fyers Phase 1 dashboard.

Uses the dashboard's existing stock, microsector and parent-sector rotation outputs.
Signals are evaluated only on completed daily candles.
"""
from __future__ import annotations

import pandas as pd


# Match the dashboard's established broad-group to official-sector crosswalk.
# Groups without an established parent-sector mapping are excluded, not guessed.
_GROUP_TO_SECTOR = {
    # Only broad groups with a defensible one-to-one official sector-index match.
    # Other groups are intentionally excluded rather than assigned a guessed proxy.
    "Pharma": "Pharma",
    "Technology": "IT",
    "Media & Services": "Media",
    "Financials": "Financial Services",
    "Auto": "Auto",
    "Real Estate": "Realty",
}


def _symbol_frame(raw: pd.DataFrame, symbol: str) -> pd.DataFrame:
    if raw is None or raw.empty or not isinstance(raw.columns, pd.MultiIndex):
        return pd.DataFrame()
    for key in ((symbol, "Close"), ("Close", symbol)):
        if key in raw.columns:
            try:
                frame = raw[symbol].copy() if key[0] == symbol else raw.xs(symbol, axis=1, level=1).copy()
                break
            except Exception:
                frame = pd.DataFrame()
    else:
        return pd.DataFrame()
    frame = frame.rename_axis("Date").reset_index()
    required = {"Open", "High", "Low", "Close", "Volume"}
    if not required.issubset(frame.columns):
        return pd.DataFrame()
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    for col in required:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame.dropna(subset=["Date", "Open", "High", "Low", "Close", "Volume"]).sort_values("Date")


def build_stock_selection_candidates(
    raw: pd.DataFrame,
    stock_rows: list[dict],
    micro_df: pd.DataFrame,
    rotation_rows: list[dict],
    today=None,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Return independent BUY and SELL candidate tables plus the evaluated session date."""
    from datetime import date

    as_of = pd.Timestamp(today) if today is not None else pd.Timestamp.now(tz="Asia/Kolkata")
    current_date = as_of.date()
    # Include today's daily bar only after the NSE cash-market close plus a small data-settlement buffer.
    completed_through = current_date if as_of.strftime("%H:%M") >= "15:35" else (current_date - pd.Timedelta(days=1))
    sector_zones = {
        str(row.get("Sector")): str(row.get("Current zone"))
        for row in (rotation_rows or [])
        if row.get("Sector") and row.get("Current zone")
    }
    micro_lookup = {}
    if isinstance(micro_df, pd.DataFrame) and not micro_df.empty:
        for row in micro_df.to_dict("records"):
            micro_lookup[str(row.get("Micro sector"))] = {
                "zone": str(row.get("Zone", "Unavailable")),
            }

    buy_rows, sell_rows = [], []
    seen = set()
    evaluated_date = ""
    for item in stock_rows or []:
        symbol = str(item.get("Stock", "")).strip()
        micro = str(item.get("Micro sector", "")).strip()
        group = str(item.get("Group", "")).strip()
        if not symbol or not micro:
            continue
        # Retain one membership row per stock/microsector; do not duplicate the same match.
        key = (symbol, micro)
        if key in seen:
            continue
        seen.add(key)
        ticker = symbol if symbol.endswith(".NS") else symbol + ".NS"
        frame = _symbol_frame(raw, ticker)
        # Twenty prior sessions are needed for volume; longer EMAs are informational only.
        if len(frame) < 22:
            continue
        # Exclude an in-progress daily candle; include today's bar only after 15:35 IST.
        frame = frame[frame["Date"].dt.date <= completed_through].copy()
        if len(frame) < 22:
            continue
        latest = frame.iloc[-1]
        evaluated_date = latest["Date"].strftime("%d %b %Y")

        sector = _GROUP_TO_SECTOR.get(group)
        if not sector:
            continue
        sector_zone = sector_zones.get(sector, "Unavailable")
        micro_zone = micro_lookup.get(micro, {}).get("zone", "Unavailable")
        stock_zone = str(item.get("Stock Rotation Zone", "Unavailable"))
        # Existing zone-streak counts the entry session as day 1; expose age 0 on entry.
        try:
            streak_days = int(item.get("Days in current zone"))
        except (TypeError, ValueError):
            continue
        if streak_days < 1:
            continue
        stock_age = streak_days - 1
        if stock_age > 5:
            continue

        previous = frame.iloc[-3:-1]
        if len(previous) != 2:
            continue
        evaluated_date = latest["Date"].strftime("%d %b %Y")

        # EMA context: informational for BUY; fresh 5/10 EMA cross-down is the SELL trigger.
        ma_status = []
        fresh_breakdown_emas = []
        fresh_reclaim_emas = []
        for span in (5, 10, 20, 50, 100, 200):
            ema = frame["Close"].ewm(span=span, adjust=False, min_periods=span).mean()
            current_ema = ema.iloc[-1]
            prior_ema = ema.iloc[-2] if len(ema) >= 2 else float("nan")
            prior_close = frame["Close"].iloc[-2] if len(frame) >= 2 else float("nan")
            if pd.isna(current_ema):
                continue
            if (
                span in (5, 10)
                and pd.notna(prior_ema)
                and pd.notna(prior_close)
                and prior_close >= prior_ema
                and latest["Close"] < current_ema
            ):
                fresh_breakdown_emas.append(f"{span} EMA")
            if pd.notna(prior_ema) and pd.notna(prior_close) and prior_close <= prior_ema and latest["Close"] > current_ema:
                ma_status.append(f"Reclaimed {span} EMA")
                if span in (5, 10):
                    fresh_reclaim_emas.append(f"{span} EMA")
            elif latest["Close"] > current_ema:
                ma_status.append(f"Above {span} EMA")
            elif span in (5, 10):
                ma_status.append(f"⚠ Below {span} EMA")
            else:
                ma_status.append(f"Below {span} EMA")
        ma_status_text = " · ".join(ma_status) if ma_status else "EMA data unavailable"

        # Match dashboard confirmation: current volume / preceding 20-session average.
        vol_avg = frame["Volume"].shift(1).rolling(20, min_periods=20).mean().iloc[-1]
        if pd.isna(vol_avg) or vol_avg <= 0:
            continue
        volume_ratio = float(latest["Volume"] / vol_avg)
        buy_high_volume = volume_ratio >= 1.5
        sell_high_volume = volume_ratio >= 1.2
        bullish_candle = latest["Close"] > latest["Open"]
        bearish_candle = latest["Close"] < latest["Open"]
        volume_classification = (
            ("High-volume buying" if buy_high_volume else "Low-volume buying")
            if bullish_candle else
            ("High-volume selling" if sell_high_volume else "Low-volume selling")
            if bearish_candle else "Neutral candle"
        )
        base = {
            "Stock": symbol,
            "Signal date": evaluated_date,
            "Close": float(latest["Close"]),
            "Volume classification": volume_classification,
            "EMA status": ma_status_text,
            "Fresh breakdown EMA": " / ".join(fresh_breakdown_emas),
            "Fresh 5/10 EMA reclaim": " / ".join(fresh_reclaim_emas),
            "Sector": sector,
            "Sector zone": sector_zone,
            "Microsector": micro,
            "Microsector zone": micro_zone,
            "Stock zone": stock_zone,
            "Stock zone age (sessions)": stock_age,
            "Stock zone entry date": item.get("Zone entry date"),
            "Volume / 20D average": round(volume_ratio, 2),
        }
        if (
            latest["Close"] > float(previous["High"].max())
            and bullish_candle
            and sector_zone in ("Leading", "Improving")
            and micro_zone in ("Leading", "Improving")
            and stock_zone in ("Leading", "Improving")
        ):
            buy_rows.append({**base, "Breakout level": float(previous["High"].max())})
        previous_two_day_low = float(previous["Low"].min())
        if (
            latest["Close"] < previous_two_day_low
            and bearish_candle
            and sector_zone in ("Weakening", "Lagging")
            and micro_zone in ("Weakening", "Lagging")
            and stock_zone in ("Weakening", "Lagging")
        ):
            sell_rows.append({**base, "Breakdown level": previous_two_day_low, "Fresh breakdown EMA": " / ".join(fresh_breakdown_emas)})

    return pd.DataFrame(buy_rows), pd.DataFrame(sell_rows), evaluated_date


def build_weekly_stochastic_mtm_candidates(
    raw: pd.DataFrame,
    stock_rows: list[dict],
    micro_df: pd.DataFrame,
    rotation_rows: list[dict],
    today=None,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Find weekly SMI reversals using completed weekly candles and sector/microsector zones.

    TradingView settings: %K length 15, first smoothing 5, second smoothing 5,
    %D EMA length 15. Stock-zone and daily price-breakout filters are not used.
    """
    as_of = pd.Timestamp(today) if today is not None else pd.Timestamp.now(tz="Asia/Kolkata")
    local_date = as_of.date()
    # A weekly candle is eligible only after Friday's cash-market close and settlement buffer.
    days_since_friday = (local_date.weekday() - 4) % 7
    latest_friday = local_date - pd.Timedelta(days=days_since_friday)
    if local_date.weekday() == 4 and as_of.strftime("%H:%M") < "15:35":
        latest_friday = latest_friday - pd.Timedelta(days=7)
    latest_friday = pd.Timestamp(latest_friday).date()

    sector_zones = {
        str(row.get("Sector")): str(row.get("Current zone"))
        for row in (rotation_rows or [])
        if row.get("Sector") and row.get("Current zone")
    }
    micro_zones = {}
    if isinstance(micro_df, pd.DataFrame) and not micro_df.empty:
        micro_zones = {
            str(row.get("Micro sector")): str(row.get("Zone", "Unavailable"))
            for row in micro_df.to_dict("records")
        }

    bullish_rows, bearish_rows, seen = [], [], set()
    evaluated_week = ""
    for item in stock_rows or []:
        symbol = str(item.get("Stock", "")).strip()
        micro = str(item.get("Micro sector", "")).strip()
        group = str(item.get("Group", "")).strip()
        sector = _GROUP_TO_SECTOR.get(group)
        if not symbol or not micro or not sector:
            continue
        key = (symbol, micro)
        if key in seen:
            continue
        seen.add(key)
        sector_zone = sector_zones.get(sector, "Unavailable")
        micro_zone = micro_zones.get(micro, "Unavailable")
        ticker = symbol if symbol.endswith(".NS") else symbol + ".NS"
        daily = _symbol_frame(raw, ticker)
        if daily.empty:
            continue
        daily = daily[daily["Date"].dt.date <= local_date].copy()
        if daily.empty:
            continue
        weekly = (
            daily.set_index("Date")[["Open", "High", "Low", "Close", "Volume"]]
            .resample("W-FRI", label="right", closed="right")
            .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
            .dropna(subset=["Open", "High", "Low", "Close"])
        )
        weekly = weekly[weekly.index.date <= latest_friday]
        if len(weekly) < 40:
            continue

        highest = weekly["High"].rolling(15, min_periods=15).max()
        lowest = weekly["Low"].rolling(15, min_periods=15).min()
        midpoint = (highest + lowest) / 2.0
        half_range = (highest - lowest) / 2.0
        relative_close = weekly["Close"] - midpoint
        numerator = relative_close.ewm(span=5, adjust=False, min_periods=5).mean().ewm(span=5, adjust=False, min_periods=5).mean()
        denominator = half_range.ewm(span=5, adjust=False, min_periods=5).mean().ewm(span=5, adjust=False, min_periods=5).mean()
        k_line = (100.0 * numerator / denominator).where(denominator > 0)
        d_line = k_line.ewm(span=15, adjust=False, min_periods=15).mean()
        values = pd.concat([k_line.rename("K"), d_line.rename("D")], axis=1).dropna()
        if len(values) < 2:
            continue
        previous, latest = values.iloc[-2], values.iloc[-1]
        evaluated_week = values.index[-1].strftime("%d %b %Y")
        base = {
            "Stock": symbol,
            "Signal week ending": evaluated_week,
            "Stochastic %K": round(float(latest["K"]), 2),
            "Stochastic %D": round(float(latest["D"]), 2),
            "Sector": sector,
            "Sector zone": sector_zone,
            "Microsector": micro,
            "Microsector zone": micro_zone,
        }
        bullish_cross = previous["K"] <= previous["D"] and latest["K"] > latest["D"]
        bearish_cross = previous["K"] >= previous["D"] and latest["K"] < latest["D"]
        if (
            latest["K"] < -30 and latest["D"] < -30 and bullish_cross
            and sector_zone in ("Leading", "Improving")
            and micro_zone in ("Leading", "Improving")
        ):
            bullish_rows.append(base)
        if (
            latest["K"] > 30 and latest["D"] > 30 and bearish_cross
            and sector_zone in ("Weakening", "Lagging")
            and micro_zone in ("Weakening", "Lagging")
        ):
            bearish_rows.append(base)

    return pd.DataFrame(bullish_rows), pd.DataFrame(bearish_rows), evaluated_week
