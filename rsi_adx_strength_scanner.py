"""RSI + ADX strength/weakness scanner for the FYERS Phase 1 main dashboard."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st


def _ohlcv_for_symbol(raw: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Extract one Yahoo batch-download symbol from either MultiIndex column order."""
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        candidates = [
            (symbol, "Open"), (symbol, "High"), (symbol, "Low"), (symbol, "Close"), (symbol, "Volume"),
        ]
        reverse = [
            ("Open", symbol), ("High", symbol), ("Low", symbol), ("Close", symbol), ("Volume", symbol),
        ]
        if all(column in raw.columns for column in candidates):
            frame = raw.loc[:, candidates].copy()
            frame.columns = ["Open", "High", "Low", "Close", "Volume"]
        elif all(column in raw.columns for column in reverse):
            frame = raw.loc[:, reverse].copy()
            frame.columns = ["Open", "High", "Low", "Close", "Volume"]
        else:
            return pd.DataFrame()
    else:
        required = ["Open", "High", "Low", "Close", "Volume"]
        if not all(column in raw.columns for column in required):
            return pd.DataFrame()
        frame = raw[required].copy()

    index = pd.to_datetime(frame.index, errors="coerce")
    if getattr(index, "tz", None) is not None:
        index = index.tz_convert("Asia/Kolkata").tz_localize(None)
    frame.index = index.normalize()
    for column in ["Open", "High", "Low", "Close", "Volume"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame[~frame.index.isna()].dropna(subset=["Open", "High", "Low", "Close"])
    return frame[~frame.index.duplicated(keep="last")].sort_index()


def _completed_daily_bars(frame: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Exclude today's unfinished session before the regular NSE close."""
    if frame.empty:
        return frame
    today = now.date()
    market_session_may_be_open = now.weekday() < 5 and now.strftime("%H:%M") < "15:45"
    if market_session_may_be_open:
        frame = frame.loc[[stamp.date() < today for stamp in frame.index]]
    return frame


def _weekly_bars(daily: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    if daily.empty:
        return pd.DataFrame()
    weekly = daily.resample("W-FRI", label="right", closed="right").agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum",
    }).dropna(subset=["Open", "High", "Low", "Close"])
    current_week = now.tz_localize(None).to_period("W-FRI")
    is_week_complete = now.weekday() >= 5 or (now.weekday() == 4 and now.strftime("%H:%M") >= "15:45")
    if not is_week_complete and not weekly.empty and weekly.index[-1].to_period("W-FRI") == current_week:
        weekly = weekly.iloc[:-1]
    return weekly


def _rsi_adx(frame: pd.DataFrame, period: int = 14) -> dict | None:
    if frame is None or len(frame) < 35:
        return None
    high = pd.to_numeric(frame["High"], errors="coerce")
    low = pd.to_numeric(frame["Low"], errors="coerce")
    close = pd.to_numeric(frame["Close"], errors="coerce")
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100.0)
    rsi = rsi.mask((avg_gain == 0) & (avg_loss > 0), 0.0)

    previous_close = close.shift(1)
    true_range = pd.concat([
        high - low, (high - previous_close).abs(), (low - previous_close).abs(),
    ], axis=1).max(axis=1)
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=frame.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=frame.index)
    atr = true_range.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1 / period, adjust=False, min_periods=period).mean() / atr.replace(0, np.nan)
    minus_di = 100 * minus_dm.ewm(alpha=1 / period, adjust=False, min_periods=period).mean() / atr.replace(0, np.nan)
    di_sum = (plus_di + minus_di).replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / di_sum
    adx = dx.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()

    values = pd.DataFrame({"RSI": rsi, "ADX": adx}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(values) < 2:
        return None
    latest, previous = values.iloc[-1], values.iloc[-2]
    return {
        "RSI": float(latest["RSI"]),
        "Previous RSI": float(previous["RSI"]),
        "ADX": float(latest["ADX"]),
        "Previous ADX": float(previous["ADX"]),
        "RSI rising": bool(latest["RSI"] > previous["RSI"]),
        "RSI falling": bool(latest["RSI"] < previous["RSI"]),
        "ADX rising": bool(latest["ADX"] > previous["ADX"]),
        "As of": values.index[-1].strftime("%d %b %Y"),
    }


def build_rsi_adx_results(
    raw: pd.DataFrame,
    master: pd.DataFrame,
    sector_zones: dict[str, str],
    microsector_zones: dict[str, str],
) -> tuple[dict[str, pd.DataFrame], str | None]:
    """Build independent daily and weekly scans using only the authoritative FYERS master."""
    if raw is None or raw.empty:
        return {}, "The existing Main Dashboard constituent price batch is unavailable."
    if master is None or master.empty:
        return {}, "The authoritative FYERS 450-stock master is unavailable."

    now = pd.Timestamp.now(tz="Asia/Kolkata")
    bullish_rows = {"Daily": [], "Weekly": []}
    bearish_rows = {"Daily": [], "Weekly": []}
    scanned = 0
    for row in master.itertuples(index=False):
        sector = str(row.Official_Sector)
        microsector = str(row.Microsector)
        sector_zone = sector_zones.get(sector)
        micro_zone = microsector_zones.get(microsector)
        if not sector_zone or not micro_zone:
            continue
        tickers = [item.strip().upper() for item in str(row.Stock_Tickers).split(",") if item.strip()]
        for ticker in tickers:
            symbol = ticker if ticker.endswith(".NS") else ticker + ".NS"
            daily = _completed_daily_bars(_ohlcv_for_symbol(raw, symbol), now)
            if daily.empty:
                continue
            scanned += 1
            weekly = _weekly_bars(daily, now)
            daily_metrics = _rsi_adx(daily)
            weekly_metrics = _rsi_adx(weekly)

            def adx_direction_label(item):
                if not item:
                    return "Unavailable"
                if item["ADX rising"]:
                    return "Rising ↑"
                if item["ADX"] < item["Previous ADX"]:
                    return "Falling ↓"
                return "Flat →"

            daily_adx_trend = adx_direction_label(daily_metrics)
            weekly_adx_trend = adx_direction_label(weekly_metrics)
            alignment_key = (daily_adx_trend, weekly_adx_trend)
            alignment_labels = {
                ("Rising ↑", "Rising ↑"): "Both rising",
                ("Rising ↑", "Falling ↓"): "Daily rising · Weekly falling",
                ("Falling ↓", "Rising ↑"): "Daily falling · Weekly rising",
                ("Falling ↓", "Falling ↓"): "Both falling",
            }
            adx_alignment = alignment_labels.get(alignment_key, "Flat / insufficient data")

            for timeframe, bars, metrics in (
                ("Daily", daily, daily_metrics),
                ("Weekly", weekly, weekly_metrics),
            ):
                if not metrics:
                    continue
                record = {
                    "Stock": symbol.removesuffix(".NS"),
                    "Sector": sector,
                    "Sector Zone": sector_zone,
                    "Microsector": microsector,
                    "Microsector Zone": micro_zone,
                    "Daily ADX": round(daily_metrics["ADX"], 2) if daily_metrics else np.nan,
                    "Daily ADX Trend": daily_adx_trend,
                    "Weekly ADX": round(weekly_metrics["ADX"], 2) if weekly_metrics else np.nan,
                    "Weekly ADX Trend": weekly_adx_trend,
                    "ADX Alignment": adx_alignment,
                    **{key: round(value, 2) if isinstance(value, float) else value for key, value in metrics.items()},
                }
                if (
                    metrics["RSI"] > 40 and metrics["RSI rising"]
                    and metrics["ADX"] > 20 and metrics["ADX rising"]
                    and sector_zone in ("Leading", "Improving")
                    and micro_zone in ("Leading", "Improving")
                ):
                    bullish_rows[timeframe].append(record)
                if (
                    metrics["RSI"] < 65 and metrics["RSI falling"]
                    and metrics["ADX"] > 20 and metrics["ADX rising"]
                    and sector_zone in ("Lagging", "Weakening")
                    and micro_zone in ("Lagging", "Weakening")
                ):
                    bearish_rows[timeframe].append(record)

    sort_columns = ["ADX", "RSI"]
    results = {}
    for timeframe in ("Daily", "Weekly"):
        bullish = pd.DataFrame(bullish_rows[timeframe])
        bearish = pd.DataFrame(bearish_rows[timeframe])
        if not bullish.empty:
            bullish = bullish.sort_values(sort_columns, ascending=[False, False]).reset_index(drop=True)
        if not bearish.empty:
            bearish = bearish.sort_values(sort_columns, ascending=[False, True]).reset_index(drop=True)
        results[f"Bullish {timeframe}"] = bullish
        results[f"Bearish {timeframe}"] = bearish
    if scanned == 0:
        return results, "No constituent OHLCV rows could be matched to the FYERS master. Verify the current Main Dashboard price batch."
    return results, None


def _style_adx_direction_columns(frame: pd.DataFrame):
    """Color only the added ADX timeframe context; never alter scanner values or filters."""
    if frame is None or frame.empty:
        return frame

    def direction_style(value):
        value = str(value)
        if value.startswith("Rising"):
            return "background-color: #166534; color: #ffffff; font-weight: 700;"
        if value.startswith("Falling"):
            return "background-color: #b91c1c; color: #ffffff; font-weight: 700;"
        if value.startswith("Flat"):
            return "background-color: #a16207; color: #ffffff; font-weight: 700;"
        return "background-color: #4b5563; color: #ffffff;"

    alignment_styles = {
        "Both rising": "background-color: #166534; color: #ffffff; font-weight: 700;",
        "Daily rising · Weekly falling": "background-color: #a16207; color: #ffffff; font-weight: 700;",
        "Daily falling · Weekly rising": "background-color: #1d4ed8; color: #ffffff; font-weight: 700;",
        "Both falling": "background-color: #b91c1c; color: #ffffff; font-weight: 700;",
        "Flat / insufficient data": "background-color: #4b5563; color: #ffffff;",
    }

    styles = pd.DataFrame("", index=frame.index, columns=frame.columns)
    for column in ("Daily ADX Trend", "Weekly ADX Trend"):
        if column in frame.columns:
            styles[column] = frame[column].map(direction_style)
    if "ADX Alignment" in frame.columns:
        styles["ADX Alignment"] = frame["ADX Alignment"].map(
            lambda value: alignment_styles.get(str(value), "")
        )
    return frame.style.apply(lambda _: styles, axis=None)


def render_rsi_adx_strength_scanner(
    raw: pd.DataFrame,
    master: pd.DataFrame,
    sector_zones: dict[str, str],
    microsector_zones: dict[str, str],
) -> None:
    st.markdown("---")
    st.header("RSI + ADX Strength & Weakness Scanner")
    st.caption(
        "Daily and weekly scans · RSI(14) and ADX(14) · completed candles only · "
        "450-stock FYERS master · sector and microsector zones must both qualify. "
        "Prices are sourced from the Main Dashboard's existing Yahoo Finance OHLCV batch."
    )
    with st.spinner("Calculating RSI and ADX for the FYERS 450 universe…"):
        results, warning = build_rsi_adx_results(raw, master, sector_zones, microsector_zones)
    if warning:
        st.warning(warning)
    if not results:
        return

    bullish_tab, bearish_tab = st.tabs(["🟢 Bullish Recovery", "🔴 Bearish Weakness"])
    with bullish_tab:
        daily_tab, weekly_tab = st.tabs(["Daily", "Weekly"])
        for tab, timeframe in ((daily_tab, "Daily"), (weekly_tab, "Weekly")):
            with tab:
                frame = results.get(f"Bullish {timeframe}", pd.DataFrame())
                st.metric(f"{timeframe} bullish candidates", len(frame))
                if frame.empty:
                    st.info(f"No {timeframe.lower()} stocks currently meet all bullish conditions.")
                else:
                    st.dataframe(_style_adx_direction_columns(frame), use_container_width=True, hide_index=True)
                    st.download_button(
                        f"Download {timeframe} bullish CSV",
                        frame.to_csv(index=False).encode("utf-8-sig"),
                        file_name=f"fyers_rsi_adx_bullish_{timeframe.lower()}.csv",
                        mime="text/csv",
                        key=f"fyers_rsi_adx_bullish_{timeframe.lower()}_download",
                    )
    with bearish_tab:
        daily_tab, weekly_tab = st.tabs(["Daily", "Weekly"])
        for tab, timeframe in ((daily_tab, "Daily"), (weekly_tab, "Weekly")):
            with tab:
                frame = results.get(f"Bearish {timeframe}", pd.DataFrame())
                st.metric(f"{timeframe} bearish candidates", len(frame))
                if frame.empty:
                    st.info(f"No {timeframe.lower()} stocks currently meet all bearish conditions.")
                else:
                    st.dataframe(_style_adx_direction_columns(frame), use_container_width=True, hide_index=True)
                    st.download_button(
                        f"Download {timeframe} bearish CSV",
                        frame.to_csv(index=False).encode("utf-8-sig"),
                        file_name=f"fyers_rsi_adx_bearish_{timeframe.lower()}.csv",
                        mime="text/csv",
                        key=f"fyers_rsi_adx_bearish_{timeframe.lower()}_download",
                    )
    st.caption(
        "RSI direction and ADX direction compare the latest completed candle with the immediately preceding completed candle. "
        "ADX measures trend strength, not direction; the zone filters provide the sector context."
    )
