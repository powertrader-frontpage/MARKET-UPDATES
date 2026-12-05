"""Weinstein + STC rotation signals for the canonical 221-stock F&O universe.

Signals are calculated independently on completed daily and weekly candles.
Daily Weinstein uses a 150-session proxy for the classic 30-week average;
weekly Weinstein uses the classic 30-week average directly.
"""
from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

from canonical_microsector import load_canonical_microsectors
from canonical_rotation_context import ensure_canonical_rotation_context


STC_LENGTH = 12
STC_FAST = 26
STC_SLOW = 50
STC_ALPHA = 0.5
BUY_ZONES = {"Leading", "Improving"}
SELL_ZONES = {"Weakening", "Lagging"}


@st.cache_data(ttl=300, show_spinner=False)
def _download_prices(tickers: tuple[str, ...]) -> pd.DataFrame:
    frames = []
    for start in range(0, len(tickers), 60):
        batch = list(tickers[start:start + 60])
        try:
            raw = yf.download(
                batch, period="3y", interval="1d", group_by="ticker",
                auto_adjust=True, actions=False, progress=False, threads=False,
            )
            if raw is None or raw.empty:
                continue
            for ticker in batch:
                try:
                    if isinstance(raw.columns, pd.MultiIndex):
                        if ticker not in raw.columns.get_level_values(0):
                            continue
                        part = raw[ticker].copy()
                    else:
                        if len(batch) != 1:
                            continue
                        part = raw.copy()
                    if "Close" not in part:
                        continue
                    part = part.reset_index()
                    date_col = "Date" if "Date" in part.columns else "Datetime"
                    if date_col not in part:
                        continue
                    part = part.rename(columns={date_col: "Date"})
                    part["Date"] = pd.to_datetime(part["Date"], errors="coerce")
                    if getattr(part["Date"].dt, "tz", None) is not None:
                        part["Date"] = part["Date"].dt.tz_localize(None)
                    for col in ("Open", "High", "Low", "Close", "Volume"):
                        if col in part:
                            part[col] = pd.to_numeric(part[col], errors="coerce")
                    part = part.dropna(subset=["Date", "Close"]).sort_values("Date")
                    if not part.empty:
                        part["Ticker"] = ticker
                        frames.append(part[["Date", "Ticker", "Close"]])
                except Exception:
                    continue
        except Exception:
            continue
    if not frames:
        return pd.DataFrame(columns=["Date", "Ticker", "Close"])
    return pd.concat(frames, ignore_index=True).drop_duplicates(
        ["Date", "Ticker"], keep="last"
    )


def _stc(close: pd.Series) -> pd.Series:
    close = pd.to_numeric(close, errors="coerce").astype(float)
    fast = close.ewm(span=STC_FAST, adjust=False).mean()
    slow = close.ewm(span=STC_SLOW, adjust=False).mean()
    macd = fast - slow
    low_macd = macd.rolling(STC_LENGTH, min_periods=STC_LENGTH).min()
    high_macd = macd.rolling(STC_LENGTH, min_periods=STC_LENGTH).max()
    macd_range = high_macd - low_macd
    first = ((macd - low_macd) / macd_range.replace(0, np.nan) * 100)
    first = first.ffill()
    second = first.ewm(alpha=STC_ALPHA, adjust=False).mean()
    low_second = second.rolling(STC_LENGTH, min_periods=STC_LENGTH).min()
    high_second = second.rolling(STC_LENGTH, min_periods=STC_LENGTH).max()
    second_range = high_second - low_second
    second_scaled = ((second - low_second) / second_range.replace(0, np.nan) * 100).ffill()
    return second_scaled.ewm(alpha=STC_ALPHA, adjust=False).mean().clip(0, 100)


def _stage(close: pd.Series, ma_length: int) -> pd.Series:
    close = pd.to_numeric(close, errors="coerce")
    average = close.rolling(ma_length, min_periods=ma_length).mean()
    slope = average - average.shift(max(5, ma_length // 10))
    rising = slope > 0
    falling = slope < 0
    # Classic stage eligibility is deliberately strict: only above a rising
    # long-term average is Stage 2; only below a falling average is Stage 4.
    return pd.Series(
        np.select(
            [close > average, close < average],
            [
                np.where(rising, "Stage 2", "Stage 3"),
                np.where(falling, "Stage 4", "Stage 1"),
            ],
            default="Unclassified",
        ),
        index=close.index,
        dtype="object",
    )


def _completed_daily(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.sort_values("Date").drop_duplicates("Date", keep="last").copy()
    if data.empty:
        return data
    # Yahoo daily history can include today's developing candle. Exclude it
    # using the India session date; the most recent completed session remains.
    today = datetime.now(ZoneInfo("Asia/Kolkata")).date()
    data = data[data["Date"].dt.date < today]
    return data.reset_index(drop=True)


def _completed_weekly(daily: pd.DataFrame) -> pd.DataFrame:
    if daily.empty:
        return pd.DataFrame(columns=["Date", "Close"])
    series = daily.set_index("Date")["Close"].sort_index()
    weekly = series.resample("W-FRI").last().dropna().to_frame("Close")
    today = datetime.now(ZoneInfo("Asia/Kolkata")).date()
    # A weekly candle is complete only after Friday's session has ended.
    if today.weekday() != 4 or datetime.now(ZoneInfo("Asia/Kolkata")).hour < 16:
        current_week = today + pd.Timedelta(days=(4 - today.weekday()) % 7)
        weekly = weekly[weekly.index.date < current_week]
    return weekly.reset_index()


def _latest_signal(close: pd.Series, timeframe: str, stage_length: int):
    close = pd.to_numeric(close, errors="coerce").dropna()
    min_rows = max(stage_length + 25, STC_LENGTH * 3 + STC_SLOW)
    if len(close) < min_rows:
        return None
    stage = _stage(close, stage_length)
    stc = _stc(close)
    valid = pd.DataFrame({"Close": close, "Stage": stage, "STC": stc}).dropna()
    if len(valid) < 3:
        return None
    previous, current = valid.iloc[-2], valid.iloc[-1]
    stc_green = current["STC"] > previous["STC"]
    stc_red = current["STC"] < previous["STC"]
    previous_green = previous["STC"] > valid["STC"].iloc[-3]
    previous_red = previous["STC"] < valid["STC"].iloc[-3]
    buy_turn = stc_green and previous_red and previous["STC"] < 20
    sell_turn = stc_red and previous_green and previous["STC"] > 80
    stage_now, stage_before = str(current["Stage"]), str(previous["Stage"])
    signal = "WAIT"
    warning = ""
    if stage_now != "Stage 2" and stage_before == "Stage 2":
        signal = "EXIT BUY"
    elif stage_now != "Stage 4" and stage_before == "Stage 4":
        signal = "EXIT SELL"
    elif stage_now == "Stage 2" and buy_turn:
        signal = "BUY"
    elif stage_now == "Stage 4" and sell_turn:
        signal = "SELL"
    elif stage_now == "Stage 2" and stc_red:
        warning = "Exit Buy Warning"
    elif stage_now == "Stage 4" and stc_green:
        warning = "Exit Sell Warning"
    return {
        "Signal": signal,
        "STC Warning": warning or "—",
        "Stage": stage_now,
        "Previous Stage": stage_before,
        "STC": round(float(current["STC"]), 2),
        "STC Direction": "Green" if stc_green else "Red" if stc_red else "Flat",
        "Close": round(float(current["Close"]), 2),
        "Signal Date": pd.Timestamp(valid.index[-1]).strftime("%d %b %Y"),
    }


def _build_timeframe_rows(master: pd.DataFrame, prices: pd.DataFrame, timeframe: str):
    rows = []
    for item in master.itertuples(index=False):
        history = prices.loc[prices["Ticker"].eq(item.Yahoo_Symbol)].sort_values("Date")
        if history.empty:
            continue
        daily = _completed_daily(history)
        if timeframe == "Daily":
            data = daily.set_index("Date")["Close"] if not daily.empty else pd.Series(dtype=float)
            length = 150
        else:
            weekly = _completed_weekly(daily)
            data = weekly.set_index("Date")["Close"] if not weekly.empty else pd.Series(dtype=float)
            length = 30
        result = _latest_signal(data, timeframe, length)
        if result:
            rows.append({
                "Symbol": item.Symbol,
                "Company": item.Company,
                "Sector": item.Sector,
                "Microsector": item.Microsector,
                **result,
            })
    return pd.DataFrame(rows)


def _apply_group_filters(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    sector_zones = st.session_state.get("master_sector_rotation_zones", {})
    micro_zones = st.session_state.get("master_microsector_rotation_zones", {})
    out = frame.copy()
    out["Sector Zone"] = out["Sector"].map(sector_zones).fillna("Unclassified")
    out["Microsector Zone"] = out["Microsector"].map(micro_zones).fillna("Unclassified")
    buy_ok = out["Sector Zone"].isin(BUY_ZONES) & out["Microsector Zone"].isin(BUY_ZONES)
    sell_ok = out["Sector Zone"].isin(SELL_ZONES) & out["Microsector Zone"].isin(SELL_ZONES)
    out["Group Filter"] = np.select([buy_ok, sell_ok], ["BUY eligible", "SELL eligible"], default="WAIT")
    out.loc[out["Signal"].isin(["BUY"]) & ~buy_ok, "Signal"] = "WAIT · GROUP FILTER"
    out.loc[out["Signal"].isin(["SELL"]) & ~sell_ok, "Signal"] = "WAIT · GROUP FILTER"
    return out


def render_weinstein_shk_rotation(master: pd.DataFrame | None = None):
    st.title("🧭 Weinstein SHK Rotation")
    st.caption(
        "Canonical F&O universe · Weinstein stage eligibility + Schaff Trend Cycle timing · "
        "Daily and Weekly engines run independently on completed candles"
    )
    if master is None or master.empty:
        try:
            _, _, master = load_canonical_microsectors()
        except Exception as exc:
            st.error(f"Canonical F&O master unavailable: {type(exc).__name__}: {exc}")
            return
    if len(master) != 221 or master["Symbol"].nunique() != 221:
        st.error("Integrity check failed: this scanner requires exactly 221 unique canonical F&O stocks.")
        return

    with st.expander("Signal rules", expanded=False):
        st.markdown(
            "- **BUY:** Stage 2 + STC turns red-to-green with the previous STC below 20.\n"
            "- **SELL:** Stage 4 + STC turns green-to-red with the previous STC above 80.\n"
            "- **Exit:** Weinstein stage invalidation is the confirmed exit; STC reversal first is an early warning.\n"
            "- **Re-buy / Re-sell:** Fresh qualifying STC reversal after an exit, while the same Weinstein stage remains valid.\n"
            "- **Group filter:** both sector and microsector must be Leading/Improving for BUY, or Weakening/Lagging for SELL.\n"
            "- **Base filter:** minimum base duration 4 weeks; minimum advance defaults to 10% (5–20% setting)."
        )
    min_advance = st.slider(
        "Minimum advance between bases (%)", min_value=5, max_value=20,
        value=10, step=1, key="shk_minimum_advance",
        help="The first breakout is exempt. This control is retained for the Weinstein base screen.",
    )
    st.caption(f"Selected minimum advance: {min_advance}% · Minimum base duration: 4 completed weeks")
    if st.button("Scan / refresh 221 F&O stocks", type="primary", key="shk_scan_refresh"):
        _download_prices.clear()
        st.session_state.pop("shk_rotation_results", None)

    if "shk_rotation_results" not in st.session_state:
        with st.spinner("Downloading daily history and calculating independent Daily / Weekly signals…"):
            tickers = tuple(master["Yahoo_Symbol"].astype(str).tolist())
            prices = _download_prices(tickers)
            if prices.empty:
                st.error("Price history is unavailable. No sample or substitute values are displayed.")
                return
            try:
                ready, error = ensure_canonical_rotation_context(
                    {name: (str(group["Sector"].iloc[0]), group["Yahoo_Symbol"].tolist())
                     for name, group in master.groupby("Microsector", sort=True)}
                )
                if not ready:
                    st.warning(f"Sector/microsector rotation filters unavailable: {error}")
            except Exception as exc:
                st.warning(f"Sector/microsector rotation filters unavailable: {type(exc).__name__}: {exc}")
            daily_rows = _apply_group_filters(_build_timeframe_rows(master, prices, "Daily"))
            weekly_rows = _apply_group_filters(_build_timeframe_rows(master, prices, "Weekly"))
            st.session_state["shk_rotation_results"] = {
                "Daily": daily_rows,
                "Weekly": weekly_rows,
                "asof": datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%d %b %Y %H:%M IST"),
            }

    result = st.session_state.get("shk_rotation_results", {})
    st.caption(f"Last calculated: {result.get('asof', '—')} · Data source: Yahoo Finance daily adjusted closes")
    daily, weekly = result.get("Daily", pd.DataFrame()), result.get("Weekly", pd.DataFrame())
    tabs = st.tabs(["Daily Signals", "Weekly Signals", "Signal Definitions"])
    for tab, frame, label in ((tabs[0], daily, "Daily"), (tabs[1], weekly, "Weekly")):
        with tab:
            if frame.empty:
                st.info(f"No {label.lower()} signals are currently available. Check source history and refresh.")
                continue
            counts = frame["Signal"].value_counts()
            cols = st.columns(4)
            for col, name in zip(cols, ("BUY", "SELL", "EXIT BUY", "EXIT SELL")):
                col.metric(name, int(counts.get(name, 0)))
            signal_filter = st.multiselect(
                f"Show {label.lower()} signals",
                sorted(frame["Signal"].dropna().unique().tolist()),
                default=[x for x in ("BUY", "SELL", "EXIT BUY", "EXIT SELL", "WAIT") if x in set(frame["Signal"])],
                key=f"shk_signal_filter_{label.lower()}",
            )
            view = frame[frame["Signal"].isin(signal_filter)].copy()
            st.dataframe(view, use_container_width=True, hide_index=True)
            st.download_button(
                f"Download {label.lower()} signals CSV",
                view.to_csv(index=False).encode("utf-8"),
                f"weinstein_shk_{label.lower()}_signals.csv",
                "text/csv",
                key=f"shk_download_{label.lower()}",
            )
    with tabs[2]:
        st.markdown(
            "**Daily Weinstein proxy:** 150-session moving average. **Weekly Weinstein:** 30-week moving average. "
            "Stage 2 requires price above a rising average; Stage 4 requires price below a falling average. "
            "The other sides are classified as Stage 3 / Stage 1 respectively.\n\n"
            "**STC:** Pine-compatible EMA 26/50 MACD normalization, 12-period stochastic smoothing, alpha 0.5. "
            "STC reversal warnings are displayed separately and do not independently close a position."
        )
