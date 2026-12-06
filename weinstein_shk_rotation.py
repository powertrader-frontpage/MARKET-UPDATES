"""Weinstein + STC rotation signals for the canonical 221-stock F&O universe.

Signals are calculated independently on completed daily and weekly candles.
Daily Weinstein uses a 150-session proxy for the classic 30-week average;
weekly Weinstein uses the classic 30-week average directly.
"""
from __future__ import annotations

from datetime import datetime, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

from canonical_microsector import load_canonical_microsectors
from canonical_rotation_context import ensure_canonical_rotation_context


STC_LENGTH = 80
STC_FAST = 27
STC_SLOW = 60
STC_ALPHA = 0.5
DAILY_MIN_SIGNAL_GAP = 15
WEEKLY_MIN_SIGNAL_GAP = 8
BUY_ZONES = {"Leading", "Improving"}
SELL_ZONES = {"Weakening", "Lagging"}


@st.cache_data(ttl=300, show_spinner=False)
def _download_price_batch(batch: tuple[str, ...]) -> pd.DataFrame:
    """Download and normalize one cached batch; retry transient Yahoo failures."""
    raw = None
    last_error = None
    for attempt in range(2):
        try:
            raw = yf.download(
                list(batch), period="2y", interval="1d", group_by="ticker",
                auto_adjust=False, actions=False, progress=False, threads=False,
                timeout=15,
            )
            if raw is not None and not raw.empty:
                break
            last_error = "Yahoo Finance returned no rows"
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        if attempt < 1:
            import time
            time.sleep(1.5 * (attempt + 1))

    frames = []
    if raw is None or raw.empty:
        raise RuntimeError(last_error or "Yahoo Finance returned empty history")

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
                frames.append(part[["Date", "Ticker", "Open", "High", "Low", "Close", "Volume"]])
        except Exception:
            continue

    if not frames:
        return pd.DataFrame(columns=["Date", "Ticker", "Open", "High", "Low", "Close", "Volume"])
    return pd.concat(frames, ignore_index=True).drop_duplicates(
        ["Date", "Ticker"], keep="last"
    )


def _download_prices(tickers: tuple[str, ...], progress=None) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Download cached 60-symbol batches concurrently with explicit diagnostics."""
    frames = []
    errors = []
    found = set()
    batch_size = 60
    batches = [tuple(tickers[i:i + batch_size]) for i in range(0, len(tickers), batch_size)]
    with ThreadPoolExecutor(max_workers=min(4, len(batches) or 1)) as pool:
        futures = {pool.submit(_download_price_batch, batch): index for index, batch in enumerate(batches, 1)}
        completed = 0
        for future in as_completed(futures):
            index = futures[future]
            try:
                part = future.result()
                if not part.empty:
                    frames.append(part)
                    found.update(part["Ticker"].dropna().astype(str).unique())
            except Exception as exc:
                errors.append(f"Batch {index}/{len(batches)}: {type(exc).__name__}: {exc}")
            completed += 1
            if progress is not None:
                progress(completed / len(batches), f"Completed {completed}/{len(batches)} batches · {len(found)}/{len(tickers)} stocks received")
    missing = sorted(set(tickers) - found)
    if not frames:
        return pd.DataFrame(columns=["Date", "Ticker", "Open", "High", "Low", "Close", "Volume"]), missing, errors
    prices = pd.concat(frames, ignore_index=True).drop_duplicates(
        ["Date", "Ticker"], keep="last"
    )
    return prices, missing, errors

def _pine_ema(source: pd.Series, length: int) -> pd.Series:
    """TradingView ta.ema recurrence, seeded from the first source value."""
    values = pd.to_numeric(source, errors="coerce").astype(float).to_numpy()
    alpha = 2.0 / (length + 1.0)
    output = np.full(len(values), np.nan, dtype=float)
    previous = np.nan
    for i, value in enumerate(values):
        if np.isnan(value):
            output[i] = previous
            continue
        previous = value if np.isnan(previous) else alpha * value + (1.0 - alpha) * previous
        output[i] = previous
    return pd.Series(output, index=source.index, dtype=float)


def _stc(close: pd.Series) -> pd.Series:
    """Reproduce the supplied [SHK] Pine STC recursion with explicit nz/na handling."""
    close = pd.to_numeric(close, errors="coerce").astype(float)
    macd = _pine_ema(close, STC_FAST) - _pine_ema(close, STC_SLOW)
    lowest = macd.rolling(STC_LENGTH, min_periods=STC_LENGTH).min()
    highest = macd.rolling(STC_LENGTH, min_periods=STC_LENGTH).max()
    first_raw = (macd - lowest) / (highest - lowest) * 100.0

    first_values = []
    previous_first_raw = 0.0
    for i, value in enumerate(first_raw.to_numpy()):
        width = highest.iloc[i] - lowest.iloc[i]
        current = float(value) if np.isfinite(value) and np.isfinite(width) and width > 0 else previous_first_raw
        first_values.append(current)
        previous_first_raw = current
    first = pd.Series(first_values, index=close.index, dtype=float)

    smooth_first = []
    previous = np.nan
    for value in first.to_numpy():
        previous = value if not np.isfinite(previous) else previous + STC_ALPHA * (value - previous)
        smooth_first.append(previous)
    smooth_first = pd.Series(smooth_first, index=close.index, dtype=float)

    second_low = smooth_first.rolling(STC_LENGTH, min_periods=STC_LENGTH).min()
    second_high = smooth_first.rolling(STC_LENGTH, min_periods=STC_LENGTH).max()
    second_raw = (smooth_first - second_low) / (second_high - second_low) * 100.0
    second_values = []
    previous_second_raw = 0.0
    for i, value in enumerate(second_raw.to_numpy()):
        width = second_high.iloc[i] - second_low.iloc[i]
        current = float(value) if np.isfinite(value) and np.isfinite(width) and width > 0 else previous_second_raw
        second_values.append(current)
        previous_second_raw = current

    final_values = []
    previous_final = np.nan
    for value in second_values:
        previous_final = value if not np.isfinite(previous_final) else previous_final + STC_ALPHA * (value - previous_final)
        final_values.append(previous_final)
    return pd.Series(final_values, index=close.index, dtype=float)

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
    now = datetime.now(ZoneInfo("Asia/Kolkata"))
    today = now.date()
    if now.time() < time(16, 0):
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


def _weekly_ohlc(daily: pd.DataFrame) -> pd.DataFrame:
    if daily.empty:
        return pd.DataFrame(columns=["Date", "Open", "High", "Low", "Close", "Volume"])
    indexed = daily.set_index("Date").sort_index()
    weekly = pd.DataFrame({
        "Open": indexed["Open"].resample("W-FRI").first(),
        "High": indexed["High"].resample("W-FRI").max(),
        "Low": indexed["Low"].resample("W-FRI").min(),
        "Close": indexed["Close"].resample("W-FRI").last(),
        "Volume": indexed["Volume"].resample("W-FRI").sum(min_count=1),
    }).dropna(subset=["Open", "High", "Low", "Close"])
    now = datetime.now(ZoneInfo("Asia/Kolkata"))
    today = now.date()
    if today.weekday() != 4 or now.time() < time(16, 0):
        current_friday = today + pd.Timedelta(days=(4 - today.weekday()) % 7)
        weekly = weekly[weekly.index.date < current_friday]
    return weekly.reset_index()


def _latest_signal(close: pd.Series, timeframe: str, stage_length: int):
    """Return a fresh STC turn only when enough candles separate opposite turns."""
    close = pd.to_numeric(close, errors="coerce").dropna()
    min_rows = max(stage_length + 25, STC_LENGTH + 5)
    if len(close) < min_rows:
        return None

    stages = _stage(close, stage_length)
    stc = _stc(close)
    valid = pd.DataFrame({"Close": close, "Stage": stages, "STC": stc}).dropna()
    if len(valid) < 3:
        return None

    values = valid["STC"].to_numpy(dtype=float)
    colours = np.full(len(values), "Flat", dtype=object)
    for i in range(1, len(values)):
        if values[i] > values[i - 1]:
            colours[i] = "Green"
        elif values[i] < values[i - 1]:
            colours[i] = "Red"

    # Count candles between accepted opposite STC turns. A rejected turn
    # does not reset the last accepted turn, allowing a later turn to qualify.
    min_gap = DAILY_MIN_SIGNAL_GAP if timeframe == "Daily" else WEEKLY_MIN_SIGNAL_GAP
    last_accepted_index = None
    last_accepted_signal = None
    for i in range(2, len(colours)):
        previous_colour, current_colour = colours[i - 1], colours[i]
        raw_signal = (
            "BUY" if previous_colour == "Red" and current_colour == "Green" else
            "SELL" if previous_colour == "Green" and current_colour == "Red" else
            None
        )
        if raw_signal is None:
            continue
        # Signals must alternate. A same-direction turn cannot reset the
        # spacing clock; only the opposite turn after enough intervening
        # candles may become the next accepted signal.
        if last_accepted_signal is None:
            last_accepted_index = i
            last_accepted_signal = raw_signal
        elif raw_signal != last_accepted_signal and (i - last_accepted_index - 1) > min_gap:
            last_accepted_index = i
            last_accepted_signal = raw_signal

    # Only display a signal generated on the latest completed candle.
    latest_signal = last_accepted_signal if last_accepted_index == len(valid) - 1 else None
    stage = str(valid["Stage"].iloc[-1])
    if latest_signal == "BUY" and stage not in {"Stage 1", "Stage 2"}:
        latest_signal = None
    if latest_signal == "SELL" and stage != "Stage 4":
        latest_signal = None

    prior = float(valid["STC"].iloc[-2])
    current = float(valid["STC"].iloc[-1])
    previous_colour, current_colour = colours[-2], colours[-1]
    raw_buy_turn = previous_colour == "Red" and current_colour == "Green"
    raw_sell_turn = previous_colour == "Green" and current_colour == "Red"
    gap_pass = latest_signal is not None
    turn = (
        "Red → Green" if raw_buy_turn else
        "Green → Red" if raw_sell_turn else
        "No fresh colour change"
    )
    return {
        "Signal": latest_signal or "WAIT",
        "STC Warning": "—",
        "Position State": "FLAT",
        "Stage": stage,
        "Previous Stage": str(valid["Stage"].iloc[-2]),
        "Previous STC": round(prior, 2),
        "STC": round(current, 2),
        "STC Direction": current_colour,
        "STC Turn": turn,
        "Signal Gap": min_gap,
        "Close": round(float(valid["Close"].iloc[-1]), 2),
        "Signal Date": pd.Timestamp(valid.index[-1]).strftime("%d %b %Y"),
    }

def _build_timeframe_rows(master: pd.DataFrame, prices: pd.DataFrame, timeframe: str):
    """Calculate only the latest completed-candle STC turn and Weinstein stage."""
    histories = {
        ticker: group.sort_values("Date")
        for ticker, group in prices.groupby("Ticker", sort=False)
    }
    rows = []
    for item in master.itertuples(index=False):
        history = histories.get(item.Yahoo_Symbol)
        if history is None or history.empty:
            continue
        daily = _completed_daily(history)
        if timeframe == "Daily":
            close = daily.set_index("Date")["Close"] if not daily.empty else pd.Series(dtype=float)
            ma_length = 150
        else:
            weekly = _completed_weekly(daily)
            close = weekly.set_index("Date")["Close"] if not weekly.empty else pd.Series(dtype=float)
            ma_length = 30
        result = _latest_signal(close, timeframe, ma_length)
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
    """Keep only fresh STC turns that match stage and both rotation zones."""
    if frame.empty:
        return frame
    sector_zones = st.session_state.get("master_sector_rotation_zones", {})
    micro_zones = st.session_state.get("master_microsector_rotation_zones", {})
    out = frame.copy()
    out["Sector Zone"] = out["Sector"].map(sector_zones).fillna("Unclassified")
    out["Microsector Zone"] = out["Microsector"].map(micro_zones).fillna("Unclassified")
    buy = (
        out["Signal"].eq("BUY")
        & out["Stage"].isin(["Stage 1", "Stage 2"])
        & out["Sector Zone"].isin(BUY_ZONES)
        & out["Microsector Zone"].isin(BUY_ZONES)
    )
    sell = (
        out["Signal"].eq("SELL")
        & out["Stage"].eq("Stage 4")
        & out["Sector Zone"].isin(SELL_ZONES)
        & out["Microsector Zone"].isin(SELL_ZONES)
    )
    return out.loc[buy | sell].copy()


def render_weinstein_shk_rotation(master: pd.DataFrame | None = None):
    st.title("Weinstein + STC Signals")
    st.caption(
        "BUY: fresh STC Red → Green + Stage 1/2 + sector AND microsector Leading/Improving. "
        "SELL: fresh STC Green → Red + Stage 4 + sector AND microsector Weakening/Lagging."
    )

    if master is None or master.empty:
        try:
            _, _, master = load_canonical_microsectors()
        except Exception as exc:
            st.error(f"Canonical F&O master unavailable: {type(exc).__name__}: {exc}")
            return
    if len(master) != 221 or master["Symbol"].nunique() != 221:
        st.error("Expected exactly 221 unique canonical F&O stocks.")
        return

    if st.button("Scan / refresh", type="primary", key="shk_scan_refresh"):
        _download_price_batch.clear()
        st.session_state.pop("shk_rotation_results", None)

    if "shk_rotation_results" not in st.session_state:
        with st.spinner("Loading prices and calculating Daily / Weekly signals…"):
            tickers = tuple(master["Yahoo_Symbol"].astype(str).tolist())
            progress = st.progress(0.0, text="Downloading price history…")
            try:
                prices, missing, errors = _download_prices(tickers, progress.progress)
            finally:
                progress.empty()
            if prices.empty:
                st.error("Price history unavailable. Please refresh and try again.")
                return
            if errors or missing:
                st.warning(
                    f"Partial source coverage: {len(missing)} stocks missing; "
                    f"{len(errors)} download batch errors. Missing stocks are excluded."
                )
            try:
                ready, error = ensure_canonical_rotation_context(
                    {
                        name: (str(group["Sector"].iloc[0]), group["Yahoo_Symbol"].tolist())
                        for name, group in master.groupby("Microsector", sort=True)
                    }
                )
                if not ready:
                    st.error(f"Rotation data unavailable: {error}")
                    return
            except Exception as exc:
                st.error(f"Rotation data unavailable: {type(exc).__name__}: {exc}")
                return

            daily = _apply_group_filters(_build_timeframe_rows(master, prices, "Daily"))
            weekly = _apply_group_filters(_build_timeframe_rows(master, prices, "Weekly"))
            st.session_state["shk_rotation_results"] = {
                "Daily": daily,
                "Weekly": weekly,
                "asof": datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%d %b %Y %H:%M IST"),
            }

    results = st.session_state.get("shk_rotation_results", {})
    st.caption(f"Last scan: {results.get('asof', '—')} · Source: Yahoo Finance")
    daily, weekly = results.get("Daily", pd.DataFrame()), results.get("Weekly", pd.DataFrame())

    def show_table(frame: pd.DataFrame, timeframe: str):
        st.subheader(timeframe)
        if frame.empty:
            st.info("No qualifying stocks.")
            return
        columns = [
            "Signal", "Symbol", "Company", "Stage", "Sector Zone",
            "Microsector Zone", "STC", "Close", "Signal Date",
        ]
        display = frame[[column for column in columns if column in frame.columns]].copy()
        display = display.sort_values(["Signal", "Symbol"])
        def colour(value):
            value = str(value)
            if value in {"BUY", "Leading", "Improving"}:
                return "background-color: #14532d; color: #dcfce7"
            if value in {"SELL", "Weakening", "Lagging"}:
                return "background-color: #7f1d1d; color: #fee2e2"
            return ""
        st.dataframe(display.style.map(colour), use_container_width=True, hide_index=True)

    show_table(daily, "Daily")
    show_table(weekly, "Weekly")
