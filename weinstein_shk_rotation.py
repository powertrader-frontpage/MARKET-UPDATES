"""Weinstein + STC rotation signals for the canonical 221-stock F&O universe.

Signals are calculated independently on completed daily and weekly candles.
Daily Weinstein uses a 150-session proxy for the classic 30-week average;
weekly Weinstein uses the classic 30-week average directly.
"""
from __future__ import annotations

from datetime import datetime, time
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
def _download_price_batch(batch: tuple[str, ...]) -> pd.DataFrame:
    """Download and normalize one cached batch; retry transient Yahoo failures."""
    raw = None
    last_error = None
    for attempt in range(2):
        try:
            raw = yf.download(
                list(batch), period="3y", interval="1d", group_by="ticker",
                auto_adjust=True, actions=False, progress=False, threads=False,
                timeout=20,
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
    """Download 60-symbol batches with progress and explicit missing-symbol diagnostics."""
    frames = []
    errors = []
    found = set()
    batch_size = 60
    batches = [tickers[i:i + batch_size] for i in range(0, len(tickers), batch_size)]
    for index, batch in enumerate(batches, start=1):
        try:
            part = _download_price_batch(tuple(batch))
            if not part.empty:
                frames.append(part)
                found.update(part["Ticker"].dropna().astype(str).unique())
        except Exception as exc:
            errors.append(f"Batch {index}/{len(batches)}: {type(exc).__name__}: {exc}")
        if progress is not None:
            progress(index / len(batches), f"Downloaded batch {index}/{len(batches)} · {len(found)}/{len(tickers)} stocks received")
    missing = sorted(set(tickers) - found)
    if not frames:
        return pd.DataFrame(columns=["Date", "Ticker", "Open", "High", "Low", "Close", "Volume"]), missing, errors
    prices = pd.concat(frames, ignore_index=True).drop_duplicates(
        ["Date", "Ticker"], keep="last"
    )
    return prices, missing, errors

def _stc(close: pd.Series) -> pd.Series:
    """Port the user's [SHK] Pine v5 STC recursion, including zero-range carry-forward."""
    close = pd.to_numeric(close, errors="coerce").astype(float)
    macd = close.ewm(span=STC_FAST, adjust=False).mean() - close.ewm(
        span=STC_SLOW, adjust=False
    ).mean()
    lowest = macd.rolling(STC_LENGTH, min_periods=STC_LENGTH).min()
    highest = macd.rolling(STC_LENGTH, min_periods=STC_LENGTH).max()
    macd_range = highest - lowest

    # Pine's CCCCC and DDD are persistent recursive variables. Preserve the
    # prior value when the first stochastic range is zero or not yet available.
    first_smooth_values = []
    previous_first = 0.0
    previous_first_smooth = None
    for i in range(len(close)):
        lo, width = lowest.iloc[i], macd_range.iloc[i]
        if pd.notna(lo) and pd.notna(width) and width > 0:
            first_value = (float(macd.iloc[i]) - float(lo)) / float(width) * 100.0
        else:
            first_value = previous_first
        previous_first = first_value

        if previous_first_smooth is None:
            first_smooth = first_value
        else:
            first_smooth = previous_first_smooth + STC_ALPHA * (first_value - previous_first_smooth)
        previous_first_smooth = first_smooth
        first_smooth_values.append(first_smooth)

    # Pine's DDDDDD / EEEEE second stochastic and recursive smoothing.
    first_smooth_series = pd.Series(first_smooth_values, index=close.index, dtype=float)
    second_low = first_smooth_series.rolling(STC_LENGTH, min_periods=STC_LENGTH).min()
    second_high = first_smooth_series.rolling(STC_LENGTH, min_periods=STC_LENGTH).max()
    second_range = second_high - second_low
    second_values = []
    final_values = []
    previous_second = 0.0
    previous_final = None
    for i in range(len(close)):
        lo, width = second_low.iloc[i], second_range.iloc[i]
        if pd.notna(lo) and pd.notna(width) and width > 0:
            second_value = (first_smooth_values[i] - float(lo)) / float(width) * 100.0
        else:
            second_value = previous_second
        previous_second = second_value
        second_values.append(second_value)

        if previous_final is None:
            final_value = second_value
        else:
            final_value = previous_final + STC_ALPHA * (second_value - previous_final)
        previous_final = final_value
        final_values.append(final_value)

    return pd.Series(final_values, index=close.index, dtype=float).clip(0, 100)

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


def _base_progress(weekly: pd.DataFrame, minimum_advance_pct: float = 10.0):
    """Port the canonical scanner's Weinstein base-count rules over completed weeks."""
    if weekly.empty:
        return {"Base Count": 0, "Base Breakout": False, "Base Advance %": np.nan,
                "Base Duration (weeks)": 0, "Base Eligible": False}
    count = 0
    stage2_low = base_low = base_high = last_breakout = np.nan
    base_start = None
    last_breakout_event = False
    last_advance = np.nan
    last_duration = 0
    stage = _stage(weekly["Close"], 30)
    for i, row in weekly.iterrows():
        c, h, l = float(row["Close"]), float(row["High"]), float(row["Low"])
        if stage.iloc[i] != "Stage 2":
            count = 0
            stage2_low = base_low = base_high = last_breakout = np.nan
            base_start = None
            last_breakout_event = False
            continue
        if count == 0:
            count = 1
            stage2_low = base_low = l
            base_high = last_breakout = h
            base_start = i
            last_breakout_event = False
            continue
        if l < stage2_low:
            count = 1
            stage2_low = base_low = l
            base_high = last_breakout = h
            base_start = i
            last_breakout_event = False
            continue
        previous_base_high = base_high
        base_low = min(base_low, l)
        base_high = max(base_high, h)
        duration = i - base_start
        advance = ((c / last_breakout) - 1) * 100 if last_breakout > 0 else np.nan
        duration_ok = duration >= 4
        advance_ok = pd.notna(advance) and advance >= minimum_advance_pct
        # First breakout is exempt from the advance test; subsequent breakouts
        # must clear the user-selected percentage from the prior breakout.
        first_breakout = count == 1
        breakout = c > previous_base_high and duration_ok and (first_breakout or advance_ok)
        last_breakout_event = bool(breakout)
        last_advance = advance
        last_duration = duration
        if breakout:
            count += 1
            base_low, base_high = l, h
            last_breakout = c
            base_start = i
    return {
        "Base Count": int(count),
        "Base Breakout": bool(last_breakout_event),
        "Base Advance %": round(float(last_advance), 2) if pd.notna(last_advance) else np.nan,
        "Base Duration (weeks)": int(last_duration),
        "Base Eligible": bool(count >= 2),
    }


def _latest_signal(close: pd.Series, timeframe: str, stage_length: int):
    close = pd.to_numeric(close, errors="coerce").dropna()
    min_rows = max(stage_length + 25, STC_LENGTH * 3 + STC_SLOW)
    if len(close) < min_rows:
        return None
    stages = _stage(close, stage_length)
    stc = _stc(close)
    valid = pd.DataFrame({"Close": close, "Stage": stages, "STC": stc}).dropna()
    if len(valid) < 3:
        return None

    position = None
    last_exit = None
    latest_event = "WAIT"
    latest_warning = ""
    for i in range(2, len(valid)):
        previous = valid.iloc[i - 1]
        current = valid.iloc[i]
        prior_stc = valid["STC"].iloc[i - 2]
        current_stc = float(current["STC"])
        previous_stc = float(previous["STC"])
        green = current_stc > previous_stc
        red = current_stc < previous_stc
        was_green = previous_stc > float(prior_stc)
        was_red = previous_stc < float(prior_stc)
        buy_turn = green and not was_green
        sell_turn = red and not was_red
        stage_now, stage_before = str(current["Stage"]), str(previous["Stage"])
        event = "WAIT"

        if position == "LONG":
            if stage_now != "Stage 2" and stage_before == "Stage 2":
                event, position, last_exit = "EXIT BUY", None, "EXIT BUY"
            elif red:
                latest_warning = "Exit Buy Warning"
        elif position == "SHORT":
            if stage_now != "Stage 4" and stage_before == "Stage 4":
                event, position, last_exit = "EXIT SELL", None, "EXIT SELL"
            elif green:
                latest_warning = "Exit Sell Warning"
        else:
            if stage_now == "Stage 2" and buy_turn:
                event = "RE-BUY" if last_exit == "EXIT BUY" else "BUY"
                position, latest_warning = "LONG", ""
            elif stage_now == "Stage 4" and sell_turn:
                event = "RE-SELL" if last_exit == "EXIT SELL" else "SELL"
                position, latest_warning = "SHORT", ""
        if event != "WAIT":
            latest_event = event
        elif i == len(valid) - 1:
            latest_event = "WAIT"

    previous, current = valid.iloc[-2], valid.iloc[-1]
    direction = (
        "Green" if current["STC"] > previous["STC"]
        else "Red" if current["STC"] < previous["STC"] else "Flat"
    )
    # A warning is only shown while a position remains open and STC has
    # reversed against it before Weinstein confirms the exit.
    if position == "LONG" and direction == "Red":
        latest_warning = "Exit Buy Warning"
    elif position == "SHORT" and direction == "Green":
        latest_warning = "Exit Sell Warning"
    else:
        latest_warning = ""
    prior_stc_latest = float(valid["STC"].iloc[-3]) if len(valid) >= 3 else np.nan
    latest_previous_stc = float(previous["STC"])
    latest_current_stc = float(current["STC"])
    was_green_latest = pd.notna(prior_stc_latest) and latest_previous_stc > prior_stc_latest
    was_red_latest = pd.notna(prior_stc_latest) and latest_previous_stc < prior_stc_latest
    latest_buy_turn = direction == "Green" and not was_green_latest
    latest_sell_turn = direction == "Red" and not was_red_latest
    stc_turn = (
        "Red → Green" if latest_buy_turn else
        "Green → Red" if latest_sell_turn else
        "No fresh colour change"
    )
    return {
        "Signal": latest_event,
        "STC Warning": latest_warning or "—",
        "Position State": "LONG" if position == "LONG" else "SHORT" if position == "SHORT" else "FLAT",
        "Stage": str(current["Stage"]),
        "Previous Stage": str(previous["Stage"]),
        "Previous STC": round(latest_previous_stc, 2),
        "STC": round(latest_current_stc, 2),
        "STC Direction": direction,
        "STC Turn": stc_turn,
        "Close": round(float(current["Close"]), 2),
        "Signal Date": pd.Timestamp(valid.index[-1]).strftime("%d %b %Y"),
    }


def _build_timeframe_rows(master: pd.DataFrame, prices: pd.DataFrame, timeframe: str, minimum_advance_pct: float = 10.0):
    rows = []
    for item in master.itertuples(index=False):
        history = prices.loc[prices["Ticker"].eq(item.Yahoo_Symbol)].sort_values("Date")
        if history.empty:
            continue
        daily = _completed_daily(history)
        if timeframe == "Daily":
            data = daily.set_index("Date")["Close"] if not daily.empty else pd.Series(dtype=float)
            length = 150
            weekly_bars = _weekly_ohlc(daily)
        else:
            weekly = _completed_weekly(daily)
            data = weekly.set_index("Date")["Close"] if not weekly.empty else pd.Series(dtype=float)
            weekly_bars = _weekly_ohlc(daily)
            length = 30
        result = _latest_signal(data, timeframe, length)
        if result:
            base = _base_progress(weekly_bars, minimum_advance_pct)
            rows.append({
                "Symbol": item.Symbol,
                "Company": item.Company,
                "Sector": item.Sector,
                "Microsector": item.Microsector,
                **base,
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
    out["Raw Signal"] = out["Signal"].astype(str)
    base_ok = out["Base Eligible"].fillna(False).astype(bool)
    blocked_buy_group = out["Signal"].isin(["BUY", "RE-BUY"]) & ~buy_ok
    blocked_sell_group = out["Signal"].isin(["SELL", "RE-SELL"]) & ~sell_ok
    blocked_buy_base = out["Signal"].isin(["BUY", "RE-BUY"]) & buy_ok & ~base_ok
    out.loc[blocked_buy_group | blocked_sell_group, "Signal"] = "WAIT · GROUP FILTER"
    out.loc[blocked_buy_base, "Signal"] = "WAIT · BASE FILTER"

    # _latest_signal replays the STC engine before sector/base filters are known.
    # If today's entry event is rejected by a filter, do not leave a phantom
    # LONG/SHORT position behind. Existing positions with Signal == WAIT remain
    # untouched and continue to use stage invalidation for confirmed exits.
    blocked_entry = blocked_buy_group | blocked_sell_group | blocked_buy_base
    out.loc[blocked_entry, "Position State"] = "FLAT"

    diagnostics = []
    for _, row in out.iterrows():
        stage = str(row.get("Stage", "Unclassified"))
        group_filter = str(row.get("Group Filter", "WAIT"))
        position = str(row.get("Position State", "FLAT"))
        turn = str(row.get("STC Turn", "No fresh colour change"))
        base_eligible = bool(row.get("Base Eligible", False))
        sector_zone = str(row.get("Sector Zone", "Unclassified"))
        micro_zone = str(row.get("Microsector Zone", "Unclassified"))
        final_signal = str(row.get("Signal", "WAIT"))

        if final_signal in {"BUY", "RE-BUY", "SELL", "RE-SELL", "EXIT BUY", "EXIT SELL"}:
            reason = f"Signal confirmed: {final_signal}"
        elif position == "LONG":
            reason = "Existing LONG position; STC reversal is an early warning, exit waits for Stage 2 invalidation"
        elif position == "SHORT":
            reason = "Existing SHORT position; STC reversal is an early warning, exit waits for Stage 4 invalidation"
        elif stage == "Stage 2":
            if group_filter != "BUY eligible":
                reason = f"BUY blocked by group filter: sector {sector_zone}, microsector {micro_zone}"
            elif not base_eligible:
                reason = "BUY blocked: Stage 2 base is not yet eligible (minimum duration / breakout count conditions not met)"
            elif turn != "Red → Green":
                reason = f"Waiting for fresh STC Red → Green turn; latest STC turn: {turn}"
            else:
                reason = "Stage 2, group and base pass; no new position event was recorded"
        elif stage == "Stage 4":
            if group_filter != "SELL eligible":
                reason = f"SELL blocked by group filter: sector {sector_zone}, microsector {micro_zone}"
            elif turn != "Green → Red":
                reason = f"Waiting for fresh STC Green → Red turn; latest STC turn: {turn}"
            else:
                reason = "Stage 4 and group pass; no new position event was recorded"
        else:
            reason = f"Weinstein {stage} is not an entry stage; BUY requires Stage 2 and SELL requires Stage 4"
        diagnostics.append(reason)
    out["Signal Diagnostic"] = diagnostics
    out["Stage Gate"] = np.where(out["Stage"].eq("Stage 2"), "BUY stage", np.where(out["Stage"].eq("Stage 4"), "SELL stage", "Not eligible"))
    out["Base Gate"] = np.where(out["Stage"].eq("Stage 2"), np.where(out["Base Eligible"].fillna(False), "Pass", "Fail"), "Not required")
    out["Group Gate"] = np.where(out["Group Filter"].eq("WAIT"), "Fail", "Pass")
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
            "- **BUY:** Stage 2 + STC turns red-to-green (no 20-level restriction).\n"
            "- **SELL:** Stage 4 + STC turns green-to-red (no 80-level restriction).\n"
            "- **Exit:** Weinstein stage invalidation is the confirmed exit; STC reversal first is an early warning.\n"
            "- **BUY eligibility also requires a completed Stage 2 base breakout.**\n"
            "- **Re-buy / Re-sell:** Fresh STC colour reversal after an exit, while the same Weinstein stage remains valid.\n"
            "- **Group filter:** both sector and microsector must be Leading/Improving for BUY, or Weakening/Lagging for SELL.\n"
            "- **Base:** minimum 4 completed weeks; first breakout exempt from the advance filter; later breakouts require the selected 5–20% advance (10% default).\n"
            "- **Weinstein stage:** daily uses a 150-session proxy; weekly uses the classic 30-week average."
        )
    min_advance = st.slider("Minimum advance between bases (%)", 5, 20, 10, 1, key="shk_minimum_advance")
    st.caption(f"Base rule: minimum 4 completed weeks · first breakout exempt · subsequent advance ≥ {min_advance}%")
    if st.button("Scan / refresh 221 F&O stocks", type="primary", key="shk_scan_refresh"):
        _download_prices.clear()
        st.session_state.pop("shk_rotation_results", None)

    if ("shk_rotation_results" not in st.session_state
            or st.session_state.get("shk_minimum_advance_used") != min_advance):
        with st.spinner("Downloading daily history and calculating independent Daily / Weekly signals…"):
            tickers = tuple(master["Yahoo_Symbol"].astype(str).tolist())
            progress_bar = st.progress(0.0, text="Connecting to Yahoo Finance…")
            try:
                prices, missing_tickers, download_errors = _download_prices(tickers, progress_bar.progress)
            finally:
                progress_bar.empty()
            if download_errors:
                with st.expander("Download diagnostics", expanded=True):
                    for message in download_errors:
                        st.warning(message)
            if missing_tickers:
                st.warning(
                    f"Partial price-history coverage: {len(missing_tickers)} of {len(tickers)} stocks "
                    "did not return usable history. These symbols will remain missing; no substitute values are used."
                )
                st.caption("Missing Yahoo symbols: " + ", ".join(missing_tickers))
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
            daily_rows = _apply_group_filters(_build_timeframe_rows(master, prices, "Daily", min_advance))
            weekly_rows = _apply_group_filters(_build_timeframe_rows(master, prices, "Weekly", min_advance))
            st.session_state["shk_minimum_advance_used"] = min_advance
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
            eligible_frame = frame[frame["Group Filter"].isin(["BUY eligible", "SELL eligible"])].copy()

            # PE-selling comparison: preserve the strict two-timeframe rule and
            # add a separate Daily-Stage-2-only view that removes ONLY the
            # Weekly Stage 2 requirement. All other BUY gates remain identical.
            if label == "Daily":
                weekly_stage = weekly[["Symbol", "Stage"]].drop_duplicates("Symbol").rename(
                    columns={"Stage": "Weekly Stage"}
                ) if not weekly.empty else pd.DataFrame(columns=["Symbol", "Weekly Stage"])
                pe_candidates = frame[
                    frame["Signal"].isin(["BUY", "RE-BUY"])
                    & frame["Stage"].eq("Stage 2")
                    & frame["Group Filter"].eq("BUY eligible")
                    & frame["Base Eligible"].fillna(False).astype(bool)
                ].merge(weekly_stage, on="Symbol", how="left")
                strict_pe = pe_candidates[pe_candidates["Weekly Stage"].eq("Stage 2")].copy()
                daily_only_pe = pe_candidates.copy()
                st.subheader("PE-Selling Candidate Comparison")
                st.caption(
                    "Both views require Daily Stage 2, a fresh Daily BUY / RE-BUY, "
                    "Leading/Improving sector AND microsector, and a passed base. "
                    "The right-hand view removes only the Weekly Stage 2 filter."
                )
                strict_col, relaxed_col = st.columns(2)
                candidate_cols = [
                    "Symbol", "Signal", "Stage", "Weekly Stage", "Sector Zone",
                    "Microsector Zone", "Base Gate", "STC Turn", "Close"
                ]
                with strict_col:
                    st.markdown("**Strict: Daily + Weekly Stage 2**")
                    st.metric("Candidates", len(strict_pe))
                    st.dataframe(
                        strict_pe[[c for c in candidate_cols if c in strict_pe.columns]],
                        use_container_width=True, hide_index=True
                    )
                with relaxed_col:
                    st.markdown("**Additional: Daily Stage 2 only**")
                    st.metric("Candidates", len(daily_only_pe))
                    st.dataframe(
                        daily_only_pe[[c for c in candidate_cols if c in daily_only_pe.columns]],
                        use_container_width=True, hide_index=True
                    )
                excluded_weekly = daily_only_pe[~daily_only_pe["Weekly Stage"].eq("Stage 2")]
                st.caption(
                    f"Additional candidates admitted by removing the weekly filter: {len(excluded_weekly)}. "
                    "This is a broader watchlist, not the same confirmation strength as the strict list."
                )

                # CE-selling comparison: retain the strict Daily + Weekly Stage 4
                # rule alongside a separate Daily-Stage-4-only view. Group and
                # fresh STC sell-turn requirements remain unchanged.
                ce_candidates = frame[
                    frame["Signal"].isin(["SELL", "RE-SELL"])
                    & frame["Stage"].eq("Stage 4")
                    & frame["Group Filter"].eq("SELL eligible")
                ].merge(weekly_stage, on="Symbol", how="left")
                strict_ce = ce_candidates[ce_candidates["Weekly Stage"].eq("Stage 4")].copy()
                daily_only_ce = ce_candidates.copy()
                st.subheader("CE-Selling Candidate Comparison")
                st.caption(
                    "Both views require Daily Stage 4, a fresh Daily SELL / RE-SELL, "
                    "and Weakening/Lagging sector AND microsector. "
                    "The right-hand view removes only the Weekly Stage 4 filter."
                )
                strict_sell_col, relaxed_sell_col = st.columns(2)
                sell_candidate_cols = [
                    "Symbol", "Signal", "Stage", "Weekly Stage", "Sector Zone",
                    "Microsector Zone", "STC Turn", "Close"
                ]
                with strict_sell_col:
                    st.markdown("**Strict: Daily + Weekly Stage 4**")
                    st.metric("Candidates", len(strict_ce))
                    st.dataframe(
                        strict_ce[[c for c in sell_candidate_cols if c in strict_ce.columns]],
                        use_container_width=True, hide_index=True
                    )
                with relaxed_sell_col:
                    st.markdown("**Additional: Daily Stage 4 only**")
                    st.metric("Candidates", len(daily_only_ce))
                    st.dataframe(
                        daily_only_ce[[c for c in sell_candidate_cols if c in daily_only_ce.columns]],
                        use_container_width=True, hide_index=True
                    )
                excluded_weekly_sell = daily_only_ce[~daily_only_ce["Weekly Stage"].eq("Stage 4")]
                st.caption(
                    f"Additional candidates admitted by removing the weekly Stage 4 filter: "
                    f"{len(excluded_weekly_sell)}. This is a broader watchlist, not the same "
                    "confirmation strength as the strict list."
                )

            # Put the user's immediate decision first; retain full diagnostics below.
            entry_exit = {"BUY", "RE-BUY", "SELL", "RE-SELL", "EXIT BUY", "EXIT SELL"}
            def _action_label(row):
                signal = str(row.get("Signal", "WAIT"))
                position = str(row.get("Position State", "FLAT"))
                warning = str(row.get("STC Warning", ""))
                if signal in entry_exit:
                    return signal
                if position == "LONG":
                    return "EXIT BUY WARNING" if warning == "Exit Buy Warning" else "HOLD LONG"
                if position == "SHORT":
                    return "EXIT SELL WARNING" if warning == "Exit Sell Warning" else "HOLD SHORT"
                return "WAIT"

            eligible_frame["ACTION NOW"] = eligible_frame.apply(_action_label, axis=1)
            action_order = ["BUY", "RE-BUY", "SELL", "RE-SELL", "EXIT BUY", "EXIT SELL"]
            action_counts = eligible_frame["ACTION NOW"].value_counts()
            st.subheader("Action Board")
            metric_cols = st.columns(6)
            for col, name in zip(metric_cols, action_order):
                col.metric(name, int(action_counts.get(name, 0)))
            warning_count = int(eligible_frame["ACTION NOW"].isin(["EXIT BUY WARNING", "EXIT SELL WARNING"]).sum())
            hold_count = int(eligible_frame["ACTION NOW"].isin(["HOLD LONG", "HOLD SHORT"]).sum())
            wait_count = int(eligible_frame["ACTION NOW"].eq("WAIT").sum())
            st.caption(
                f"Warnings: {warning_count} · Existing positions to hold: {hold_count} · "
                f"No-trade WAIT: {wait_count} · Group-eligible universe: {len(eligible_frame)} stocks"
            )

            actionable = eligible_frame[eligible_frame["ACTION NOW"].isin(action_order)].copy()
            if actionable.empty:
                st.info("NO NEW ENTRY OR CONFIRMED EXIT on this timeframe. Check the position and watch sections below.")
            else:
                st.markdown("**Take action / confirmed exit**")
                action_view = actionable[[
                    "ACTION NOW", "Symbol", "Company", "Stage", "Sector Zone",
                    "Microsector Zone", "STC", "Close", "Signal Date"
                ]].copy()
                st.dataframe(action_view, use_container_width=True, hide_index=True)

            warnings = eligible_frame[eligible_frame["ACTION NOW"].isin(["EXIT BUY WARNING", "EXIT SELL WARNING"])].copy()
            if not warnings.empty:
                st.markdown("**Early exit warnings — not confirmed exits**")
                st.dataframe(warnings[[
                    "ACTION NOW", "Symbol", "Position State", "Stage", "STC Warning",
                    "Sector Zone", "Microsector Zone", "Close"
                ]], use_container_width=True, hide_index=True)

            with st.expander("Existing positions and WAIT watchlist", expanded=False):
                managed = eligible_frame[eligible_frame["ACTION NOW"].isin(["HOLD LONG", "HOLD SHORT"])].copy()
                if not managed.empty:
                    st.markdown("**Hold / manage existing positions**")
                    st.dataframe(managed[[
                        "ACTION NOW", "Symbol", "Position State", "Stage", "STC",
                        "Sector Zone", "Microsector Zone", "Close"
                    ]], use_container_width=True, hide_index=True)
                waiting = eligible_frame[eligible_frame["ACTION NOW"].eq("WAIT")].copy()
                st.markdown(f"**WAIT — {len(waiting)} stocks; no trade now**")
                if not waiting.empty:
                    st.dataframe(waiting[[
                        "Symbol", "Stage", "Signal Diagnostic", "Base Gate",
                        "STC Turn", "Sector Zone", "Microsector Zone", "Close"
                    ]], use_container_width=True, hide_index=True)

            with st.expander("Full diagnostics and CSV export", expanded=False):
                signal_filter = st.multiselect(
                    f"Filter {label.lower()} actions",
                    sorted(eligible_frame["ACTION NOW"].dropna().unique().tolist()),
                    default=sorted(eligible_frame["ACTION NOW"].dropna().unique().tolist()),
                    key=f"shk_signal_filter_{label.lower()}",
                )
                view = eligible_frame[eligible_frame["ACTION NOW"].isin(signal_filter)].copy()
                preferred_columns = [
                    "ACTION NOW", "Symbol", "Company", "Signal", "Signal Diagnostic",
                    "Stage", "Stage Gate", "Group Filter", "Sector Zone", "Microsector Zone",
                    "Base Count", "Base Breakout", "Base Eligible", "Base Gate",
                    "Previous STC", "STC", "STC Direction", "STC Turn", "STC Warning",
                    "Position State", "Close", "Signal Date",
                ]
                view = view[[column for column in preferred_columns if column in view.columns]]
                st.dataframe(view, use_container_width=True, hide_index=True)
                st.download_button(
                    f"Download {label.lower()} diagnostics CSV",
                    view.to_csv(index=False).encode("utf-8"),
                    f"weinstein_shk_{label.lower()}_eligible_diagnostics.csv",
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
