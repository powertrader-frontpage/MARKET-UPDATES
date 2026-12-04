"""Daily and weekly CM Ultimate MACD Smart Re-entry intelligence.

Signals are evaluated from the latest complete 5-minute bar ending at or before
15:00 Asia/Kolkata. Daily snapshots are captured each trading day; weekly
snapshots are captured on Fridays. The canonical F&O master is the only universe.
"""
from __future__ import annotations

import base64
import json
from datetime import datetime, time, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf

IST = ZoneInfo("Asia/Kolkata")
REPO = "powertrader-frontpage/MARKET-UPDATES"
BRANCH = "phase1-canonical-microsector-preview"
SNAPSHOT_ROOT = "data/macd_signal_snapshots"
SIGNAL_ORDER = ["BUY", "EXIT BUY", "RE-BUY", "SELL", "EXIT SELL", "RE-SELL"]
HISTOGRAM_COLORS = {
    "AQUA": "#06b6d4",
    "BLUE": "#2563eb",
    "RED": "#ef4444",
    "MAROON": "#881337",
    "YELLOW": "#eab308",
}
BATCH_SIZE = 55


@st.cache_data(ttl=120, show_spinner=False)
def _download_batch(tickers: tuple[str, ...], period: str, interval: str) -> pd.DataFrame:
    """Fetch one bounded Yahoo batch; cache briefly to avoid repeated requests."""
    if not tickers:
        return pd.DataFrame()
    return yf.download(
        list(tickers),
        period=period,
        interval=interval,
        auto_adjust=False,
        group_by="ticker",
        threads=False,
        progress=False,
        actions=False,
        timeout=25,
    )


def _ticker_frame(raw: pd.DataFrame, ticker: str, batch_size: int) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame()
    if not isinstance(raw.columns, pd.MultiIndex):
        return raw.copy() if batch_size == 1 else pd.DataFrame()
    for level in (0, 1):
        try:
            if ticker in raw.columns.get_level_values(level):
                part = raw.xs(ticker, axis=1, level=level, drop_level=True).copy()
                if isinstance(part.columns, pd.MultiIndex):
                    part.columns = part.columns.get_level_values(-1)
                return part
        except Exception:
            continue
    return pd.DataFrame()


def _normalise_daily(raw: pd.DataFrame) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame(columns=["Date", "Open", "High", "Low", "Close", "Volume"])
    frame = raw.reset_index()
    date_col = next((c for c in ("Date", "Datetime") if c in frame.columns), None)
    if date_col is None or "Close" not in frame.columns:
        return pd.DataFrame(columns=["Date", "Open", "High", "Low", "Close", "Volume"])
    stamp = pd.to_datetime(frame[date_col], errors="coerce")
    if getattr(stamp.dt, "tz", None) is not None:
        stamp = stamp.dt.tz_convert(IST).dt.tz_localize(None)
    frame["Date"] = stamp.dt.normalize()
    for col in ("Open", "High", "Low", "Close", "Volume"):
        if col not in frame.columns:
            frame[col] = np.nan
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame.dropna(subset=["Date", "Close"]).sort_values("Date").drop_duplicates("Date", keep="last")[
        ["Date", "Open", "High", "Low", "Close", "Volume"]
    ].reset_index(drop=True)


def _normalise_intraday(raw: pd.DataFrame) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame(columns=["Date", "Open", "High", "Low", "Close", "Volume"])
    frame = raw.reset_index()
    date_col = next((c for c in ("Datetime", "Date") if c in frame.columns), None)
    if date_col is None or "Close" not in frame.columns:
        return pd.DataFrame(columns=["Date", "Open", "High", "Low", "Close", "Volume"])
    stamp = pd.to_datetime(frame[date_col], errors="coerce")
    if getattr(stamp.dt, "tz", None) is None:
        stamp = stamp.dt.tz_localize("UTC")
    frame["Date"] = stamp.dt.tz_convert(IST)
    for col in ("Open", "High", "Low", "Close", "Volume"):
        if col not in frame.columns:
            frame[col] = np.nan
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame.dropna(subset=["Date", "Close"]).sort_values("Date").drop_duplicates("Date", keep="last")[
        ["Date", "Open", "High", "Low", "Close", "Volume"]
    ].reset_index(drop=True)


def _build_partial_daily(
    daily: pd.DataFrame,
    intraday: pd.DataFrame,
    snapshot_at: datetime,
) -> tuple[pd.DataFrame, str | None, str | None]:
    """Replace today's daily row with the complete 5m bars available by 15:00 IST."""
    today = snapshot_at.astimezone(IST).date()
    cutoff = datetime.combine(today, time(15, 0), tzinfo=IST)
    if intraday is None or intraday.empty:
        return pd.DataFrame(), None, "No intraday candles returned."

    bars = intraday[
        (intraday["Date"].dt.date == today)
        & (intraday["Date"] < cutoff)
    ].copy()
    if bars.empty:
        return pd.DataFrame(), None, "No complete 5-minute candle available by 15:00 IST."

    last_bar = bars["Date"].iloc[-1]
    # Yahoo timestamps 5-minute bars by their start time; 14:55 is the last
    # complete bar that can end at 15:00.
    data_as_of = last_bar + timedelta(minutes=5)
    age_minutes = (cutoff - data_as_of).total_seconds() / 60
    if age_minutes < 0 or age_minutes > 20:
        return pd.DataFrame(), data_as_of.isoformat(), (
            f"Intraday source is stale at the 15:00 cutoff ({age_minutes:.0f} minutes)."
        )

    partial = {
        "Date": pd.Timestamp(today),
        "Open": float(bars["Open"].dropna().iloc[0]) if bars["Open"].notna().any() else np.nan,
        "High": float(bars["High"].max()) if bars["High"].notna().any() else np.nan,
        "Low": float(bars["Low"].min()) if bars["Low"].notna().any() else np.nan,
        "Close": float(bars["Close"].iloc[-1]),
        "Volume": float(bars["Volume"].fillna(0).sum()),
    }
    if not np.isfinite(partial["Close"]) or partial["Close"] <= 0:
        return pd.DataFrame(), data_as_of.isoformat(), "Invalid 15:00 snapshot close."

    base = daily.copy() if daily is not None else pd.DataFrame()
    if not base.empty:
        base = base[base["Date"] < pd.Timestamp(today)]
    base = pd.concat([base, pd.DataFrame([partial])], ignore_index=True)
    base = base.dropna(subset=["Date", "Close"]).sort_values("Date").drop_duplicates("Date", keep="last")
    return base.reset_index(drop=True), data_as_of.isoformat(), None


def _histogram_colour(hist: pd.Series, index: int) -> str:
    if index <= 0 or pd.isna(hist.iloc[index]) or pd.isna(hist.iloc[index - 1]):
        return "YELLOW"
    current, previous = float(hist.iloc[index]), float(hist.iloc[index - 1])
    if current > previous and current > 0:
        return "AQUA"
    if current < previous and current > 0:
        return "BLUE"
    if current < previous and current <= 0:
        return "RED"
    if current > previous and current <= 0:
        return "MAROON"
    return "YELLOW"


def calculate_smart_reentry(close: pd.Series, dates: pd.Series | None = None) -> dict[str, Any]:
    """Replay the supplied Pine v6 state machine without changing its entry/exit rules."""
    values = pd.to_numeric(pd.Series(close), errors="coerce").dropna().astype(float)
    if len(values) < 60:
        return {"signal": "INSUFFICIENT DATA", "position": "FLAT", "histogram": "—",
                "last_signal_date": None, "price": None, "macd": None, "signal_line": None,
                "event_today": None}

    fast = values.ewm(span=15, adjust=False, min_periods=1).mean()
    slow = values.ewm(span=27, adjust=False, min_periods=1).mean()
    macd = fast - slow
    signal_line = macd.rolling(window=11, min_periods=11).mean()
    hist = macd - signal_line

    position = 0
    allow_buy_reentry = False
    allow_sell_reentry = False
    latest_event = None
    latest_event_date = None
    event_today = None

    if dates is None:
        date_values = [None] * len(values)
    else:
        date_values = list(pd.Series(dates).iloc[-len(values):])

    for i in range(1, len(values)):
        if pd.isna(macd.iloc[i]) or pd.isna(signal_line.iloc[i]) or pd.isna(macd.iloc[i - 1]) or pd.isna(signal_line.iloc[i - 1]):
            continue
        current_hist = hist.iloc[i]
        previous_hist = hist.iloc[i - 1]
        if pd.isna(current_hist) or pd.isna(previous_hist):
            continue

        blue = current_hist < previous_hist and current_hist > 0
        maroon = current_hist > previous_hist and current_hist <= 0
        aqua = current_hist > previous_hist and current_hist > 0
        red = current_hist < previous_hist and current_hist <= 0
        bullish_cross = macd.iloc[i] > signal_line.iloc[i] and macd.iloc[i - 1] <= signal_line.iloc[i - 1]
        bearish_cross = macd.iloc[i] < signal_line.iloc[i] and macd.iloc[i - 1] >= signal_line.iloc[i - 1]
        event = None

        if position == 1 and blue:
            event = "EXIT BUY"
            position = 0
            allow_buy_reentry = True
        elif position == -1 and maroon:
            event = "EXIT SELL"
            position = 0
            allow_sell_reentry = True
        elif position == 0:
            if bullish_cross:
                event = "BUY"
                position = 1
                allow_buy_reentry = False
                allow_sell_reentry = False
            elif bearish_cross:
                event = "SELL"
                position = -1
                allow_buy_reentry = False
                allow_sell_reentry = False
            elif allow_buy_reentry and aqua and macd.iloc[i] > signal_line.iloc[i]:
                event = "RE-BUY"
                position = 1
                allow_buy_reentry = False
            elif allow_sell_reentry and red and macd.iloc[i] < signal_line.iloc[i]:
                event = "RE-SELL"
                position = -1
                allow_sell_reentry = False

        if event:
            latest_event = event
            latest_event_date = date_values[i]
            if i == len(values) - 1:
                event_today = event

    last_index = len(values) - 1
    colour = _histogram_colour(hist, last_index)
    last_date = latest_event_date
    if hasattr(last_date, "strftime"):
        last_date = last_date.strftime("%Y-%m-%d")
    return {
        "signal": latest_event or "NO SIGNAL",
        "position": "LONG" if position == 1 else "SHORT" if position == -1 else "FLAT",
        "histogram": colour,
        "last_signal_date": last_date,
        "price": float(values.iloc[-1]),
        "macd": float(macd.iloc[-1]) if pd.notna(macd.iloc[-1]) else None,
        "signal_line": float(signal_line.iloc[-1]) if pd.notna(signal_line.iloc[-1]) else None,
        "event_today": event_today,
    }


def _weekly_close_frame(daily: pd.DataFrame) -> pd.DataFrame:
    if daily is None or daily.empty:
        return pd.DataFrame(columns=["Date", "Close"])
    indexed = daily.set_index(pd.to_datetime(daily["Date"]).dt.normalize()).sort_index()
    weekly = indexed["Close"].resample("W-FRI").last().dropna()
    return pd.DataFrame({"Date": weekly.index, "Close": weekly.values})


def _fetch_universe_snapshot(
    master: pd.DataFrame,
    snapshot_at: datetime,
    sector_zones: dict[str, str] | None = None,
    microsector_zones: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, int, list[str]]:
    tickers = [str(symbol).strip().upper() + ".NS" for symbol in master["Symbol"]]
    daily_frames: dict[str, pd.DataFrame] = {}
    intraday_frames: dict[str, pd.DataFrame] = {}
    errors: list[str] = []

    for start in range(0, len(tickers), BATCH_SIZE):
        batch = tuple(tickers[start:start + BATCH_SIZE])
        try:
            daily_raw = _download_batch(batch, "2y", "1d")
            intra_raw = _download_batch(batch, "5d", "5m")
        except Exception as exc:
            errors.append(f"Batch {start // BATCH_SIZE + 1}: {type(exc).__name__}")
            continue
        for ticker in batch:
            daily_frames[ticker] = _normalise_daily(_ticker_frame(daily_raw, ticker, len(batch)))
            intraday_frames[ticker] = _normalise_intraday(_ticker_frame(intra_raw, ticker, len(batch)))

    rows = []
    valid_count = 0
    for item in master.itertuples(index=False):
        symbol = str(item.Symbol).strip().upper()
        ticker = symbol + ".NS"
        daily = daily_frames.get(ticker, pd.DataFrame())
        intraday = intraday_frames.get(ticker, pd.DataFrame())
        combined, data_as_of, data_error = _build_partial_daily(daily, intraday, snapshot_at)
        base = {
            "Symbol": symbol,
            "Company": str(item.Company),
            "Sector": str(item.Sector),
            "Microsector": str(item.Microsector),
            "Signal": "INSUFFICIENT DATA",
            "Model state": "FLAT",
            "Histogram": "—",
            "Last signal date": None,
            "Price": None,
            "MACD": None,
            "Signal line": None,
            "Event at snapshot": None,
            "Data as of": data_as_of,
            "Data status": data_error or "Insufficient historical candles",
        }
        if not combined.empty:
            daily_result = calculate_smart_reentry(combined["Close"], combined["Date"])
            if daily_result["signal"] != "INSUFFICIENT DATA":
                valid_count += 1
            base.update({
                "Signal": daily_result["signal"],
                "Model state": daily_result["position"],
                "Histogram": daily_result["histogram"],
                "Last signal date": daily_result["last_signal_date"],
                "Price": daily_result["price"],
                "MACD": daily_result["macd"],
                "Signal line": daily_result["signal_line"],
                "Event at snapshot": daily_result["event_today"],
                "Data status": "OK" if not data_error else data_error,
            })
        rows.append(base)
    result = _apply_rotation_eligibility(pd.DataFrame(rows), sector_zones, microsector_zones)
    return result, valid_count, errors


def _apply_rotation_eligibility(
    frame: pd.DataFrame,
    sector_zones: dict[str, str] | None,
    microsector_zones: dict[str, str] | None,
) -> pd.DataFrame:
    """Gate MACD entry/re-entry signals on simultaneous parent and child rotation zones."""
    result = frame.copy()
    sector_zones = sector_zones or {}
    microsector_zones = microsector_zones or {}
    buy_zones = {"Leading", "Improving"}
    sell_zones = {"Weakening", "Lagging"}
    buy_signals = {"BUY", "RE-BUY"}
    sell_signals = {"SELL", "RE-SELL"}
    exit_signals = {"EXIT BUY", "EXIT SELL"}

    sector_values, micro_values = [], []
    qualified_values, qualified_events, eligibility_values, reason_values = [], [], [], []

    for row in result.to_dict("records"):
        sector = str(row.get("Sector", "")).strip()
        microsector = str(row.get("Microsector", "")).strip()
        sector_zone = str(sector_zones.get(sector, "Insufficient data")).strip()
        micro_zone = str(microsector_zones.get(microsector, "Insufficient data")).strip()
        raw_signal_value = row.get("Signal", "NO SIGNAL")
        raw_signal = "NO SIGNAL" if pd.isna(raw_signal_value) else str(raw_signal_value).strip()
        raw_event_value = row.get("Event at snapshot")
        raw_event = "" if pd.isna(raw_event_value) else str(raw_event_value).strip()

        bullish_aligned = sector_zone in buy_zones and micro_zone in buy_zones
        bearish_aligned = sector_zone in sell_zones and micro_zone in sell_zones

        def qualify(signal: str) -> tuple[str, str, str]:
            if signal in buy_signals:
                if bullish_aligned:
                    return signal, "ELIGIBLE", "Parent sector and microsector are Leading/Improving"
                return f"BLOCKED · {signal}", "BLOCKED", (
                    f"BUY/RE-BUY requires both zones Leading/Improving; "
                    f"current: sector={sector_zone}, microsector={micro_zone}"
                )
            if signal in sell_signals:
                if bearish_aligned:
                    return signal, "ELIGIBLE", "Parent sector and microsector are Weakening/Lagging"
                return f"BLOCKED · {signal}", "BLOCKED", (
                    f"SELL/RE-SELL requires both zones Weakening/Lagging; "
                    f"current: sector={sector_zone}, microsector={micro_zone}"
                )
            if signal in exit_signals:
                return signal, "EXIT ALLOWED", "Protective exit is not blocked by rotation filters"
            return signal, "NO ENTRY SIGNAL", "No new entry/re-entry event"

        qualified, eligibility, reason = qualify(raw_signal)
        qualified_event = ""
        if raw_event:
            qualified_event, _, _ = qualify(raw_event)
            if qualified_event.startswith("BLOCKED"):
                qualified_event = ""

        sector_values.append(sector_zone)
        micro_values.append(micro_zone)
        qualified_values.append(qualified)
        qualified_events.append(qualified_event or None)
        eligibility_values.append(eligibility)
        reason_values.append(reason)

    result["Sector zone"] = sector_values
    result["Microsector zone"] = micro_values
    result["Qualified signal"] = qualified_values
    result["Qualified event at snapshot"] = qualified_events
    result["Rotation eligibility"] = eligibility_values
    result["Eligibility reason"] = reason_values
    return result


def _token() -> str | None:
    try:
        value = str(st.secrets["MARKET_HISTORY_GITHUB_TOKEN"]).strip()
        return value or None
    except Exception:
        return None


def _github_headers(token: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


def _read_github_json(path: str, token: str) -> dict | None:
    url = f"https://api.github.com/repos/{REPO}/contents/{path}"
    response = requests.get(url, headers=_github_headers(token), params={"ref": BRANCH}, timeout=20)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    payload = response.json()
    raw = base64.b64decode(payload.get("content", "")).decode("utf-8")
    return json.loads(raw) if raw.strip() else None


def _write_github_json(path: str, payload: dict, token: str, message: str) -> None:
    url = f"https://api.github.com/repos/{REPO}/contents/{path}"
    headers = _github_headers(token)
    response = requests.get(url, headers=headers, params={"ref": BRANCH}, timeout=20)
    sha = response.json().get("sha") if response.status_code == 200 else None
    if response.status_code not in (200, 404):
        response.raise_for_status()
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    request_payload = {
        "message": message,
        "content": base64.b64encode(body.encode("utf-8")).decode("ascii"),
        "branch": BRANCH,
    }
    if sha:
        request_payload["sha"] = sha
    written = requests.put(url, headers=headers, json=request_payload, timeout=40)
    written.raise_for_status()


def _records(frame: pd.DataFrame) -> list[dict]:
    if frame is None or frame.empty:
        return []
    return json.loads(frame.replace({np.nan: None}).to_json(orient="records", date_format="iso"))


def _snapshot_payload(frame: pd.DataFrame, timeframe: str, snapshot_at: datetime, valid_count: int) -> dict:
    return {
        "schema_version": 1,
        "strategy": "CM Ultimate MACD Smart Re-entry",
        "timeframe": timeframe,
        "parameters": {"fast_ema": 15, "slow_ema": 27, "signal_sma": 11},
        "snapshot_at": snapshot_at.astimezone(IST).isoformat(),
        "captured_at": datetime.now(IST).isoformat(),
        "signal_cutoff": "15:00 Asia/Kolkata",
        "source": "Yahoo Finance: 2y daily history + 5m intraday bars",
        "master_source": "data/fno_sector_microsector_master.csv",
        "master_rows": int(len(frame)),
        "stocks_with_usable_data": int(valid_count),
        "records": _records(frame),
    }


def _save_snapshot(payload: dict, timeframe: str, snapshot_at: datetime, token: str | None) -> tuple[bool, str]:
    local_date = snapshot_at.astimezone(IST).strftime("%Y-%m-%d")
    if timeframe == "Daily":
        archive_path = f"{SNAPSHOT_ROOT}/daily/{local_date}.json"
        latest_path = f"{SNAPSHOT_ROOT}/daily/latest.json"
        key = "macd_daily_snapshot"
    else:
        week_key = snapshot_at.astimezone(IST).strftime("%G-W%V")
        archive_path = f"{SNAPSHOT_ROOT}/weekly/{week_key}.json"
        latest_path = f"{SNAPSHOT_ROOT}/weekly/latest.json"
        key = "macd_weekly_snapshot"

    st.session_state[key] = payload
    if not token:
        return False, "Snapshot is available in this session only. Configure MARKET_HISTORY_GITHUB_TOKEN to preserve it across sessions."

    try:
        existing = _read_github_json(archive_path, token)
        if existing is None:
            _write_github_json(
                archive_path, payload, token,
                f"Save canonical {timeframe.lower()} MACD snapshot {local_date}",
            )
        _write_github_json(
            latest_path, payload, token,
            f"Update latest canonical {timeframe.lower()} MACD snapshot {local_date}",
        )
        return True, f"{timeframe} snapshot saved to the canonical branch."
    except Exception as exc:
        return False, f"GitHub snapshot persistence failed ({type(exc).__name__})."


def _load_latest_snapshot(timeframe: str, token: str | None) -> dict | None:
    key = "macd_daily_snapshot" if timeframe == "Daily" else "macd_weekly_snapshot"
    if st.session_state.get(key):
        return st.session_state[key]
    if not token:
        return None
    path = f"{SNAPSHOT_ROOT}/{timeframe.lower()}/latest.json"
    try:
        payload = _read_github_json(path, token)
        if payload:
            st.session_state[key] = payload
        return payload
    except Exception:
        return None


def _render_signal_table(payload: dict | None, timeframe: str) -> None:
    if not payload:
        st.info(f"No saved {timeframe.lower()} 3 PM snapshot is available yet.")
        return
    frame = pd.DataFrame(payload.get("records", []))
    if frame.empty:
        st.warning("The saved snapshot contains no stock rows.")
        return

    legacy_snapshot = "Qualified signal" not in frame.columns
    if legacy_snapshot:
        # Never reinterpret historical raw MACD events using today's rotation zones.
        frame["Sector zone"] = "Not captured"
        frame["Microsector zone"] = "Not captured"
        frame["Qualified signal"] = "LEGACY · NOT QUALIFIED"
        frame["Qualified event at snapshot"] = None
        frame["Rotation eligibility"] = "NOT QUALIFIED"
        frame["Eligibility reason"] = "This snapshot predates the sector/microsector alignment filter."

    snapshot_at = payload.get("snapshot_at", "Unknown")
    captured_at = payload.get("captured_at", "Unknown")
    st.caption(
        f"Signal cutoff: {snapshot_at} · Captured: {captured_at} · Source: {payload.get('source', 'Unknown')} · "
        f"Usable data: {payload.get('stocks_with_usable_data', 0)}/{payload.get('master_rows', len(frame))} stocks"
    )
    if legacy_snapshot:
        st.warning("This is a legacy snapshot from before sector–microsector alignment was added. Its historical BUY/SELL events are not qualified and must not be treated as eligible signals.")
    counts = frame["Qualified event at snapshot"].dropna().value_counts() if "Qualified event at snapshot" in frame else pd.Series(dtype=int)
    metrics = st.columns(6)
    for col, signal_name in zip(metrics, SIGNAL_ORDER):
        col.metric(signal_name, int(counts.get(signal_name, 0)))

    filter_options = ["All"] + SIGNAL_ORDER + [f"BLOCKED · {name}" for name in ("BUY", "RE-BUY", "SELL", "RE-SELL")] + ["NO SIGNAL", "INSUFFICIENT DATA", "LEGACY · NOT QUALIFIED"]
    selected = st.selectbox(
        f"Filter {timeframe.lower()} signals",
        filter_options,
        key=f"macd_{timeframe.lower()}_signal_filter",
    )
    view = frame.copy()
    if selected != "All":
        view = view[view["Qualified signal"].astype(str).eq(selected)]
    view = view.rename(columns={"Signal": "Raw MACD signal"})
    display_columns = [
        "Symbol", "Company", "Sector", "Microsector", "Sector zone", "Microsector zone",
        "Raw MACD signal", "Qualified signal", "Rotation eligibility", "Eligibility reason", "Model state",
        "Histogram", "Last signal date", "Price", "MACD", "Signal line",
        "Event at snapshot", "Qualified event at snapshot", "Data as of", "Data status",
    ]
    display_columns = [column for column in display_columns if column in view.columns]
    if view.empty:
        st.info(f"No stocks currently match the {selected} filter.")
    else:
        st.dataframe(view[display_columns], use_container_width=True, hide_index=True, height=620)
        st.download_button(
            f"Download {timeframe.lower()} MACD signals CSV",
            view[display_columns].to_csv(index=False).encode("utf-8-sig"),
            file_name=f"canonical_{timeframe.lower()}_macd_signals.csv",
            mime="text/csv",
            key=f"download_canonical_{timeframe.lower()}_macd",
        )


def render_momentum_intelligence(master: pd.DataFrame) -> None:
    st.header("CM Ultimate MACD · Smart Re-entry")
    st.caption(
        "Canonical F&O universe · 15/27/11 MACD · Daily and Weekly only · "
        "BUY/RE-BUY require both sector and microsector Leading/Improving · "
        "SELL/RE-SELL require both Weakening/Lagging · Protective exits remain unrestricted"
    )
    if master is None or master.empty or not {"Symbol", "Company", "Sector", "Microsector"}.issubset(master.columns):
        st.error("Canonical F&O master is unavailable or does not contain the required classification columns.")
        return
    if len(master) != 221 or master["Symbol"].astype(str).str.upper().nunique() != 221:
        st.error("Master validation failed: expected exactly 221 unique F&O symbols. No MACD scan was run.")
        return

    token = _token()
    sector_zones = st.session_state.get("master_sector_rotation_zones", {})
    microsector_zones = st.session_state.get("master_microsector_rotation_zones", {})
    if not sector_zones or not microsector_zones:
        st.error(
            "Canonical sector and microsector rotation zones are not ready. "
            "No BUY/RE-BUY or SELL/RE-SELL signals will be qualified until both authoritative maps are available."
        )
        return

    @st.fragment(run_every=60)
    def _momentum_fragment():
        now = datetime.now(IST)
        daily_payload = _load_latest_snapshot("Daily", token)
        weekly_payload = _load_latest_snapshot("Weekly", token)
        is_weekday = now.weekday() < 5
        in_capture_window = time(15, 0) <= now.time().replace(tzinfo=None) <= time(15, 25)
        daily_done = bool(daily_payload and str(daily_payload.get("snapshot_at", "")).startswith(now.strftime("%Y-%m-%d")))
        weekly_done = bool(weekly_payload and str(weekly_payload.get("snapshot_at", "")).startswith(now.strftime("%Y-%m-%d")))

        need_daily_capture = is_weekday and in_capture_window and not daily_done
        need_weekly_capture = is_weekday and now.weekday() == 4 and in_capture_window and not weekly_done
        if need_daily_capture or need_weekly_capture:
            st.info("3 PM IST capture window is active. Fetching the latest complete 5-minute candles.")
            signal_cutoff = datetime.combine(now.date(), time(15, 0), tzinfo=IST)
            with st.spinner("Calculating MACD signals for the 221 canonical F&O stocks…"):
                daily_frame, daily_valid, errors = _fetch_universe_snapshot(master, signal_cutoff, sector_zones, microsector_zones)

            if daily_valid > 0 and need_daily_capture:
                daily_snapshot = _snapshot_payload(daily_frame, "Daily", signal_cutoff, daily_valid)
                saved, message = _save_snapshot(daily_snapshot, "Daily", now, token)
                daily_payload = daily_snapshot
                st.session_state["macd_daily_snapshot"] = daily_snapshot
                if saved:
                    st.success(message)
                else:
                    st.warning(message)

            if daily_valid > 0 and need_weekly_capture:
                # Weekly MACD is independently calculated from Friday-anchored weekly closes.
                weekly_frame, weekly_valid, weekly_errors = _fetch_weekly_from_daily_cache(master, signal_cutoff, sector_zones, microsector_zones)
                if weekly_valid > 0:
                    weekly_snapshot = _snapshot_payload(weekly_frame, "Weekly", signal_cutoff, weekly_valid)
                    saved, message = _save_snapshot(weekly_snapshot, "Weekly", now, token)
                    weekly_payload = weekly_snapshot
                    st.session_state["macd_weekly_snapshot"] = weekly_snapshot
                    if saved:
                        st.success(message)
                    else:
                        st.warning(message)
                if weekly_errors:
                    st.caption("Weekly data warnings: " + ", ".join(weekly_errors))

            if errors:
                st.caption("Some Yahoo batches returned errors: " + ", ".join(errors))
            if daily_valid == 0:
                st.warning("No usable 3 PM intraday data was returned. No snapshot was saved.")

        daily_tab, weekly_tab = st.tabs(["Daily MACD · 3 PM", "Weekly MACD · Friday 3 PM"])
        with daily_tab:
            _render_signal_table(daily_payload, "Daily")
        with weekly_tab:
            _render_signal_table(weekly_payload, "Weekly")
        st.caption(
            "The 3 PM snapshot uses completed 5-minute bars ending at or before 15:00 IST. "
            "It is not the final exchange daily/weekly candle. The latest saved snapshot remains visible between capture times."
        )
        if not token:
            st.warning(
                "MARKET_HISTORY_GITHUB_TOKEN is not available in Streamlit Secrets. "
                "Signals can be displayed in this session, but snapshots will not persist across sessions."
            )
        st.caption(
            "Automatic capture runs while this dashboard session is active. Keep the Main Dashboard page open around 3 PM IST; "
            "a scheduled background capture independent of an open session would require a separate GitHub Actions workflow."
        )

    _momentum_fragment()


def _fetch_weekly_from_daily_cache(
    master: pd.DataFrame,
    snapshot_at: datetime,
    sector_zones: dict[str, str] | None = None,
    microsector_zones: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, int, list[str]]:
    """Fetch cached daily/intraday batches and replay the same 15:00 partial session weekly."""
    tickers = [str(symbol).strip().upper() + ".NS" for symbol in master["Symbol"]]
    rows = []
    valid_count = 0
    errors = []
    for start in range(0, len(tickers), BATCH_SIZE):
        batch = tuple(tickers[start:start + BATCH_SIZE])
        try:
            daily_raw = _download_batch(batch, "2y", "1d")
            intra_raw = _download_batch(batch, "5d", "5m")
        except Exception as exc:
            errors.append(f"Batch {start // BATCH_SIZE + 1}: {type(exc).__name__}")
            continue
        for ticker in batch:
            symbol = ticker.removesuffix(".NS")
            daily = _normalise_daily(_ticker_frame(daily_raw, ticker, len(batch)))
            intraday = _normalise_intraday(_ticker_frame(intra_raw, ticker, len(batch)))
            combined, data_as_of, data_error = _build_partial_daily(daily, intraday, snapshot_at)
            weekly = _weekly_close_frame(combined)
            result = calculate_smart_reentry(weekly["Close"], weekly["Date"]) if not weekly.empty else {
                "signal": "INSUFFICIENT DATA", "position": "FLAT", "histogram": "—",
                "last_signal_date": None, "price": None, "macd": None, "signal_line": None, "event_today": None,
            }
            if result["signal"] != "INSUFFICIENT DATA":
                valid_count += 1
            item = master.loc[master["Symbol"].astype(str).str.upper().eq(symbol)].iloc[0]
            rows.append({
                "Symbol": symbol, "Company": str(item["Company"]), "Sector": str(item["Sector"]),
                "Microsector": str(item["Microsector"]), "Signal": result["signal"],
                "Model state": result["position"], "Histogram": result["histogram"],
                "Last signal date": result["last_signal_date"], "Price": result["price"],
                "MACD": result["macd"], "Signal line": result["signal_line"],
                "Event at snapshot": result["event_today"], "Data as of": data_as_of,
                "Data status": "OK" if not data_error else data_error,
            })
    result = _apply_rotation_eligibility(pd.DataFrame(rows), sector_zones, microsector_zones)
    return result, valid_count, errors
