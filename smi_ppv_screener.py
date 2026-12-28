"""FYERS SMI + PPV screener with on-demand full-universe refresh."""
from __future__ import annotations

import json
import time
from datetime import date, time as clock_time, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import streamlit as st

from smi_ppv_engine import evaluate_latest_setup

SECTOR_INDEX = {
    "IT": "^CNXIT", "Pharma": "^CNXPHARMA", "Auto": "^CNXAUTO",
    "Metal": "^CNXMETAL", "Energy": "^CNXENERGY", "FMCG": "^CNXFMCG",
    "Realty": "^CNXREALTY", "Financial Services": "NIFTY_FIN_SERVICE.NS", "PSU Bank": "^CNXPSUBANK",
    "Media": "^CNXMEDIA", "Infrastructure": "^CNXINFRA", "Consumption": "^CNXCONSUM",
}
VALID_ZONES = {"Leading", "Improving", "Weakening", "Lagging"}
# Only known Friday closures affect the last regular session of a week.
# NSE Capital Market Segment circular CMTR71775:
# https://archives.nseindia.com/content/circulars/CMTR71775.pdf
NSE_CASH_FRIDAY_HOLIDAYS = frozenset({
    date(2026, 4, 3), date(2026, 5, 1), date(2026, 6, 26),
    date(2026, 10, 2), date(2026, 12, 25),
})

REPO = "powertrader-frontpage/MARKET-UPDATES"
BRANCH = "phase1-fyers-performance-optimized"
RAW_BASE = f"https://raw.githubusercontent.com/{REPO}/{BRANCH}/data/published_smi_ppv"
WORKFLOW_DISPATCH_URL = f"https://api.github.com/repos/{REPO}/actions/workflows/publish-smi-ppv-results.yml/dispatches"


def _github_token():
    try:
        return str(st.secrets["MARKET_HISTORY_GITHUB_TOKEN"]).strip()
    except Exception:
        return ""


def _github_headers(token=""):
    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _read_published_file(filename, token=""):
    response = requests.get(
        f"{RAW_BASE}/{filename}",
        params={"refresh": str(time.time_ns())},
        headers=_github_headers(token),
        timeout=20,
    )
    response.raise_for_status()
    return response.json()


def _dispatch_fresh_scan():
    token = _github_token()
    if not token:
        raise RuntimeError("GitHub refresh permission is not configured. Add MARKET_HISTORY_GITHUB_TOKEN to Streamlit Secrets.")
    response = requests.post(
        WORKFLOW_DISPATCH_URL,
        headers={**_github_headers(token), "Content-Type": "application/json"},
        json={"ref": BRANCH},
        timeout=20,
    )
    if response.status_code not in (204,):
        raise RuntimeError(f"GitHub could not start the fresh scan (HTTP {response.status_code}): {response.text[:300]}")


def _wait_for_fresh_publication(previous_generated_at, timeout_seconds=240):
    deadline = time.monotonic() + timeout_seconds
    last_error = None
    while time.monotonic() < deadline:
        try:
            manifest = _read_published_file("manifest.json")
            generated = str(manifest.get("generated_at_utc", ""))
            if generated and generated != str(previous_generated_at or ""):
                daily = _read_published_file("daily.json")
                weekly = _read_published_file("weekly.json")
                if daily.get("generated_at_utc") == generated and weekly.get("generated_at_utc") == generated:
                    return manifest, daily, weekly
        except Exception as exc:
            last_error = exc
        time.sleep(5)
    detail = f" Last read error: {last_error}" if last_error else ""
    raise TimeoutError("Fresh 450-stock scan has not published within 4 minutes. The previous results are retained." + detail)


def completed_daily_through(now=None):
    now = pd.Timestamp.now(tz="Asia/Kolkata") if now is None else pd.Timestamp(now)
    if now.tzinfo is None:
        now = now.tz_localize("Asia/Kolkata")
    local = now.tz_convert("Asia/Kolkata")
    return local.date() if local.time() >= clock_time(15, 35) else (local - pd.Timedelta(days=1)).date()


def completed_weekly(frame, now=None):
    """Aggregate Friday-labelled weeks and hold the current one until its final bar."""
    fields = ["Open", "High", "Low", "Close", "Volume"]
    if frame is None or frame.empty:
        return pd.DataFrame(columns=fields)
    local = pd.Timestamp.now(tz="Asia/Kolkata") if now is None else pd.Timestamp(now)
    local = local.tz_localize("Asia/Kolkata") if local.tzinfo is None else local.tz_convert("Asia/Kolkata")

    data = frame.copy()
    data.index = pd.to_datetime(data.index).tz_localize(None)
    data = data[data.index.date <= completed_daily_through(local)].sort_index()
    if data.empty:
        return pd.DataFrame(columns=fields)
    weekly = data.resample("W-FRI").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    ).dropna(subset=["Open", "High", "Low", "Close"])

    friday = local.date() + timedelta(days=4 - local.weekday())
    final_session = friday - timedelta(days=1) if friday in NSE_CASH_FRIDAY_HOLIDAYS else friday
    complete_dates = set(data.dropna(subset=["Open", "High", "Low", "Close"]).index.date)
    final_closed = completed_daily_through(local) >= final_session and final_session in complete_dates
    return weekly[weekly.index.date <= friday] if final_closed else weekly[weekly.index.date < friday]


def _zone(relative):
    mean20 = relative.rolling(20, min_periods=20).mean()
    momentum5 = relative.pct_change(5) * 100
    strong = relative >= mean20
    accelerating = momentum5 >= 0
    result = pd.Series(index=relative.index, dtype="object")
    valid = mean20.notna() & momentum5.notna()
    result.loc[valid & strong & accelerating] = "Leading"
    result.loc[valid & ~strong & accelerating] = "Improving"
    result.loc[valid & strong & ~accelerating] = "Weakening"
    result.loc[valid & ~strong & ~accelerating] = "Lagging"
    return result


def _bars(raw, symbol):
    """Extract one ticker's OHLCV frame from either yfinance MultiIndex orientation."""
    if raw is None or raw.empty:
        return pd.DataFrame()
    if not isinstance(raw.columns, pd.MultiIndex):
        return raw.copy() if {"Open", "High", "Low", "Close", "Volume"}.issubset(raw.columns) else pd.DataFrame()
    out = {}
    for field in ("Open", "High", "Low", "Close", "Volume"):
        key = (symbol, field) if (symbol, field) in raw.columns else (field, symbol)
        if key in raw.columns:
            out[field] = raw[key]
    if not {"Open", "High", "Low", "Close"}.issubset(out):
        return pd.DataFrame()
    return pd.DataFrame(out).dropna(subset=["Open", "High", "Low", "Close"])


def build_rotation_zones(raw, master, timeframe="Daily"):
    """Independent SMI screener rotation model: official sectors and equal-weight micro baskets vs NIFTY 50."""
    def get_close(symbol):
        frame = _bars(raw, symbol)
        if frame.empty:
            return pd.Series(dtype=float)
        if timeframe == "Weekly":
            frame = completed_weekly(frame)
        else:
            frame = frame[frame.index.date <= completed_daily_through()]
        return pd.to_numeric(frame["Close"], errors="coerce").dropna()

    benchmark = get_close("^NSEI")
    if benchmark.empty:
        return {}, {}
    sector_zones, micro_zones = {}, {}
    for sector, ticker in SECTOR_INDEX.items():
        close = get_close(ticker)
        aligned = pd.concat([close.rename("s"), benchmark.rename("b")], axis=1).dropna()
        if len(aligned) >= 25:
            z = _zone(aligned.s / aligned.b * 100).dropna()
            if not z.empty:
                sector_zones[sector] = str(z.iloc[-1])
    for row in master.itertuples(index=False):
        symbols = [x.strip().upper().removesuffix(".NS") + ".NS" for x in row.Stock_Tickers.split(",") if x.strip()]
        series = []
        for symbol in symbols:
            close = get_close(symbol)
            if len(close) >= 25:
                series.append((close / close.iloc[0] * 100).rename(symbol))
        if not series:
            continue
        basket = pd.concat(series, axis=1).mean(axis=1).dropna()
        aligned = pd.concat([basket.rename("m"), benchmark.rename("b")], axis=1).dropna()
        if len(aligned) >= 25:
            z = _zone(aligned.m / aligned.b * 100).dropna()
            if not z.empty:
                micro_zones[row.Microsector] = str(z.iloc[-1])
    return sector_zones, micro_zones


@st.cache_data(ttl=60, show_spinner=False)
def load_published_smi_ppv(timeframe):
    """Read the latest published full-universe results from the isolated optimized branch."""
    payload = _read_published_file(f"{timeframe.lower()}.json")
    if payload.get("timeframe") != timeframe or int(payload.get("universe_count", 0)) != 450:
        return None
    return payload


def render_smi_ppv_screener(master):
    st.title("SMI + PPV Screener")
    st.caption("450-stock FYERS master · NIFTY 50 benchmark · completed candles only · independent sector and microsector zone filters.")
    timeframe = st.radio("Timeframe", ["Daily", "Weekly"], horizontal=True, key="smi_ppv_timeframe")

    if st.button("↻ Refresh SMI + PPV data", key="refresh_smi_ppv"):
        try:
            old_payload = load_published_smi_ppv(timeframe)
            previous_generated_at = old_payload.get("generated_at_utc") if old_payload else ""
            load_published_smi_ppv.clear()
            with st.spinner("Starting a fresh 450-stock market-data download and Daily/Weekly SMI + PPV calculation…"):
                _dispatch_fresh_scan()
                manifest, daily, weekly = _wait_for_fresh_publication(previous_generated_at)
            st.session_state["smi_ppv_fresh_daily"] = daily
            st.session_state["smi_ppv_fresh_weekly"] = weekly
            st.success(f"Fresh 450-stock calculation published successfully · {manifest.get('generated_at_utc')} UTC")
        except Exception as exc:
            st.error(f"Fresh calculation was not confirmed: {type(exc).__name__}: {exc}")

    timeframe_key = "smi_ppv_fresh_daily" if timeframe == "Daily" else "smi_ppv_fresh_weekly"
    payload = st.session_state.get(timeframe_key)
    if payload is None:
        try:
            payload = load_published_smi_ppv(timeframe)
        except Exception as exc:
            st.error(f"Could not load the latest published {timeframe} results: {type(exc).__name__}: {exc}")
            return
    if payload is not None:
        st.caption(f"Last full-market calculation (UTC): {payload.get('generated_at_utc', 'unknown')} · "
                   f"{payload.get('universe_count')} stocks scanned · {payload.get('signal_count', 0)} qualifying signals")
        result = pd.DataFrame(payload.get("signals", []))
        if result.empty:
            st.info(f"No {timeframe.lower()} BUY/SELL signals currently qualify across the full 450-stock universe.")
            return
        buy = result[result["Setup"].astype(str).str.startswith("BUY")]
        sell = result[result["Setup"].astype(str).str.startswith("SELL")]
        btab, stab = st.tabs([f"BUY ({len(buy)})", f"SELL ({len(sell)})"])
        with btab:
            if buy.empty:
                st.info("No qualifying BUY signals.")
            else:
                st.dataframe(buy, use_container_width=True, hide_index=True)
                st.download_button("Download BUY CSV", buy.to_csv(index=False).encode("utf-8-sig"),
                                   f"fyers_smi_ppv_buy_{timeframe.lower()}.csv", "text/csv")
        with stab:
            if sell.empty:
                st.info("No qualifying SELL signals.")
            else:
                st.dataframe(sell, use_container_width=True, hide_index=True)
                st.download_button("Download SELL CSV", sell.to_csv(index=False).encode("utf-8-sig"),
                                   f"fyers_smi_ppv_sell_{timeframe.lower()}.csv", "text/csv")
