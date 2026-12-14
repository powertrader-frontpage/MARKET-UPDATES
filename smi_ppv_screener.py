"""FYERS SMI + PPV screener: isolated daily/weekly scan using the 450-stock master."""
from __future__ import annotations

from datetime import time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

from smi_ppv_engine import evaluate_latest_setup

SECTOR_INDEX = {
    "IT": "^CNXIT", "Pharma": "^CNXPHARMA", "Auto": "^CNXAUTO",
    "Metal": "^CNXMETAL", "Energy": "^CNXENERGY", "FMCG": "^CNXFMCG",
    "Realty": "^CNXREALTY", "Financial Services": "NIFTY_FIN_SERVICE.NS", "PSU Bank": "^CNXPSUBANK",
    "Media": "^CNXMEDIA", "Infrastructure": "^CNXINFRA", "Consumption": "^CNXCONSUM",
}
VALID_ZONES = {"Leading", "Improving", "Weakening", "Lagging"}


def completed_daily_through(now=None):
    now = pd.Timestamp.now(tz="Asia/Kolkata") if now is None else pd.Timestamp(now)
    if now.tzinfo is None:
        now = now.tz_localize("Asia/Kolkata")
    local = now.tz_convert("Asia/Kolkata")
    return local.date() if local.time() >= time(15, 35) else (local - pd.Timedelta(days=1)).date()


def completed_weekly(frame):
    """Aggregate daily OHLCV into Friday weeks and omit the still-open week."""
    if frame is None or frame.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    data = frame.copy()
    data.index = pd.to_datetime(data.index).tz_localize(None)
    weekly = data.resample("W-FRI").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    ).dropna(subset=["Open", "High", "Low", "Close"])
    today = pd.Timestamp.now(tz="Asia/Kolkata").date()
    # A weekly candle is complete only after Friday's close (or later).
    if pd.Timestamp.now(tz="Asia/Kolkata").weekday() < 4 or (
        pd.Timestamp.now(tz="Asia/Kolkata").weekday() == 4
        and pd.Timestamp.now(tz="Asia/Kolkata").time() < time(15, 35)
    ):
        weekly = weekly[weekly.index.date < today]
    return weekly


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
                # Normalize each constituent to 100 at its first available aligned observation.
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


@st.cache_data(ttl=900, show_spinner=False)
def download_smi_universe(symbols):
    return yf.download(list(symbols), period="2y", interval="1d", group_by="ticker",
                       auto_adjust=True, progress=False, threads=True)


def render_smi_ppv_screener(master):
    st.title("SMI + PPV Screener")
    st.caption("450-stock FYERS master · NIFTY 50 benchmark · completed candles only · independent sector and microsector zone filters.")
    timeframe = st.radio("Timeframe", ["Daily", "Weekly"], horizontal=True, key="smi_ppv_timeframe")
    if st.button("↻ Refresh SMI + PPV data", key="refresh_smi_ppv"):
        download_smi_universe.clear()
        st.rerun()
    symbols = sorted({s.strip().upper().removesuffix(".NS") + ".NS"
                      for x in master["Stock_Tickers"] for s in x.split(",") if s.strip()})
    sector_symbols = list(SECTOR_INDEX.values())
    universe = tuple(sorted(set(symbols + sector_symbols + ["^NSEI"])))
    with st.spinner(f"Downloading completed {timeframe.lower()} OHLCV for the FYERS master…"):
        raw = download_smi_universe(universe)
    if raw.empty:
        st.error("Market history is unavailable. No signals have been generated.")
        return
    sector_zones, micro_zones = build_rotation_zones(raw, master, timeframe)
    if not sector_zones or not micro_zones:
        st.warning("Sector/microsector rotation data is incomplete; signals are withheld rather than relaxing zone filters.")
    sector_by_micro = dict(zip(master["Microsector"], master["Official_Sector"]))
    rows = []
    for row in master.itertuples(index=False):
        sector_zone = sector_zones.get(row.Official_Sector)
        micro_zone = micro_zones.get(row.Microsector)
        if not sector_zone or not micro_zone:
            continue
        for ticker in [s.strip().upper().removesuffix(".NS") + ".NS" for s in row.Stock_Tickers.split(",") if s.strip()]:
            bars = _bars(raw, ticker)
            if bars.empty:
                continue
            bars.index = pd.to_datetime(bars.index).tz_localize(None)
            if timeframe == "Daily":
                bars = bars[bars.index.date <= completed_daily_through()]
            else:
                bars = completed_weekly(bars)
            signal = evaluate_latest_setup(bars, sector_zone, micro_zone)
            if signal:
                rows.append({"Timeframe": timeframe, "Stock": ticker.removesuffix(".NS"),
                             "Sector": row.Official_Sector, "Sector zone": sector_zone,
                             "Microsector": row.Microsector, "Microsector zone": micro_zone, **signal})
    result = pd.DataFrame(rows)
    if result.empty:
        st.info(f"No {timeframe.lower()} BUY/SELL signals currently satisfy every SMI, PPV and rotation condition.")
        return
    buy, sell = result[result["Setup"].str.startswith("BUY")], result[result["Setup"].str.startswith("SELL")]
    btab, stab = st.tabs([f"BUY ({len(buy)})", f"SELL ({len(sell)})"])
    with btab:
        st.dataframe(buy, use_container_width=True, hide_index=True)
        if not buy.empty:
            st.download_button("Download BUY CSV", buy.to_csv(index=False).encode("utf-8-sig"),
                               "fyers_smi_ppv_buy.csv", "text/csv")
    with stab:
        st.dataframe(sell, use_container_width=True, hide_index=True)
        if not sell.empty:
            st.download_button("Download SELL CSV", sell.to_csv(index=False).encode("utf-8-sig"),
                               "fyers_smi_ppv_sell.csv", "text/csv")
